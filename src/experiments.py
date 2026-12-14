"""Systematic experiment runner for the Spotter Freight Rate Assessment.

Runs:
1. Diagnostic ablations (quote_signal random-CV illusion vs temporal-CV collapse;
   raw dollar target vs log(rate/distance); outlier-cleaned training vs uncleaned;
   harmonics k=2 vs k=1; within-day MI).
2. Full 8-model ladder across Expanding Temporal CV (5 monthly folds: Jun..Oct),
   2-Month Horizon CV (Aug-Sep, Sep-Oct), and Spatio-Temporal Unseen-City CV (8 cities).
3. Out-of-fold convex ensemble optimization & December 2025 fixed-lane verification.

Saves all results to `artifacts/experiment_results.json` and figures to `artifacts/eda/`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.data import build_city_coordinate_map, clean_dataframe, enrich_december_inputs, load_datasets
from src.features import FreightFeatureBuilder, days_to_quarter_end
from src.models import (
    HybridResidualGBDT,
    ParametricSplineHuber,
    ParametricSplineRidge,
    make_catboost,
    make_lgbm,
    make_xgb,
)
from src.validation import (
    compute_metrics,
    get_expanding_temporal_folds,
    get_random_kfold,
    get_two_month_horizon_folds,
    get_unseen_city_temporal_folds,
    identify_clean_target_mask,
    select_stratified_holdout_cities,
)


ROOT = Path(__file__).resolve().parents[1]
EDA_DIR = ROOT / "artifacts" / "eda"
EDA_DIR.mkdir(parents=True, exist_ok=True)

TEAL = "#064A56"
CORAL = "#C84B31"
AMBER = "#D9822B"
SLATE = "#455A60"
GRID_GRAY = "#D9E2E4"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#9DAFB3",
        "axes.labelcolor": "#223036",
        "xtick.color": "#3A4B52",
        "ytick.color": "#3A4B52",
    }
)


def prepare_fold_cache(
    df: pd.DataFrame,
    folds: List[Tuple[str, np.ndarray, np.ndarray]],
    fb_kwargs: Dict[str, Any],
) -> List[Tuple[str, np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame, np.ndarray]]:
    """Fit FreightFeatureBuilder strictly per fold once, avoiding redundant feature computation."""
    y_rate_all = df["posted_rate"].to_numpy(dtype=float)
    cached = []
    for fold_name, tr_idx, va_idx in folds:
        tr_df = df.iloc[tr_idx]
        va_df = df.iloc[va_idx]
        fb = FreightFeatureBuilder(**fb_kwargs).fit(tr_df, y_rate_all[tr_idx])
        X_tr = fb.transform(tr_df, is_train=True)
        X_va = fb.transform(va_df, is_train=False)
        assert fb.train_clean_mask_ is not None
        cached.append((fold_name, tr_idx, va_idx, X_tr, X_va, fb.train_clean_mask_))
    return cached


def eval_cached_model(
    df: pd.DataFrame,
    clean_eval_mask: np.ndarray,
    cached_folds: List[Tuple[str, np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame, np.ndarray]],
    model_fn: Callable[[], Any],
    clean_train_only: bool = True,
    target_mode: str = "log_rpm",
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Evaluate a model factory across pre-transformed leak-free folds."""
    oof_idx: List[np.ndarray] = []
    oof_pred: List[np.ndarray] = []
    fold_metrics = []

    y_rate_all = df["posted_rate"].to_numpy(dtype=float)
    dist_all = df["distance"].to_numpy(dtype=float)

    for fold_name, tr_idx, va_idx, X_tr, X_va, clean_tr in cached_folds:
        y_tr_rate = y_rate_all[tr_idx]
        if clean_train_only:
            X_fit = X_tr.loc[clean_tr]
            y_fit_rate = y_tr_rate[clean_tr]
            dist_fit = dist_all[tr_idx][clean_tr]
        else:
            X_fit = X_tr
            y_fit_rate = y_tr_rate
            dist_fit = dist_all[tr_idx]

        model = model_fn()
        if target_mode == "rate":
            model.fit(X_fit, y_fit_rate)
            pred_rate = np.maximum(model.predict(X_va), 1.0)
        else:
            y_fit_log_rpm = np.log(y_fit_rate / dist_fit)
            model.fit(X_fit, y_fit_log_rpm)
            if hasattr(model, "predict_rate"):
                pred_rate = model.predict_rate(X_va)
            else:
                pred_rate = np.exp(model.predict(X_va)) * dist_all[va_idx]

        oof_idx.append(va_idx)
        oof_pred.append(pred_rate)
        fm = compute_metrics(y_rate_all[va_idx], pred_rate)
        c_va = clean_eval_mask[va_idx]
        fm_clean = compute_metrics(y_rate_all[va_idx][c_va], pred_rate[c_va])
        fm["clean_mae"] = fm_clean["mae"]
        fm["clean_rmse"] = fm_clean["rmse"]
        fm["clean_bias"] = fm_clean["bias"]
        fm["fold"] = fold_name
        fold_metrics.append(fm)

    idx_cat = np.concatenate(oof_idx)
    pred_cat = np.concatenate(oof_pred)
    y_cat = y_rate_all[idx_cat]
    clean_cat = clean_eval_mask[idx_cat]
    dtq_cat = days_to_quarter_end(df.iloc[idx_cat]["date_dt"]) <= 14

    summary = {
        "all": compute_metrics(y_cat, pred_cat),
        "clean": compute_metrics(y_cat[clean_cat], pred_cat[clean_cat]),
        "qend_all": compute_metrics(y_cat[dtq_cat], pred_cat[dtq_cat]) if dtq_cat.any() else {},
        "qend_clean": compute_metrics(y_cat[clean_cat & dtq_cat], pred_cat[clean_cat & dtq_cat])
        if (clean_cat & dtq_cat).any()
        else {},
        "by_fold": fold_metrics,
    }
    return summary, idx_cat, pred_cat


def main() -> None:
    train_raw, val_raw, _, dec_raw = load_datasets()
    train = clean_dataframe(train_raw)
    val = clean_dataframe(val_raw)
    coords = build_city_coordinate_map(train_raw, val_raw)
    dec = enrich_december_inputs(dec_raw, val, coords)

    clean_eval_mask = identify_clean_target_mask(train)
    temp_folds = get_expanding_temporal_folds(train)
    h2_folds = get_two_month_horizon_folds(train)
    holdout_cities = select_stratified_holdout_cities(train, n_cities=8)
    unseen_folds = get_unseen_city_temporal_folds(train, holdout_cities)
    rand_folds = get_random_kfold(train, n_splits=5, seed=42)

    results: Dict[str, Any] = {
        "holdout_cities_for_unseen_cv": holdout_cities,
        "ablations": {},
        "temporal_models": {},
        "horizon2_models": {},
        "unseen_city_models": {},
    }

    base_fb_kw = {
        "include_quote_signal": False,
        "use_spatial_te": True,
        "use_harmonics": True,
        "use_k2_harmonic": False,
        "use_within_mi": True,
    }

    # --- 1. Diagnostic Ablations ---
    print("=== 1. DIAGNOSTIC ABLATIONS ===")
    ablation_specs = [
        ("A1_random5_with_quote_signal", rand_folds, lambda: make_lgbm({"n_estimators": 500}), {"include_quote_signal": True}, False, "log_rpm"),
        ("A2_temporal5_with_quote_signal", temp_folds, lambda: make_lgbm({"n_estimators": 500}), {"include_quote_signal": True}, False, "log_rpm"),
        ("A3_temporal5_raw_dollar_uncleaned", temp_folds, lambda: make_lgbm({"n_estimators": 600}), {"include_quote_signal": False}, False, "rate"),
        ("A4_temporal5_logrpm_uncleaned_huber", temp_folds, lambda: make_lgbm({"n_estimators": 700, "objective": "huber", "alpha": 0.1}), {"include_quote_signal": False}, False, "log_rpm"),
        ("A5_temporal5_logrpm_cleaned", temp_folds, lambda: make_lgbm({"n_estimators": 700}), base_fb_kw, True, "log_rpm"),
        ("A6_temporal5_k2_harmonic", temp_folds, lambda: make_lgbm({"n_estimators": 700}), {**base_fb_kw, "use_k2_harmonic": True}, True, "log_rpm"),
        ("A7_temporal5_no_within_mi", temp_folds, lambda: make_lgbm({"n_estimators": 700}), {**base_fb_kw, "use_within_mi": False}, True, "log_rpm"),
    ]
    for name, flds, mfn, fb_kw, c_only, tmode in ablation_specs:
        c_folds = prepare_fold_cache(train, flds, fb_kw)
        res, _, _ = eval_cached_model(train, clean_eval_mask, c_folds, mfn, clean_train_only=c_only, target_mode=tmode)
        results["ablations"][name] = res
        print(
            f"  {name:35s} | ALL: MAE={res['all']['mae']:6.2f} RMSE={res['all']['rmse']:6.2f} MAPE={res['all']['mape']:5.2f}% "
            f"| CLEAN: MAE={res['clean']['mae']:5.2f} RMSE={res['clean']['rmse']:6.2f} MAPE={res['clean']['mape']:4.2f}%"
        )

    # Pre-cache main folds once for all 8 models
    print("\nPreparing leak-free fold caches for Temp5, H2, and Unseen-City CV...")
    cache_temp = prepare_fold_cache(train, temp_folds, base_fb_kw)
    cache_h2 = prepare_fold_cache(train, h2_folds, base_fb_kw)
    cache_uc = prepare_fold_cache(train, unseen_folds, base_fb_kw)
    cache_uc_nospte = prepare_fold_cache(train, unseen_folds, {**base_fb_kw, "use_spatial_te": False})

    model_specs: Dict[str, Callable[[], Any]] = {
        "M1a_parametric_spline_huber": lambda: ParametricSplineHuber(epsilon=1.35, alpha=1.0),
        "M1b_parametric_spline_ridge": lambda: ParametricSplineRidge(alpha=5.0),
        "M2_lgbm_logrpm": lambda: make_lgbm({"n_estimators": 900, "learning_rate": 0.03, "num_leaves": 31}),
        "M3_catboost_logrpm": lambda: make_catboost({"iterations": 1200, "learning_rate": 0.04, "depth": 6}),
        "M4_xgb_logrpm": lambda: make_xgb({"n_estimators": 900, "learning_rate": 0.03, "max_depth": 5}),
        "M5_hybrid_lgbm": lambda: HybridResidualGBDT(gbdt_kind="lgbm"),
        "M6_hybrid_catboost": lambda: HybridResidualGBDT(gbdt_kind="catboost"),
        "M7_hybrid_xgb": lambda: HybridResidualGBDT(gbdt_kind="xgb"),
    }

    # --- 2. Core Model Ladder (Expanding 5-fold Temporal CV) ---
    print("\n=== 2. CORE MODEL LADDER (5-FOLD EXPANDING TEMPORAL CV) ===")
    oof_temp: Dict[str, np.ndarray] = {}
    oof_h2: Dict[str, np.ndarray] = {}
    oof_uc: Dict[str, np.ndarray] = {}
    idx_temp_ref = idx_h2_ref = idx_uc_ref = None

    for mname, mfn in model_specs.items():
        res_t, idx_t, pred_t = eval_cached_model(train, clean_eval_mask, cache_temp, mfn)
        results["temporal_models"][mname] = res_t
        oof_temp[mname] = pred_t
        idx_temp_ref = idx_t
        print(
            f"  {mname:29s} | ALL: MAE={res_t['all']['mae']:6.2f} RMSE={res_t['all']['rmse']:6.2f} R2={res_t['all']['r2']:.5f} "
            f"| CLEAN: MAE={res_t['clean']['mae']:5.2f} RMSE={res_t['clean']['rmse']:5.2f} MAPE={res_t['clean']['mape']:.2f}%"
        )

    # --- 3. 2-Month Horizon CV & Unseen-City Spatio-Temporal CV ---
    print("\n=== 3. 2-MONTH HORIZON CV & UNSEEN-CITY SPATIO-TEMPORAL CV ===")
    for mname, mfn in model_specs.items():
        res_h2, idx_h2, pred_h2 = eval_cached_model(train, clean_eval_mask, cache_h2, mfn)
        res_uc, idx_uc, pred_uc = eval_cached_model(train, clean_eval_mask, cache_uc, mfn)
        results["horizon2_models"][mname] = res_h2
        results["unseen_city_models"][mname] = res_uc
        oof_h2[mname] = pred_h2
        oof_uc[mname] = pred_uc
        idx_h2_ref = idx_h2
        idx_uc_ref = idx_uc
        print(
            f"  {mname:29s} | H2 CLEAN MAE={res_h2['clean']['mae']:5.2f} RMSE={res_h2['clean']['rmse']:5.2f} "
            f"| UNSEEN CLEAN MAE={res_uc['clean']['mae']:5.2f} RMSE={res_uc['clean']['rmse']:5.2f} MAPE={res_uc['clean']['mape']:.2f}%"
        )

    res_uc_note, _, _ = eval_cached_model(train, clean_eval_mask, cache_uc_nospte, model_specs["M3_catboost_logrpm"])
    results["unseen_city_models"]["M3_catboost_no_spatial_te"] = res_uc_note
    print(
        f"  {'M3_catboost_no_spatial_te':29s} | UNSEEN CLEAN MAE={res_uc_note['clean']['mae']:5.2f} "
        f"RMSE={res_uc_note['clean']['rmse']:5.2f} MAPE={res_uc_note['clean']['mape']:.2f}%"
    )

    # --- 4. Optimize Convex Ensemble on Temporal OOF ---
    assert idx_temp_ref is not None and idx_h2_ref is not None and idx_uc_ref is not None
    y_oof = train["posted_rate"].to_numpy(dtype=float)[idx_temp_ref]
    c_oof = clean_eval_mask[idx_temp_ref]
    dtq_oof = days_to_quarter_end(train.iloc[idx_temp_ref]["date_dt"]) <= 14

    all_keys = list(model_specs.keys())
    P = np.column_stack([oof_temp[k] for k in all_keys])

    def opt_weights(mask: np.ndarray, loss_kind: str) -> np.ndarray:
        P_sub = P[mask]
        y_sub = y_oof[mask]
        k = P_sub.shape[1]
        init = np.ones(k) / k

        def obj(w: np.ndarray) -> float:
            pred = P_sub @ w
            if loss_kind == "mae":
                return float(np.mean(np.abs(pred - y_sub)))
            return float(np.sqrt(np.mean((pred - y_sub) ** 2)))

        cons = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)
        bnds = [(0.0, 1.0)] * k
        return minimize(obj, init, method="SLSQP", bounds=bnds, constraints=cons).x

    w_clean_mae = opt_weights(c_oof, "mae")
    w_clean_rmse = opt_weights(c_oof, "rmse")
    # Also evaluate a structured diverse ensemble combining Parametric + Hybrid GBDTs
    w_diverse = np.zeros(len(all_keys))
    diverse_map = {
        "M1a_parametric_spline_huber": 0.35,
        "M1b_parametric_spline_ridge": 0.25,
        "M5_hybrid_lgbm": 0.15,
        "M6_hybrid_catboost": 0.15,
        "M7_hybrid_xgb": 0.10,
    }
    for i, k in enumerate(all_keys):
        w_diverse[i] = diverse_map.get(k, 0.0)

    print("\n=== 4. ENSEMBLE EVALUATION (TEMP5, H2, UNSEEN-CITY) ===")
    y_h2 = train["posted_rate"].to_numpy(dtype=float)[idx_h2_ref]
    c_h2 = clean_eval_mask[idx_h2_ref]
    P_h2 = np.column_stack([oof_h2[k] for k in all_keys])

    y_uc = train["posted_rate"].to_numpy(dtype=float)[idx_uc_ref]
    c_uc = clean_eval_mask[idx_uc_ref]
    P_uc = np.column_stack([oof_uc[k] for k in all_keys])

    for label, w in [("opt_clean_mae", w_clean_mae), ("opt_clean_rmse", w_clean_rmse), ("diverse_blend", w_diverse)]:
        w_dict = {k: round(float(val), 4) for k, val in zip(all_keys, w) if val > 0.005}
        p_t = P @ w
        p_h2 = P_h2 @ w
        p_uc = P_uc @ w
        m_all = compute_metrics(y_oof, p_t)
        m_cln = compute_metrics(y_oof[c_oof], p_t[c_oof])
        m_qe = compute_metrics(y_oof[c_oof & dtq_oof], p_t[c_oof & dtq_oof])
        m_h2 = compute_metrics(y_h2[c_h2], p_h2[c_h2])
        m_uc = compute_metrics(y_uc[c_uc], p_uc[c_uc])
        print(f"  {label:16s}: weights={w_dict}")
        print(
            f"    Temp5 ALL MAE={m_all['mae']:.2f} RMSE={m_all['rmse']:.2f} | CLEAN MAE={m_cln['mae']:.2f} RMSE={m_cln['rmse']:.2f} MAPE={m_cln['mape']:.2f}% | "
            f"H2 CLEAN MAE={m_h2['mae']:.2f} | UNSEEN CLEAN MAE={m_uc['mae']:.2f} | QE CLEAN MAE={m_qe['mae']:.2f}"
        )
        results[f"ensemble_{label}"] = {
            "weights": w_dict,
            "all": m_all,
            "clean": m_cln,
            "qend_clean": m_qe,
            "h2_clean": m_h2,
            "unseen_clean": m_uc,
        }

    # --- 5. Full-Train Fit Preview on December 2025 Fixed Lane ---
    y_rate_full = train["posted_rate"].to_numpy(dtype=float)
    dist_full = train["distance"].to_numpy(dtype=float)
    fb_full = FreightFeatureBuilder(**base_fb_kw).fit(train, y_rate_full)
    X_tr_full = fb_full.transform(train, is_train=True)
    keep_full = fb_full.train_clean_mask_
    assert keep_full is not None
    y_fit_full = np.log(y_rate_full[keep_full] / dist_full[keep_full])
    X_dec = fb_full.transform(dec, is_train=False)

    dec_preds_by_model = {}
    for mname, mfn in model_specs.items():
        m = mfn()
        m.fit(X_tr_full.loc[keep_full], y_fit_full)
        if hasattr(m, "predict_rate"):
            dec_preds_by_model[mname] = m.predict_rate(X_dec)
        else:
            dec_preds_by_model[mname] = np.exp(m.predict(X_dec)) * dec["distance"].to_numpy(dtype=float)

    P_dec = np.column_stack([dec_preds_by_model[k] for k in all_keys])
    dec_preds_by_model["diverse_blend"] = P_dec @ w_diverse
    dec_preds_by_model["opt_clean_mae"] = P_dec @ w_clean_mae

    print("\n=== 5. DECEMBER 2025 FIXED LANE PREVIEW (Lexington -> Fort Wayne, 360 mi, Dry Van, 32k lb) ===")
    for mname, pdec in dec_preds_by_model.items():
        print(f"  {mname:29s}: dec01={pdec[0]:.2f}, min={pdec.min():.2f}, mean={pdec.mean():.2f}, dec25={pdec[24]:.2f}, dec31={pdec[30]:.2f}")

    (ROOT / "artifacts" / "experiment_results.json").write_text(json.dumps(results, indent=2))

    # --- 6. Publication-Quality Model Comparison & Diagnostics Figures ---
    # Fig 5: Model comparison + Dec preview
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), dpi=180)
    names_plot = [
        ("M1a_parametric_spline_huber", "Spline\nHuber"),
        ("M1b_parametric_spline_ridge", "Spline\nRidge"),
        ("M2_lgbm_logrpm", "LGBM"),
        ("M3_catboost_logrpm", "CatBoost"),
        ("M4_xgb_logrpm", "XGB"),
        ("M5_hybrid_lgbm", "Hybrid\nLGBM"),
        ("M6_hybrid_catboost", "Hybrid\nCatB"),
        ("M7_hybrid_xgb", "Hybrid\nXGB"),
    ]
    labels = [lbl for _, lbl in names_plot] + ["Diverse\nBlend"]
    maes_clean = [results["temporal_models"][k]["clean"]["mae"] for k, _ in names_plot] + [
        results["ensemble_diverse_blend"]["clean"]["mae"]
    ]
    bar_cols = [TEAL_LIGHT := "#1A7F8E"] * 2 + [SLATE] * 3 + [TEAL] * 3 + [CORAL]
    x = np.arange(len(labels))
    axes[0].bar(x, maes_clean, color=bar_cols, width=0.62)
    axes[0].set_xticks(x, labels, fontsize=8.2)
    axes[0].set_ylim(min(maes_clean) * 0.80, max(maes_clean) * 1.12)
    axes[0].set_title("A. Expanding Temporal CV: Clean-Slice MAE ($)", loc="left", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("MAE ($)")
    axes[0].grid(axis="y", color=GRID_GRAY, linewidth=0.7)
    for i, v in enumerate(maes_clean):
        axes[0].text(i, v + 0.5, f"${v:.1f}", ha="center", fontsize=7.8, fontweight="bold")

    dec_dates = pd.to_datetime(dec["date"])
    for k, lbl, col, ls in [
        ("M3_catboost_logrpm", "Standalone CatBoost (tree-clamped)", SLATE, ":"),
        ("M1a_parametric_spline_huber", "Parametric Spline-Huber", AMBER, "--"),
        ("diverse_blend", "Final Structured + Hybrid Ensemble", TEAL, "-"),
    ]:
        axes[1].plot(dec_dates, dec_preds_by_model[k], label=lbl, color=col, linestyle=ls, linewidth=2.0)
    axes[1].set_title("B. Dec 2025 Fixed-Lane Forecast by Architecture", loc="left", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Predicted rate ($)")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].legend(frameon=False, fontsize=8.2, loc="upper left")
    axes[1].grid(axis="y", color=GRID_GRAY, linewidth=0.7)
    fig.tight_layout()
    fig.savefig(EDA_DIR / "fig5_model_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 6: Per-fold stability (proving Oct bias eliminated) + Predicted vs Actual scatter
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4), dpi=180)
    folds_lbl = [f["fold"] for f in results["temporal_models"]["M1a_parametric_spline_huber"]["by_fold"]]
    m1_fold_mae = [f["clean_mae"] for f in results["temporal_models"]["M1a_parametric_spline_huber"]["by_fold"]]
    m6_fold_mae = [f["clean_mae"] for f in results["temporal_models"]["M6_hybrid_catboost"]["by_fold"]]
    m3_fold_mae = [f["clean_mae"] for f in results["temporal_models"]["M3_catboost_logrpm"]["by_fold"]]
    xf = np.arange(len(folds_lbl))
    axes[0].plot(xf, m3_fold_mae, marker="s", color=SLATE, linestyle="--", linewidth=1.8, label="Standalone CatBoost")
    axes[0].plot(xf, m1_fold_mae, marker="o", color=AMBER, linewidth=2.0, label="Parametric Spline-Huber")
    axes[0].plot(xf, m6_fold_mae, marker="^", color=TEAL, linewidth=2.0, label="Hybrid + CatBoost")
    axes[0].set_xticks(xf, folds_lbl)
    axes[0].set_ylim(20, max(m3_fold_mae) * 1.15)
    axes[0].set_title("A. Monthly Clean MAE Across Expanding Temporal Folds", loc="left", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Clean MAE ($)")
    axes[0].legend(frameon=False, fontsize=8.2)
    axes[0].grid(color=GRID_GRAY, linewidth=0.7)

    p_best = P @ w_diverse
    rng = np.random.default_rng(42)
    sample_i = rng.choice(np.where(c_oof)[0], size=2500, replace=False)
    axes[1].scatter(y_oof[sample_i], p_best[sample_i], s=9, alpha=0.35, color=TEAL)
    lim = float(max(y_oof[sample_i].max(), p_best[sample_i].max()) * 1.03)
    axes[1].plot([0, lim], [0, lim], "--", color=CORAL, linewidth=1.2, label="Ideal y = x")
    axes[1].set_xlim(0, lim)
    axes[1].set_ylim(0, lim)
    axes[1].set_title("B. Temporal OOF Predicted vs. Actual (Clean Loads)", loc="left", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Actual posted_rate ($)")
    axes[1].set_ylabel("Out-of-fold predicted_rate ($)")
    axes[1].legend(frameon=False, fontsize=8.5)
    axes[1].grid(color=GRID_GRAY, linewidth=0.7)
    fig.tight_layout()
    fig.savefig(EDA_DIR / "fig6_validation_diagnostics.png", bbox_inches="tight")
    plt.close(fig)

    print("\nSaved updated artifacts/experiment_results.json, fig5_model_comparison.png, fig6_validation_diagnostics.png")


if __name__ == "__main__":
    main()
