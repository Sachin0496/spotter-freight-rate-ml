"""Final training and inference pipeline for the Spotter Freight Rate Assessment.

Trains the CV-selected 5-model structured + hybrid residual ensemble on all 48,000
rows of `data/train_test.csv` (with leak-free outlier cleaning and spatial/EB encoders),
generates `validation_predictions.csv` and `data/december_chart_inputs.csv`, and saves
prediction diagnostics to `artifacts/final_prediction_summary.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from score import DECEMBER_DATES, EXPECTED_IDS, validate_december, validate_predictions
from src.data import build_city_coordinate_map, clean_dataframe, enrich_december_inputs, load_datasets
from src.features import FreightFeatureBuilder
from src.models import HybridResidualGBDT, ParametricSplineHuber, ParametricSplineRidge


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


ENSEMBLE_WEIGHTS: List[Tuple[str, float]] = [
    ("ParametricSplineHuber", 0.35),
    ("ParametricSplineRidge", 0.25),
    ("HybridResidualLGBM", 0.15),
    ("HybridResidualCatBoost", 0.15),
    ("HybridResidualXGB", 0.10),
]


def build_model(name: str):
    """Instantiate each component of the CV-selected ensemble."""
    if name == "ParametricSplineHuber":
        return ParametricSplineHuber(epsilon=1.35, alpha=1.0)
    if name == "ParametricSplineRidge":
        return ParametricSplineRidge(alpha=5.0)
    if name == "HybridResidualLGBM":
        return HybridResidualGBDT(gbdt_kind="lgbm")
    if name == "HybridResidualCatBoost":
        return HybridResidualGBDT(gbdt_kind="catboost")
    if name == "HybridResidualXGB":
        return HybridResidualGBDT(gbdt_kind="xgb")
    raise ValueError(f"Unknown model component: {name}")


def main() -> None:
    train_raw, val_raw, template, dec_raw = load_datasets()

    # Mapping predictions by ID would silently collapse duplicate validation loads.
    for label, frame in (("validation data", val_raw), ("prediction template", template)):
        if len(frame) != len(EXPECTED_IDS) or set(frame["load_id"]) != EXPECTED_IDS:
            raise ValueError(f"{label} must contain each expected load_id exactly once")

    # Component and ensemble summaries use calendar-day positions.
    dates = pd.to_datetime(dec_raw["date"], errors="coerce")
    if len(dates) != len(DECEMBER_DATES) or set(dates) != set(DECEMBER_DATES):
        raise ValueError("December inputs must contain every day of December 2025 exactly once")
    dec_raw = dec_raw.iloc[dates.argsort()].reset_index(drop=True)

    train = clean_dataframe(train_raw)
    val = clean_dataframe(val_raw)
    coords = build_city_coordinate_map(train_raw, val_raw)
    dec = enrich_december_inputs(dec_raw, val, coords)

    y_rate = train["posted_rate"].to_numpy(dtype=float)
    dist_tr = train["distance"].to_numpy(dtype=float)

    fb = FreightFeatureBuilder(
        include_quote_signal=False,
        use_spatial_te=True,
        use_harmonics=True,
        use_k2_harmonic=False,
        use_within_mi=True,
    ).fit(train, y_rate)

    X_tr = fb.transform(train, is_train=True)
    X_val = fb.transform(val, is_train=False)
    X_dec = fb.transform(dec, is_train=False)

    keep = fb.train_clean_mask_
    assert keep is not None
    X_fit = X_tr.loc[keep]
    y_fit_log_rpm = np.log(y_rate[keep] / dist_tr[keep])

    print(f"Fitting 5-model ensemble on {int(keep.sum()):,} cleaned training rows "
          f"(excluded {int((~keep).sum()):,} extreme target outliers)...")

    val_pred = np.zeros(len(val), dtype=float)
    dec_pred = np.zeros(len(dec), dtype=float)
    component_dec_summary: Dict[str, Dict[str, float]] = {}

    for name, weight in ENSEMBLE_WEIGHTS:
        model = build_model(name)
        model.fit(X_fit, y_fit_log_rpm)
        p_val = model.predict_rate(X_val)
        p_dec = model.predict_rate(X_dec)
        val_pred += weight * p_val
        dec_pred += weight * p_dec
        component_dec_summary[name] = {
            "weight": weight,
            "dec01": round(float(p_dec[0]), 2),
            "dec15": round(float(p_dec[14]), 2),
            "dec31": round(float(p_dec[-1]), 2),
            "mean": round(float(p_dec.mean()), 2),
        }
        print(f"  {name:24s} (w={weight:.2f}): val_mean=${p_val.mean():.2f}, dec_mean=${p_dec.mean():.2f}")

    # Align validation predictions strictly to template order
    pred_map = dict(zip(val["load_id"].astype(str), np.round(val_pred, 2)))
    out_val = template[["load_id"]].copy()
    out_val["predicted_rate"] = out_val["load_id"].astype(str).map(pred_map)
    out_dec = dec_raw[["pickup", "delivery", "distance", "equipment", "weight", "date"]].copy()
    out_dec["predicted_rate"] = np.round(dec_pred, 2)

    # Check the actual rounded submissions before replacing either previous file.
    validate_predictions(out_val)
    validate_december(out_dec)
    out_val.to_csv(ROOT / "validation_predictions.csv", index=False)
    out_dec.to_csv(ROOT / "data" / "december_chart_inputs.csv", index=False)

    # Comprehensive sanity checks
    val_check = val.copy()
    val_check["predicted_rate"] = val_pred
    val_check["pred_rpm"] = val_pred / val_check["distance"]
    val_check["month"] = val_check["date_dt"].dt.to_period("M").astype(str)
    train_cities = set(train["pickup"]).union(set(train["delivery"]))
    val_check["has_unseen_city"] = ~(val_check["pickup"].isin(train_cities) & val_check["delivery"].isin(train_cities))

    summary = {
        "validation_rows": int(len(out_val)),
        "december_rows": int(len(out_dec)),
        "val_pred_min": round(float(out_val["predicted_rate"].min()), 2),
        "val_pred_median": round(float(out_val["predicted_rate"].median()), 2),
        "val_pred_mean": round(float(out_val["predicted_rate"].mean()), 2),
        "val_pred_max": round(float(out_val["predicted_rate"].max()), 2),
        "val_rpm_by_month": {
            m: round(float(g["pred_rpm"].mean()), 4) for m, g in val_check.groupby("month")
        },
        "val_rpm_by_equipment": {
            eq: round(float(g["pred_rpm"].mean()), 4) for eq, g in val_check.groupby("equipment")
        },
        "val_rpm_seen_vs_unseen_cities": {
            "seen_only": round(float(val_check.loc[~val_check["has_unseen_city"], "pred_rpm"].mean()), 4),
            "includes_unseen": round(float(val_check.loc[val_check["has_unseen_city"], "pred_rpm"].mean()), 4),
        },
        "december_chart_stats": {
            "dec01": round(float(out_dec["predicted_rate"].iloc[0]), 2),
            "dec15": round(float(out_dec["predicted_rate"].iloc[14]), 2),
            "dec25": round(float(out_dec["predicted_rate"].iloc[24]), 2),
            "dec31": round(float(out_dec["predicted_rate"].iloc[-1]), 2),
            "min": round(float(out_dec["predicted_rate"].min()), 2),
            "max": round(float(out_dec["predicted_rate"].max()), 2),
            "mean": round(float(out_dec["predicted_rate"].mean()), 2),
        },
        "component_dec_summary": component_dec_summary,
    }
    (ARTIFACTS_DIR / "final_prediction_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved validation_predictions.csv and data/december_chart_inputs.csv")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
