"""Forensic Exploratory Data Analysis for the Spotter Freight Rate Assessment.

Investigates:
1. Schema, missingness, negative weights, distance floor, and target outliers.
2. The `quote_signal` monthly regime-flip / pure-noise trap across train vs validation.
3. Spatial structure and generalization to the 8 unseen validation cities.
4. Temporal decomposition: market_index (noise vs signal, lag), day-of-week,
   quarter-end surges, month-end effects, annual harmonics vs trend, and holidays.
5. Equipment-specific and weight/distance functional relationships.

Generates publication-quality figures in `artifacts/eda/` and a JSON summary in
`artifacts/eda_summary.json`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
EDA_DIR = ROOT / "artifacts" / "eda"
EDA_DIR.mkdir(parents=True, exist_ok=True)

TEAL = "#064A56"
TEAL_LIGHT = "#1A7F8E"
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


def haversine_miles(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Compute great-circle distance in statute miles."""
    r = 3958.8
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def fit_base_structural_model(df: pd.DataFrame) -> tuple[pd.Series, dict]:
    """Fit a robust base model on core physical/spatial features (no date/MI) to isolate temporal residuals."""
    clean_mask = (df["posted_rate"] / df["distance"]).between(0.75, 4.8)
    sub = df.loc[clean_mask].copy()

    w_abs = sub["weight"].abs()
    w_med = w_abs.median()
    w_fill = w_abs.fillna(w_med) / 10_000.0

    X = pd.DataFrame(
        {
            "log_dist": np.log(sub["distance"]),
            "inv_dist": 100.0 / sub["distance"],
            "weight_10k": w_fill,
            "is_reefer": (sub["equipment"] == "Reefer").astype(float),
            "is_flatbed": (sub["equipment"] == "Flatbed").astype(float),
            "reefer_x_logdist": ((sub["equipment"] == "Reefer").astype(float)) * np.log(sub["distance"]),
            "flatbed_x_logdist": ((sub["equipment"] == "Flatbed").astype(float)) * np.log(sub["distance"]),
            "p_lat": sub["pickup_lat"],
            "p_lon": sub["pickup_lon"],
            "d_lat": sub["delivery_lat"],
            "d_lon": sub["delivery_lon"],
        },
        index=sub.index,
    )
    y = np.log(sub["posted_rate"] / sub["distance"])
    reg = HuberRegressor(max_iter=2000, alpha=1e-3).fit(X, y)

    w_all = df["weight"].abs().fillna(w_med) / 10_000.0
    X_all = pd.DataFrame(
        {
            "log_dist": np.log(df["distance"]),
            "inv_dist": 100.0 / df["distance"],
            "weight_10k": w_all,
            "is_reefer": (df["equipment"] == "Reefer").astype(float),
            "is_flatbed": (df["equipment"] == "Flatbed").astype(float),
            "reefer_x_logdist": ((df["equipment"] == "Reefer").astype(float)) * np.log(df["distance"]),
            "flatbed_x_logdist": ((df["equipment"] == "Flatbed").astype(float)) * np.log(df["distance"]),
            "p_lat": df["pickup_lat"],
            "p_lon": df["pickup_lon"],
            "d_lat": df["delivery_lat"],
            "d_lon": df["delivery_lon"],
        },
        index=df.index,
    )
    base_pred = pd.Series(reg.predict(X_all), index=df.index)
    resid = np.log(df["posted_rate"] / df["distance"]) - base_pred
    coefs = dict(zip(X.columns, [float(c) for c in reg.coef_]))
    coefs["intercept"] = float(reg.intercept_)
    return resid, coefs


def main() -> None:
    train = pd.read_csv(DATA_DIR / "train_test.csv")
    val = pd.read_csv(DATA_DIR / "validation.csv")
    dec = pd.read_csv(DATA_DIR / "december_chart_inputs_raw.csv")

    train["date_dt"] = pd.to_datetime(train["date"])
    val["date_dt"] = pd.to_datetime(val["date"])
    train["month"] = train["date_dt"].dt.to_period("M").astype(str)
    val["month"] = val["date_dt"].dt.to_period("M").astype(str)
    train["rpm"] = train["posted_rate"] / train["distance"]

    # 1. Basic & data-quality stats
    train_cities = set(train["pickup"]).union(set(train["delivery"]))
    val_cities = set(val["pickup"]).union(set(val["delivery"]))
    unseen_cities = sorted(val_cities - train_cities)
    val_unseen_mask = val["pickup"].isin(unseen_cities) | val["delivery"].isin(unseen_cities)

    train_hav = haversine_miles(
        train["pickup_lat"].to_numpy(),
        train["pickup_lon"].to_numpy(),
        train["delivery_lat"].to_numpy(),
        train["delivery_lon"].to_numpy(),
    )
    val_hav = haversine_miles(
        val["pickup_lat"].to_numpy(),
        val["pickup_lon"].to_numpy(),
        val["delivery_lat"].to_numpy(),
        val["delivery_lon"].to_numpy(),
    )

    # 2. Structural residuals (physical/spatial removed -> isolates temporal + outliers)
    log_resid, base_coefs = fit_base_structural_model(train)
    train["log_resid"] = log_resid
    core_mask = train["log_resid"].abs() < 0.35
    core = train.loc[core_mask].copy()

    # Check exact outlier thresholds
    outlier_low = int((train["log_resid"] <= -0.35).sum())
    outlier_high = int((train["log_resid"] >= 0.35).sum())
    print(f"Core rows (|log_resid| < 0.35): {core_mask.sum()} / {len(train)} "
          f"({100*core_mask.mean():.2f}%), low={outlier_low}, high={outlier_high}")
    print("Core log_resid std:", round(float(core["log_resid"].std()), 5))

    # 3. Quote signal monthly correlation + distributions
    qs_monthly = []
    for mo, grp in train.groupby("month"):
        c_all = float(grp["quote_signal"].corr(grp["rpm"]))
        grp_c = grp.loc[grp["log_resid"].abs() < 0.35]
        c_core = float(grp_c["quote_signal"].corr(grp_c["rpm"]))
        qs_monthly.append(
            {
                "month": mo,
                "corr_all_rpm": round(c_all, 4),
                "corr_core_rpm": round(c_core, 4),
                "qs_mean": round(float(grp["quote_signal"].mean()), 4),
                "qs_std": round(float(grp["quote_signal"].std()), 4),
            }
        )
    print("\n=== QUOTE_SIGNAL MONTHLY STATS ===")
    for row in qs_monthly:
        print(row)

    # 4. Daily market_index vs within-day market_index
    daily_mi_tr = train.groupby("date_dt")["market_index"].mean()
    daily_mi_va = val.groupby("date_dt")["market_index"].mean()
    core["daily_mi"] = core["date_dt"].map(daily_mi_tr)
    core["mi_within_day"] = core["market_index"] - core["daily_mi"]

    within_day_corr = float(core["mi_within_day"].corr(core["log_resid"]))
    daily_df = (
        core.groupby("date_dt")
        .agg(
            mean_resid=("log_resid", "mean"),
            med_resid=("log_resid", "median"),
            n=("log_resid", "size"),
        )
        .sort_index()
    )
    daily_df["daily_mi"] = daily_mi_tr
    daily_df["dow"] = daily_df.index.day_of_week
    daily_df["dom"] = daily_df.index.day
    daily_df["doy"] = daily_df.index.day_of_year
    daily_df["quarter"] = daily_df.index.quarter
    q_end_dates = pd.to_datetime(["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"])
    daily_df["days_to_qend"] = [
        min(int((qe - d).days) for qe in q_end_dates if qe >= d) for d in daily_df.index
    ]
    daily_df["days_in_month"] = daily_df.index.days_in_month
    daily_df["days_to_mend"] = daily_df["days_in_month"] - daily_df["dom"]

    print("\n=== MARKET_INDEX SIGNAL VS NOISE ===")
    print("Within-day (mi - daily_mi) corr with log_resid:", round(within_day_corr, 5))
    for lag in range(0, 6):
        c_lag = float(daily_df["mean_resid"].corr(daily_df["daily_mi"].shift(lag)))
        print(f"  Daily corr(mean_resid, daily_mi lag {lag}): {c_lag:.4f}")

    # Regress daily mean_resid on daily_mi + harmonics + quarter-end + DOW to inspect exact coefficients
    mi_centered = daily_df["daily_mi"] - 1.0
    # Check quarter-end curve by days_to_qend (0..30)
    # First fit simple linear daily_mi + 1 harmonic on non-qend days (days_to_qend > 18)
    non_qe = daily_df[daily_df["days_to_qend"] > 18]
    X_nq = np.column_stack(
        [
            np.ones(len(non_qe)),
            non_qe["daily_mi"].to_numpy(),
            np.sin(2 * np.pi * non_qe["doy"].to_numpy() / 365.25),
            np.cos(2 * np.pi * non_qe["doy"].to_numpy() / 365.25),
        ]
    )
    beta_nq, *_ = np.linalg.lstsq(X_nq, non_qe["mean_resid"].to_numpy(), rcond=None)
    X_all_d = np.column_stack(
        [
            np.ones(len(daily_df)),
            daily_df["daily_mi"].to_numpy(),
            np.sin(2 * np.pi * daily_df["doy"].to_numpy() / 365.25),
            np.cos(2 * np.pi * daily_df["doy"].to_numpy() / 365.25),
        ]
    )
    daily_df["resid_after_mi_season"] = daily_df["mean_resid"] - X_all_d @ beta_nq

    print("\n=== QUARTER-END CURVE (days_to_qend 0..25, avg across Q1/Q2/Q3) ===")
    qe_curve = (
        daily_df[daily_df["days_to_qend"] <= 25]
        .groupby("days_to_qend")["resid_after_mi_season"]
        .agg(["mean", "count"])
        .sort_index()
    )
    for dtq, r in qe_curve.iterrows():
        print(f"  days_to_qend={dtq:2d}: mean_extra_log_rpm={r['mean']:+.4f} (n={int(r['count'])})")

    # Check non-quarter-end month-end curve
    non_qe_months = daily_df[~daily_df.index.month.isin([3, 6, 9])]
    me_curve = (
        non_qe_months[non_qe_months["days_to_mend"] <= 10]
        .groupby("days_to_mend")["resid_after_mi_season"]
        .mean()
    )
    print("\n=== NON-QUARTER-END MONTH-END CURVE (days_to_mend 0..10) ===")
    for dtm, val_m in me_curve.items():
        print(f"  days_to_mend={dtm:2d}: mean_extra_log_rpm={val_m:+.4f}")

    # Check DOW effect BEFORE and AFTER controlling for daily_mi
    print("\n=== DAY-OF-WEEK EFFECT (before vs after daily_mi) ===")
    for dow in range(7):
        sub_d = daily_df[daily_df["dow"] == dow]
        print(
            f"  dow={dow}: raw_resid={sub_d['mean_resid'].mean():+.4f}, "
            f"after_mi_season={sub_d['resid_after_mi_season'].mean():+.4f}, "
            f"mean_mi={sub_d['daily_mi'].mean():.4f}"
        )

    # Check US holidays in Jan-Oct 2025
    holidays = {
        "2025-01-01": "NewYear",
        "2025-01-20": "MLK",
        "2025-02-17": "Presidents",
        "2025-05-26": "Memorial",
        "2025-06-19": "Juneteenth",
        "2025-07-04": "July4",
        "2025-09-01": "LaborDay",
        "2025-10-13": "Columbus",
    }
    print("\n=== US HOLIDAYS RESIDUALS ===")
    for hdate, hname in holidays.items():
        dt = pd.Timestamp(hdate)
        if dt in daily_df.index:
            r = daily_df.loc[dt]
            print(
                f"  {hdate} ({hname:10s}): mean_resid={r['mean_resid']:+.4f}, "
                f"after_mi_season={r['resid_after_mi_season']:+.4f}, mi={r['daily_mi']:.4f}"
            )

    # Check equipment-specific monthly residuals
    print("\n=== EQUIPMENT MONTHLY LOG_RESIDUALS (core rows) ===")
    eq_mo = core.groupby(["month", "equipment"])["log_resid"].mean().unstack()
    print(eq_mo.round(4).to_string())

    # Check annual seasonality vs linear trend on Jan-Jun -> Jul-Oct split!
    print("\n=== JAN-JUN TRAIN -> JUL-OCT TEST TEMPORAL EXTRAPOLATION CHECK ===")
    non_qe_full = daily_df[daily_df["days_to_qend"] > 10].copy()
    tr_d = non_qe_full[non_qe_full.index < "2025-07-01"]
    va_d = non_qe_full[non_qe_full.index >= "2025-07-01"]
    t_tr = (tr_d.index - pd.Timestamp("2025-01-01")).days.to_numpy() / 365.25
    t_va = (va_d.index - pd.Timestamp("2025-01-01")).days.to_numpy() / 365.25

    specs = {
        "mi_only": (
            lambda df_x, t: np.column_stack([np.ones(len(df_x)), df_x["daily_mi"].to_numpy()])
        ),
        "mi_plus_linear_trend": (
            lambda df_x, t: np.column_stack([np.ones(len(df_x)), df_x["daily_mi"].to_numpy(), t])
        ),
        "mi_plus_fourier1": (
            lambda df_x, t: np.column_stack(
                [
                    np.ones(len(df_x)),
                    df_x["daily_mi"].to_numpy(),
                    np.sin(2 * np.pi * t),
                    np.cos(2 * np.pi * t),
                ]
            )
        ),
        "mi_plus_fourier1_and_trend": (
            lambda df_x, t: np.column_stack(
                [
                    np.ones(len(df_x)),
                    df_x["daily_mi"].to_numpy(),
                    np.sin(2 * np.pi * t),
                    np.cos(2 * np.pi * t),
                    t,
                ]
            )
        ),
    }
    extrap_res = {}
    for name, fn in specs.items():
        Xtr = fn(tr_d, t_tr)
        Xva = fn(va_d, t_va)
        b, *_ = np.linalg.lstsq(Xtr, tr_d["mean_resid"].to_numpy(), rcond=None)
        pred_va = Xva @ b
        rmse = float(np.sqrt(np.mean((va_d["mean_resid"].to_numpy() - pred_va) ** 2)))
        mae = float(np.mean(np.abs(va_d["mean_resid"].to_numpy() - pred_va)))
        bias = float(np.mean(pred_va - va_d["mean_resid"].to_numpy()))
        extrap_res[name] = {"rmse": round(rmse, 5), "mae": round(mae, 5), "bias": round(bias, 5)}
        print(f"  {name:28s}: Jul-Oct RMSE={rmse:.5f}, MAE={mae:.5f}, bias={bias:+.5f}")

    # 5. Spatial Leave-One-City-Out test on city log-residuals!
    city_xy = (
        train.groupby("pickup")[["pickup_lat", "pickup_lon"]]
        .first()
        .rename(columns={"pickup_lat": "lat", "pickup_lon": "lon"})
    )
    # Recompute raw log(rpm) after removing only distance+equipment+weight (not lat/lon!)
    w_abs = core["weight"].abs().fillna(core["weight"].abs().median()) / 10_000.0
    X_nodist = pd.DataFrame(
        {
            "log_dist": np.log(core["distance"]),
            "inv_dist": 100.0 / core["distance"],
            "weight_10k": w_abs,
            "is_reefer": (core["equipment"] == "Reefer").astype(float),
            "is_flatbed": (core["equipment"] == "Flatbed").astype(float),
        }
    )
    reg_noxy = HuberRegressor(max_iter=2000).fit(X_nodist, np.log(core["rpm"]))
    core["city_raw_res"] = np.log(core["rpm"]) - reg_noxy.predict(X_nodist)
    p_eff = core.groupby("pickup")["city_raw_res"].mean()
    d_eff = core.groupby("delivery")["city_raw_res"].mean()

    cities = sorted(p_eff.index)
    coords = city_xy.loc[cities, ["lat", "lon"]].to_numpy()
    p_vals = p_eff.loc[cities].to_numpy()
    d_vals = d_eff.loc[cities].to_numpy()

    loco_p, loco_d = [], []
    for i in range(len(cities)):
        dists = np.sqrt(np.sum((coords - coords[i]) ** 2, axis=1))
        dists[i] = np.inf
        w = np.exp(-0.5 * (dists / 3.0) ** 2)
        w /= w.sum()
        loco_p.append(float(np.dot(w, p_vals)))
        loco_d.append(float(np.dot(w, d_vals)))
    loco_p = np.array(loco_p)
    loco_d = np.array(loco_d)
    r2_p = 1.0 - float(np.sum((p_vals - loco_p) ** 2) / np.sum((p_vals - p_vals.mean()) ** 2))
    r2_d = 1.0 - float(np.sum((d_vals - loco_d) ** 2) / np.sum((d_vals - d_vals.mean()) ** 2))
    print(f"\n=== LEAVE-ONE-CITY-OUT SPATIAL RBF (sigma=3 deg) R2: pickup={r2_p:.4f}, delivery={r2_d:.4f} ===")

    # 6. Historical Lexington -> Fort Wayne loads & December MI check
    lex_fw = train[(train["pickup"] == "Lexington") & (train["delivery"] == "Fort Wayne")]
    print(f"\n=== LEXINGTON -> FORT WAYNE IN TRAIN (n={len(lex_fw)}) ===")
    print(
        lex_fw[["date", "distance", "equipment", "weight", "market_index", "posted_rate"]]
        .head(6)
        .to_string(index=False)
    )
    print(
        "  Dry Van Lex->FW mean rate:",
        round(float(lex_fw.loc[lex_fw["equipment"] == "Dry Van", "posted_rate"].mean()), 2),
        "min/max:",
        round(float(lex_fw.loc[lex_fw["equipment"] == "Dry Van", "posted_rate"].min()), 2),
        round(float(lex_fw.loc[lex_fw["equipment"] == "Dry Van", "posted_rate"].max()), 2),
    )

    # 7. Generate Publication-Quality EDA Figures
    # Fig 1: quote_signal Trap
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=180)
    mos = [r["month"][5:] + "/25" for r in qs_monthly]
    corrs = [r["corr_core_rpm"] for r in qs_monthly]
    bar_colors = [TEAL if c > 0.1 else (CORAL if c < -0.1 else SLATE) for c in corrs]
    axes[0].bar(mos, corrs, color=bar_colors, width=0.62, edgecolor="none")
    axes[0].axhline(0, color="#333333", linewidth=0.9)
    axes[0].set_ylim(-1.22, 1.22)
    axes[0].set_title("A. Monthly Corr(quote_signal, Rate/Mile) Flips Sign", loc="left", fontsize=11.5, fontweight="bold")
    axes[0].set_ylabel("Pearson r (clean loads)")
    axes[0].grid(axis="y", color=GRID_GRAY, linewidth=0.7)
    for i, c in enumerate(corrs):
        axes[0].text(i, c + (0.04 if c >= 0 else -0.11), f"{c:+.2f}", ha="center", fontsize=8, color="#223036")

    bins = np.linspace(1.0, 3.1, 45)
    axes[1].hist(train["quote_signal"], bins=bins, density=True, alpha=0.35, color=SLATE, label="Train Jan-Oct (std=0.28)")
    axes[1].hist(
        train.loc[train["month"] == "2025-08", "quote_signal"],
        bins=bins,
        density=True,
        histtype="step",
        linewidth=2.0,
        color=AMBER,
        label="Train Aug 2025 noise (std=0.22)",
    )
    axes[1].hist(
        val["quote_signal"],
        bins=bins,
        density=True,
        histtype="step",
        linewidth=2.2,
        color=CORAL,
        label="Validation Nov-Dec (std=0.22)",
    )
    axes[1].set_title("B. Validation quote_signal Matches Aug Noise Regime", loc="left", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("quote_signal")
    axes[1].set_ylabel("Density")
    axes[1].legend(frameon=False, fontsize=8.5)
    axes[1].grid(axis="y", color=GRID_GRAY, linewidth=0.7)
    fig.tight_layout()
    fig.savefig(EDA_DIR / "fig1_quote_signal_trap.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Temporal Decomposition
    fig = plt.figure(figsize=(11.8, 7.2), dpi=180)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.40, wspace=0.28)
    ax0 = fig.add_subplot(gs[0, :])
    ax0_r = ax0.twinx()
    ax0.plot(daily_df.index, daily_df["mean_resid"], color=TEAL, linewidth=1.6, label="Adjusted log(Rate/Mile) residual")
    ax0_r.plot(daily_df.index, daily_df["daily_mi"], color=AMBER, linewidth=1.2, alpha=0.85, label="Daily mean market_index")
    ax0.set_ylim(-0.085, 0.095)
    for qs_s, qs_e, lbl in [
        ("2025-03-17", "2025-03-31", "Q1-end"),
        ("2025-06-16", "2025-06-30", "Q2-end"),
        ("2025-09-16", "2025-09-30", "Q3-end"),
    ]:
        ax0.axvspan(pd.Timestamp(qs_s), pd.Timestamp(qs_e), color=CORAL, alpha=0.12)
        ax0.text(pd.Timestamp(qs_s) + pd.Timedelta(days=1), 0.080, lbl, fontsize=8.5, color=CORAL, fontweight="bold")
    ax0.set_title("A. Daily Adjusted Log(Rate/Mile) vs. Market Index (Jan-Oct 2025)", loc="left", fontsize=11.5, fontweight="bold", pad=10)
    ax0.set_ylabel("Residual log(Rate/Mile)", color=TEAL)
    ax0_r.set_ylabel("Daily market_index", color=AMBER)
    ax0_r.spines["top"].set_visible(False)
    ax0.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax0.grid(axis="y", color=GRID_GRAY, linewidth=0.7)

    ax1 = fig.add_subplot(gs[1, 0])
    q_x = qe_curve.index.to_numpy()
    q_y = qe_curve["mean"].to_numpy()
    ax1.plot(q_x, q_y * 100.0, marker="o", markersize=4, color=CORAL, linewidth=2.0)
    ax1.axhline(0, color="#333333", linewidth=0.8, linestyle="--")
    ax1.invert_xaxis()
    ax1.set_title("B. Quarter-End Surge (After MI & Season)", loc="left", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Days remaining until quarter end (countdown)")
    ax1.set_ylabel("Extra rate lift (%)")
    ax1.grid(color=GRID_GRAY, linewidth=0.7)

    ax2 = fig.add_subplot(gs[1, 1])
    dows = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    raw_dow = [daily_df.loc[daily_df["dow"] == i, "mean_resid"].mean() * 100 for i in range(7)]
    res_dow = [daily_df.loc[daily_df["dow"] == i, "resid_after_mi_season"].mean() * 100 for i in range(7)]
    x_i = np.arange(7)
    ax2.bar(x_i - 0.18, raw_dow, width=0.36, color=TEAL, label="Before controlling for market_index")
    ax2.bar(x_i + 0.18, res_dow, width=0.36, color=SLATE, alpha=0.65, label="Residual after market_index")
    ax2.axhline(0, color="#333333", linewidth=0.8)
    ax2.set_xticks(x_i, dows)
    ax2.set_title("C. Weekly Rhythm Captured via Market Index", loc="left", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Mean deviation (%)")
    ax2.legend(frameon=False, fontsize=8)
    ax2.grid(axis="y", color=GRID_GRAY, linewidth=0.7)
    fig.savefig(EDA_DIR / "fig2_temporal_decomposition.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Spatial smoothness & 8 unseen validation cities
    val_city_xy = (
        val.groupby("pickup")[["pickup_lat", "pickup_lon"]]
        .first()
        .rename(columns={"pickup_lat": "lat", "pickup_lon": "lon"})
    )
    unseen_xy = val_city_xy.loc[unseen_cities]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=180, gridspec_kw={"width_ratios": [1.4, 1.0]})
    sc = axes[0].scatter(
        coords[:, 1],
        coords[:, 0],
        c=p_vals * 100.0,
        cmap="coolwarm",
        s=55,
        edgecolor="#223036",
        linewidth=0.6,
        label="64 Train cities",
    )
    axes[0].scatter(
        unseen_xy["lon"],
        unseen_xy["lat"],
        marker="*",
        s=150,
        color="#FFD166",
        edgecolor="#111111",
        linewidth=0.9,
        zorder=5,
        label="8 Unseen Val cities (12.1% rows)",
    )
    for cname, row in unseen_xy.iterrows():
        axes[0].annotate(cname, (row["lon"], row["lat"]), xytext=(4, 3), textcoords="offset points", fontsize=7.5, fontweight="bold")
    cbar = fig.colorbar(sc, ax=axes[0], shrink=0.82)
    cbar.set_label("City pickup effect (%)")
    axes[0].set_title("A. Spatial Rate Surface & Unseen Validation Cities", loc="left", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Longitude")
    axes[0].set_ylabel("Latitude")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    axes[0].grid(color=GRID_GRAY, linewidth=0.5)

    axes[1].scatter(p_vals * 100.0, loco_p * 100.0, color=TEAL, alpha=0.85, s=42)
    lims = [min(p_vals.min(), loco_p.min()) * 100 - 0.5, max(p_vals.max(), loco_p.max()) * 100 + 0.5]
    axes[1].plot(lims, lims, "--", color=CORAL, linewidth=1.2)
    axes[1].set_xlim(lims)
    axes[1].set_ylim(lims)
    axes[1].set_title(f"B. Leave-One-City-Out RBF Prediction (R²={r2_p:.2f})", loc="left", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Actual train city pickup effect (%)")
    axes[1].set_ylabel("Spatial RBF out-of-city prediction (%)")
    axes[1].grid(color=GRID_GRAY, linewidth=0.7)
    fig.tight_layout()
    fig.savefig(EDA_DIR / "fig3_spatial_unseen_cities.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 4: Data Quality (negative weights + target outliers)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=180)
    pos_w = train.loc[core_mask & (train["weight"] > 0)].sample(2500, random_state=42)
    neg_w = train.loc[core_mask & (train["weight"] < 0)]
    axes[0].scatter(pos_w["weight"] / 1000.0, pos_w["rpm"], s=8, alpha=0.25, color=TEAL, label="Valid positive weights")
    axes[0].scatter(neg_w["weight"] / 1000.0, neg_w["rpm"], s=14, alpha=0.65, color=CORAL, label=f"Sign-flipped (n={len(neg_w)} train, 145 val)")
    axes[0].axvline(0, color="#333333", linewidth=0.9, linestyle="--")
    axes[0].set_title("A. Weight Sign-Flip Corruption Diagnosis", loc="left", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Weight (1,000 lb)")
    axes[0].set_ylabel("Posted Rate / Mile ($)")
    axes[0].legend(frameon=False, fontsize=8.2)
    axes[0].grid(color=GRID_GRAY, linewidth=0.7)

    clipped = np.clip(train["log_resid"], -1.6, 1.9)
    axes[1].hist(clipped, bins=85, color=TEAL, alpha=0.85, log=True)
    axes[1].axvline(-0.35, color=CORAL, linestyle="--", linewidth=1.2)
    axes[1].axvline(0.35, color=CORAL, linestyle="--", linewidth=1.2, label=f"±0.35 log-residual ({outlier_low+outlier_high} outliers, 1.0%)")
    axes[1].set_title("B. Log-Residual Target Distribution (Log Count)", loc="left", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("log(posted_rate / base_expected_rate)")
    axes[1].set_ylabel("Row count (log scale)")
    axes[1].legend(frameon=False, fontsize=8.2)
    axes[1].grid(axis="y", color=GRID_GRAY, linewidth=0.7)
    fig.tight_layout()
    fig.savefig(EDA_DIR / "fig4_data_quality_outliers.png", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "train_rows": int(len(train)),
        "val_rows": int(len(val)),
        "train_date_range": [str(train["date"].min()), str(train["date"].max())],
        "val_date_range": [str(val["date"].min()), str(val["date"].max())],
        "train_cities": len(train_cities),
        "val_cities": len(val_cities),
        "unseen_cities": unseen_cities,
        "val_unseen_city_rows": int(val_unseen_mask.sum()),
        "val_unseen_city_pct": round(float(100 * val_unseen_mask.mean()), 2),
        "train_missing_weight": int(train["weight"].isna().sum()),
        "val_missing_weight": int(val["weight"].isna().sum()),
        "train_negative_weight": int((train["weight"] < 0).sum()),
        "val_negative_weight": int((val["weight"] < 0).sum()),
        "train_missing_market_index": int(train["market_index"].isna().sum()),
        "val_missing_market_index": int(val["market_index"].isna().sum()),
        "train_distance_floor_70": int((train["distance"] <= 70.1).sum()),
        "val_distance_floor_70": int((val["distance"] <= 70.1).sum()),
        "train_bad_circuity_gt2": int((train["distance"] / np.maximum(train_hav, 1.0) > 2.0).sum()),
        "val_bad_circuity_gt2": int((val["distance"] / np.maximum(val_hav, 1.0) > 2.0).sum()),
        "train_core_rows": int(core_mask.sum()),
        "train_outlier_low": outlier_low,
        "train_outlier_high": outlier_high,
        "core_log_resid_std": round(float(core["log_resid"].std()), 5),
        "within_day_mi_corr_with_resid": round(within_day_corr, 5),
        "loco_spatial_r2": {"pickup": round(r2_p, 4), "delivery": round(r2_d, 4)},
        "jan_jun_to_jul_oct_extrapolation": extrap_res,
        "quote_signal_monthly": qs_monthly,
        "base_structural_coefs": base_coefs,
    }
    (ROOT / "artifacts" / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved EDA plots and artifacts/eda_summary.json successfully.")


if __name__ == "__main__":
    main()
