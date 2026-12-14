"""Validation splits and evaluation metrics for freight rate prediction.

Implements:
1. Expanding-window monthly temporal CV (5 folds: Jun..Oct 2025).
2. Two-month horizon causal CV (mirrors Nov-Dec horizon: Jan-Jul -> Aug-Sep, Jan-Aug -> Sep-Oct).
3. Spatio-temporal unseen-city CV (holds out 8 geographically stratified cities from train folds
   and evaluates on validation rows touching those unseen cities).
4. Optional random K-fold split ONLY for the diagnostic `quote_signal` leakage ablation.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.model_selection import KFold


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute regression metrics on raw dollar rates."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    err = yp - yt
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    medae = float(np.median(abs_err))
    mape = float(np.mean(abs_err / np.maximum(yt, 1e-6)) * 100.0)
    wape = float(np.sum(abs_err) / np.maximum(np.sum(yt), 1e-6) * 100.0)
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    bias = float(np.mean(err))
    return {
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "medae": round(medae, 3),
        "mape": round(mape, 3),
        "wape": round(wape, 3),
        "r2": round(r2, 5),
        "bias": round(bias, 3),
    }


def identify_clean_target_mask(df: pd.DataFrame) -> np.ndarray:
    """Identify non-corrupted target rows (~98.6%) for diagnostic clean-slice reporting.

    Note: NEVER used to drop validation rows in primary ALL-row metrics; reported alongside ALL.
    """
    rpm = df["posted_rate"].to_numpy(dtype=float) / df["distance"].to_numpy(dtype=float)
    coarse = (rpm >= 0.70) & (rpm <= 5.0)
    w_fill = df["weight_abs"].fillna(df["weight_abs"].median()).to_numpy(dtype=float) / 10_000.0
    X = np.column_stack(
        [
            np.log(df["distance"].to_numpy(dtype=float)),
            100.0 / df["distance"].to_numpy(dtype=float),
            w_fill,
            (df["equipment"] == "Reefer").to_numpy(dtype=float),
            (df["equipment"] == "Flatbed").to_numpy(dtype=float),
            df["pickup_lat"].to_numpy(dtype=float),
            df["pickup_lon"].to_numpy(dtype=float),
            df["delivery_lat"].to_numpy(dtype=float),
            df["delivery_lon"].to_numpy(dtype=float),
            df["daily_mi"].to_numpy(dtype=float),
        ]
    )
    y = np.log(rpm)
    reg = HuberRegressor(max_iter=2000).fit(X[coarse], y[coarse])
    resid = np.abs(y - reg.predict(X))
    return resid < 0.35


def get_expanding_temporal_folds(df: pd.DataFrame) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """5 expanding monthly temporal folds: train <= month k-1, val == month k."""
    ym = df["date_dt"].dt.to_period("M").astype(str)
    val_months = ["2025-06", "2025-07", "2025-08", "2025-09", "2025-10"]
    folds = []
    for m in val_months:
        tr_idx = np.where(ym < m)[0]
        va_idx = np.where(ym == m)[0]
        folds.append((m, tr_idx, va_idx))
    return folds


def get_two_month_horizon_folds(df: pd.DataFrame) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Two-month causal horizon splits mirroring Nov-Dec validation horizon."""
    ym = df["date_dt"].dt.to_period("M").astype(str)
    specs = [
        ("2025-08..09", ym <= "2025-07", ym.isin(["2025-08", "2025-09"])),
        ("2025-09..10", ym <= "2025-08", ym.isin(["2025-09", "2025-10"])),
    ]
    return [(name, np.where(tr)[0], np.where(va)[0]) for name, tr, va in specs]


def select_stratified_holdout_cities(df: pd.DataFrame, n_cities: int = 8) -> List[str]:
    """Select 8 geographically stratified cities from the 64 train cities for unseen-city CV."""
    coords = (
        df.groupby("pickup")[["pickup_lat", "pickup_lon"]]
        .first()
        .sort_values(["pickup_lon", "pickup_lat"])
    )
    idx = np.linspace(3, len(coords) - 4, n_cities, dtype=int)
    return list(coords.index[idx])


def get_unseen_city_temporal_folds(
    df: pd.DataFrame, holdout_cities: List[str]
) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Expanding temporal folds where `holdout_cities` are removed from training and isolated in val."""
    ym = df["date_dt"].dt.to_period("M").astype(str)
    touches_holdout = (df["pickup"].isin(holdout_cities) | df["delivery"].isin(holdout_cities)).to_numpy()
    folds = []
    for m in ["2025-06", "2025-07", "2025-08", "2025-09", "2025-10"]:
        tr_idx = np.where((ym < m) & (~touches_holdout))[0]
        va_idx = np.where((ym == m) & touches_holdout)[0]
        folds.append((m, tr_idx, va_idx))
    return folds


def get_random_kfold(df: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Random 5-fold CV (used ONLY for the diagnostic leakage ablation)."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(f"rf{i+1}", tr, va) for i, (tr, va) in enumerate(kf.split(df))]
