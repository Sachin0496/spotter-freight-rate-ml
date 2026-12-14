"""Model wrappers for freight rate prediction.

All models operate on `log(posted_rate / distance)` (unless `target_mode="rate"` is
explicitly requested for diagnostic ablation) and return raw dollar `posted_rate`
predictions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler


def _select_parametric_cols(X: pd.DataFrame) -> List[str]:
    candidates = [
        "log_distance",
        "inv_distance",
        "circuity",
        "is_min_dist_floor",
        "weight_10k",
        "weight_is_missing",
        "is_reefer",
        "is_flatbed",
        "reefer_x_logdist",
        "flatbed_x_logdist",
        "reefer_x_invdist",
        "flatbed_x_invdist",
        "reefer_x_weight",
        "flatbed_x_weight",
        "daily_mi",
        "daily_mi_sq",
        "daily_mi_x_reefer",
        "daily_mi_x_flatbed",
        "mi_within",
        "dow_sin",
        "dow_cos",
        "is_weekend",
        "t_year",
        "doy_sin1",
        "doy_cos1",
        "doy_sin2",
        "doy_cos2",
        "is_qem",
        "qem_frac",
        "qem_frac_sq",
        "qem_x_reefer",
        "qem_x_flatbed",
        "qem_sq_x_reefer",
        "qem_sq_x_flatbed",
        "is_holiday",
        "pickup_eb_eff",
        "delivery_eb_eff",
        "lane_eb_eff",
        "pickup_rbf3",
        "delivery_rbf3",
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
    ]
    return [c for c in candidates if c in X.columns]


def _build_spline_preprocessor(cols: List[str]) -> ColumnTransformer:
    spline_cols = [c for c in ("log_distance", "weight_10k", "daily_mi") if c in cols]
    other_cols = [c for c in cols if c not in spline_cols]
    return ColumnTransformer(
        transformers=[
            (
                "splines",
                Pipeline(
                    [
                        ("sp", SplineTransformer(n_knots=6, degree=3, include_bias=False)),
                        ("sc", StandardScaler()),
                    ]
                ),
                spline_cols,
            ),
            ("num", StandardScaler(), other_cols),
        ]
    )


@dataclass
class ParametricSplineHuber:
    """Smooth structured additive model with B-splines on distance, weight, and MI + Huber loss."""

    epsilon: float = 1.35
    alpha: float = 0.05
    cols_: List[str] = field(default_factory=list)
    pipe_: Optional[Pipeline] = None

    def fit(self, X: pd.DataFrame, y_log_rpm: np.ndarray) -> "ParametricSplineHuber":
        self.cols_ = _select_parametric_cols(X)
        pre = _build_spline_preprocessor(self.cols_)
        self.pipe_ = Pipeline(
            [
                ("pre", pre),
                ("reg", HuberRegressor(epsilon=self.epsilon, alpha=self.alpha, max_iter=2000)),
            ]
        )
        self.pipe_.fit(X[self.cols_], y_log_rpm)
        return self

    def predict_log_rpm(self, X: pd.DataFrame) -> np.ndarray:
        assert self.pipe_ is not None
        return self.pipe_.predict(X[self.cols_])

    def predict_rate(self, X: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log_rpm(X)) * X["distance"].to_numpy(dtype=float)


@dataclass
class ParametricSplineRidge:
    """Smooth structured additive model with B-splines + L2 Ridge regression on clean log-RPM."""

    alpha: float = 2.0
    cols_: List[str] = field(default_factory=list)
    pipe_: Optional[Pipeline] = None

    def fit(self, X: pd.DataFrame, y_log_rpm: np.ndarray) -> "ParametricSplineRidge":
        self.cols_ = _select_parametric_cols(X)
        pre = _build_spline_preprocessor(self.cols_)
        self.pipe_ = Pipeline(
            [
                ("pre", pre),
                ("reg", Ridge(alpha=self.alpha)),
            ]
        )
        self.pipe_.fit(X[self.cols_], y_log_rpm)
        return self

    def predict_log_rpm(self, X: pd.DataFrame) -> np.ndarray:
        assert self.pipe_ is not None
        return self.pipe_.predict(X[self.cols_])

    def predict_rate(self, X: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log_rpm(X)) * X["distance"].to_numpy(dtype=float)


def make_lgbm(params: Optional[Dict[str, Any]] = None) -> lgb.LGBMRegressor:
    defaults: Dict[str, Any] = {
        "n_estimators": 900,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 40,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "objective": "regression",
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }
    if params:
        defaults.update(params)
    return lgb.LGBMRegressor(**defaults)


def make_catboost(params: Optional[Dict[str, Any]] = None) -> CatBoostRegressor:
    defaults: Dict[str, Any] = {
        "iterations": 1200,
        "learning_rate": 0.04,
        "depth": 6,
        "l2_leaf_reg": 6.0,
        "loss_function": "RMSE",
        "random_seed": 42,
        "verbose": 0,
        "thread_count": -1,
    }
    if params:
        defaults.update(params)
    return CatBoostRegressor(**defaults)


def make_xgb(params: Optional[Dict[str, Any]] = None) -> xgb.XGBRegressor:
    defaults: Dict[str, Any] = {
        "n_estimators": 900,
        "learning_rate": 0.03,
        "max_depth": 5,
        "min_child_weight": 25,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "objective": "reg:squarederror",
        "tree_method": "hist",
        "random_state": 42,
        "n_jobs": -1,
    }
    if params:
        defaults.update(params)
    return xgb.XGBRegressor(**defaults)


@dataclass
class HybridResidualGBDT:
    """Two-stage model: ParametricSplineHuber base + strongly regularized GBDT on OOF residuals.

    Stage 1 owns smooth temporal trend (`t_year`, harmonics, quarter-end ramp) and additive curves;
    Stage 2 is trained on 5-fold out-of-fold Stage-1 residuals and excludes raw temporal drift/harmonic
    columns so tree splits cannot overfit or plateau during Nov-Dec extrapolation.
    """

    gbdt_kind: str = "lgbm"
    gbdt_params: Dict[str, Any] = field(default_factory=dict)
    n_oof_splits: int = 5
    base_: ParametricSplineHuber = field(default_factory=ParametricSplineHuber)
    gbdt_: Any = None
    gbdt_cols_: List[str] = field(default_factory=list)

    def _select_gbdt_cols(self, X: pd.DataFrame) -> List[str]:
        exclude = {"t_year", "doy_sin1", "doy_cos1", "doy_sin2", "doy_cos2"}
        return [c for c in X.columns if c not in exclude]

    def _make_gbdt(self) -> Any:
        if self.gbdt_kind == "lgbm":
            p = {
                "n_estimators": 350,
                "learning_rate": 0.02,
                "num_leaves": 15,
                "min_child_samples": 80,
                "reg_alpha": 2.0,
                "reg_lambda": 25.0,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
            }
            p.update(self.gbdt_params)
            return make_lgbm(p)
        if self.gbdt_kind == "catboost":
            p = {
                "iterations": 450,
                "learning_rate": 0.03,
                "depth": 4,
                "l2_leaf_reg": 25.0,
            }
            p.update(self.gbdt_params)
            return make_catboost(p)
        if self.gbdt_kind == "xgb":
            p = {
                "n_estimators": 350,
                "learning_rate": 0.02,
                "max_depth": 4,
                "min_child_weight": 60,
                "reg_alpha": 2.0,
                "reg_lambda": 25.0,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
            }
            p.update(self.gbdt_params)
            return make_xgb(p)
        raise ValueError(f"Unknown gbdt_kind={self.gbdt_kind}")

    def fit(self, X: pd.DataFrame, y_log_rpm: np.ndarray) -> "HybridResidualGBDT":
        kf = KFold(n_splits=self.n_oof_splits, shuffle=True, random_state=42)
        oof_base = np.empty(len(X), dtype=float)
        for tr_i, va_i in kf.split(X):
            m_fold = ParametricSplineHuber().fit(X.iloc[tr_i], y_log_rpm[tr_i])
            oof_base[va_i] = m_fold.predict_log_rpm(X.iloc[va_i])

        self.base_ = ParametricSplineHuber().fit(X, y_log_rpm)
        resid_oof = y_log_rpm - oof_base

        self.gbdt_cols_ = self._select_gbdt_cols(X)
        self.gbdt_ = self._make_gbdt()
        self.gbdt_.fit(X[self.gbdt_cols_], resid_oof)
        return self

    def predict_log_rpm(self, X: pd.DataFrame) -> np.ndarray:
        return self.base_.predict_log_rpm(X) + self.gbdt_.predict(X[self.gbdt_cols_])

    def predict_rate(self, X: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log_rpm(X)) * X["distance"].to_numpy(dtype=float)
