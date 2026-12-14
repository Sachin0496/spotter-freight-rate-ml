"""Leak-free feature engineering for freight rate prediction.

All target-dependent statistics (outlier trimming mask, equipment weight medians,
leave-one-city-out spatial RBF surfaces, and Empirical-Bayes city/lane effects)
are fit strictly inside `fit(train_df, y_rate)` on training folds only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


Q_END_DATES = pd.to_datetime(
    [
        "2025-03-31",
        "2025-06-30",
        "2025-09-30",
        "2025-12-31",
        "2026-03-31",
    ]
)

US_HOLIDAYS = pd.to_datetime(
    [
        "2025-01-01",
        "2025-01-20",
        "2025-02-17",
        "2025-05-26",
        "2025-06-19",
        "2025-07-04",
        "2025-09-01",
        "2025-10-13",
        "2025-11-11",
        "2025-11-27",
        "2025-12-25",
    ]
)


def haversine_miles(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Compute great-circle distance in statute miles."""
    r = 3958.8
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def bearing_sin_cos(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute sine and cosine of initial forward bearing."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(lon2 - lon1)
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    theta = np.arctan2(y, x)
    return np.sin(theta), np.cos(theta)


def days_to_quarter_end(dates: pd.Series) -> np.ndarray:
    """Vectorized countdown in days to the end of the calendar quarter."""
    dt_vals = dates.to_numpy(dtype="datetime64[D]")
    q_vals = Q_END_DATES.to_numpy(dtype="datetime64[D]")
    diff = q_vals[None, :] - dt_vals[:, None]
    diff_days = diff.astype("timedelta64[D]").astype(int)
    diff_days = np.where(diff_days >= 0, diff_days, 9999)
    return diff_days.min(axis=1).astype(float)


@dataclass
class FreightFeatureBuilder:
    """Fit-transform feature pipeline with zero target leakage and unseen-city generalization."""

    include_quote_signal: bool = False
    use_spatial_te: bool = True
    use_harmonics: bool = True
    use_k2_harmonic: bool = False
    use_within_mi: bool = True
    outlier_log_thresh: float = 0.35
    city_eb_prior_weight: float = 25.0
    lane_eb_prior_weight: float = 15.0

    weight_medians_: Dict[str, float] = field(default_factory=dict)
    global_weight_median_: float = 31_400.0
    pickup_coords_: Optional[pd.DataFrame] = None
    delivery_coords_: Optional[pd.DataFrame] = None
    pickup_sum_cnt_: Dict[str, Tuple[float, int]] = field(default_factory=dict)
    delivery_sum_cnt_: Dict[str, Tuple[float, int]] = field(default_factory=dict)
    lane_sum_cnt_: Dict[Tuple[str, str], Tuple[float, int]] = field(default_factory=dict)
    pickup_eff_vec_: Optional[np.ndarray] = None
    delivery_eff_vec_: Optional[np.ndarray] = None
    pickup_city_to_idx_: Dict[str, int] = field(default_factory=dict)
    delivery_city_to_idx_: Dict[str, int] = field(default_factory=dict)
    train_clean_mask_: Optional[np.ndarray] = None
    train_city_resids_: Optional[np.ndarray] = None
    feature_names_: List[str] = field(default_factory=list)

    def _base_design(self, df: pd.DataFrame, weight_fill: np.ndarray) -> np.ndarray:
        dist = df["distance"].to_numpy(dtype=float)
        log_d = np.log(dist)
        inv_d = 100.0 / dist
        is_reefer = (df["equipment"] == "Reefer").to_numpy(dtype=float)
        is_flatbed = (df["equipment"] == "Flatbed").to_numpy(dtype=float)
        t_year = (df["date_dt"] - pd.Timestamp("2025-01-01")).dt.days.to_numpy(dtype=float) / 365.25
        is_qem = df["date_dt"].dt.month.isin([3, 6, 9, 12]).to_numpy(dtype=float)
        qem_frac = is_qem * (
            df["date_dt"].dt.day.to_numpy(dtype=float) / df["date_dt"].dt.days_in_month.to_numpy(dtype=float)
        )
        return np.column_stack(
            [
                log_d,
                inv_d,
                weight_fill / 10_000.0,
                is_reefer,
                is_flatbed,
                is_reefer * log_d,
                is_flatbed * log_d,
                df["pickup_lat"].to_numpy(dtype=float),
                df["pickup_lon"].to_numpy(dtype=float),
                df["delivery_lat"].to_numpy(dtype=float),
                df["delivery_lon"].to_numpy(dtype=float),
                df["daily_mi"].to_numpy(dtype=float),
                t_year,
                is_qem,
                qem_frac,
                qem_frac * is_reefer,
                qem_frac * is_flatbed,
            ]
        )

    def _temporal_no_xy_design(self, df: pd.DataFrame, weight_fill: np.ndarray) -> np.ndarray:
        dist = df["distance"].to_numpy(dtype=float)
        log_d = np.log(dist)
        inv_d = 100.0 / dist
        is_reefer = (df["equipment"] == "Reefer").to_numpy(dtype=float)
        is_flatbed = (df["equipment"] == "Flatbed").to_numpy(dtype=float)
        t_year = (df["date_dt"] - pd.Timestamp("2025-01-01")).dt.days.to_numpy(dtype=float) / 365.25
        is_qem = df["date_dt"].dt.month.isin([3, 6, 9, 12]).to_numpy(dtype=float)
        qem_frac = is_qem * (
            df["date_dt"].dt.day.to_numpy(dtype=float) / df["date_dt"].dt.days_in_month.to_numpy(dtype=float)
        )
        return np.column_stack(
            [
                log_d,
                inv_d,
                weight_fill / 10_000.0,
                (weight_fill / 10_000.0) ** 2,
                is_reefer,
                is_flatbed,
                is_reefer * log_d,
                is_flatbed * log_d,
                df["daily_mi"].to_numpy(dtype=float),
                t_year,
                is_qem,
                qem_frac,
                qem_frac * is_reefer,
                qem_frac * is_flatbed,
            ]
        )

    def _fill_weight(self, df: pd.DataFrame) -> np.ndarray:
        w = df["weight_abs"].astype(float).copy()
        for eq, med in self.weight_medians_.items():
            mask = w.isna() & (df["equipment"] == eq)
            w.loc[mask] = med
        return w.fillna(self.global_weight_median_).to_numpy(dtype=float)

    def _rbf_prior(
        self,
        lats: np.ndarray,
        lons: np.ndarray,
        cities: np.ndarray,
        ref_coords: np.ndarray,
        ref_vals: np.ndarray,
        city_to_idx: Dict[str, int],
        sigma_deg: float,
    ) -> np.ndarray:
        # Pairwise squared distance in degrees: (N, M)
        d2 = (lats[:, None] - ref_coords[None, :, 0]) ** 2 + (lons[:, None] - ref_coords[None, :, 1]) ** 2
        w = np.exp(-0.5 * d2 / (sigma_deg ** 2))
        # Exclude exact city itself so seen and unseen cities share the exact same neighbor-prior distribution
        for i, c in enumerate(cities):
            idx = city_to_idx.get(c)
            if idx is not None:
                w[i, idx] = 0.0
        w_sum = np.maximum(w.sum(axis=1), 1e-12)
        return (w @ ref_vals) / w_sum

    def fit(self, train_df: pd.DataFrame, y_rate: np.ndarray) -> "FreightFeatureBuilder":
        """Fit imputers, outlier filter mask, and spatial/EB encoders on training data."""
        w_abs = train_df["weight_abs"]
        self.global_weight_median_ = float(w_abs.median())
        self.weight_medians_ = {
            eq: float(grp.median()) if grp.notna().any() else self.global_weight_median_
            for eq, grp in w_abs.groupby(train_df["equipment"])
        }
        w_fill = self._fill_weight(train_df)

        log_rpm = np.log(np.asarray(y_rate, dtype=float) / train_df["distance"].to_numpy(dtype=float))
        # Rough coarse screen before Huber fit so extreme outliers don't distort base weights
        coarse_mask = (np.asarray(y_rate) / train_df["distance"].to_numpy(dtype=float))
        coarse_ok = (coarse_mask >= 0.70) & (coarse_mask <= 5.0)

        X_base = self._base_design(train_df, w_fill)
        huber_base = make_pipeline(StandardScaler(), HuberRegressor(max_iter=1000, alpha=1e-2)).fit(
            X_base[coarse_ok], log_rpm[coarse_ok]
        )
        base_resid = log_rpm - huber_base.predict(X_base)
        clean_mask = np.abs(base_resid) < self.outlier_log_thresh
        self.train_clean_mask_ = clean_mask

        # Residualize without lat/lon so city/spatial signals sit cleanly in `city_resid`
        X_no_xy = self._temporal_no_xy_design(train_df, w_fill)
        huber_no_xy = make_pipeline(StandardScaler(), HuberRegressor(max_iter=1000, alpha=1e-2)).fit(
            X_no_xy[clean_mask], log_rpm[clean_mask]
        )
        city_resid = log_rpm - huber_no_xy.predict(X_no_xy)
        self.train_city_resids_ = city_resid

        clean_df = train_df.loc[clean_mask].copy()
        clean_df["_res"] = city_resid[clean_mask]

        p_grp = clean_df.groupby("pickup").agg(
            lat=("pickup_lat", "first"),
            lon=("pickup_lon", "first"),
            s=("_res", "sum"),
            n=("_res", "count"),
        )
        d_grp = clean_df.groupby("delivery").agg(
            lat=("delivery_lat", "first"),
            lon=("delivery_lon", "first"),
            s=("_res", "sum"),
            n=("_res", "count"),
        )
        self.pickup_coords_ = p_grp[["lat", "lon"]]
        self.delivery_coords_ = d_grp[["lat", "lon"]]
        self.pickup_sum_cnt_ = {c: (float(r["s"]), int(r["n"])) for c, r in p_grp.iterrows()}
        self.delivery_sum_cnt_ = {c: (float(r["s"]), int(r["n"])) for c, r in d_grp.iterrows()}
        self.pickup_eff_vec_ = (p_grp["s"] / p_grp["n"]).to_numpy(dtype=float)
        self.delivery_eff_vec_ = (d_grp["s"] / d_grp["n"]).to_numpy(dtype=float)
        self.pickup_city_to_idx_ = {c: i for i, c in enumerate(p_grp.index)}
        self.delivery_city_to_idx_ = {c: i for i, c in enumerate(d_grp.index)}

        lane_grp = clean_df.groupby(["pickup", "delivery"])["_res"].agg(["sum", "count"])
        self.lane_sum_cnt_ = {(p, d): (float(r["sum"]), int(r["count"])) for (p, d), r in lane_grp.iterrows()}
        return self

    def transform(self, df: pd.DataFrame, is_train: bool = False) -> pd.DataFrame:
        """Transform a dataframe into model features; uses closed-form LOO when `is_train=True`."""
        dist = df["distance"].to_numpy(dtype=float)
        p_lat = df["pickup_lat"].to_numpy(dtype=float)
        p_lon = df["pickup_lon"].to_numpy(dtype=float)
        d_lat = df["delivery_lat"].to_numpy(dtype=float)
        d_lon = df["delivery_lon"].to_numpy(dtype=float)

        hav = haversine_miles(p_lat, p_lon, d_lat, d_lon)
        circuity = np.clip(dist / np.maximum(hav, 10.0), 1.0, 3.0)
        b_sin, b_cos = bearing_sin_cos(p_lat, p_lon, d_lat, d_lon)

        w_fill = self._fill_weight(df)
        w_10k = w_fill / 10_000.0

        is_reefer = (df["equipment"] == "Reefer").to_numpy(dtype=float)
        is_flatbed = (df["equipment"] == "Flatbed").to_numpy(dtype=float)
        is_dry_van = (df["equipment"] == "Dry Van").to_numpy(dtype=float)

        log_dist = np.log(dist)
        inv_dist = 100.0 / dist

        daily_mi = df["daily_mi"].to_numpy(dtype=float)
        mi_clean = df["mi_clean"].to_numpy(dtype=float)
        mi_within = df["mi_within"].to_numpy(dtype=float)

        dt = df["date_dt"]
        dow = dt.dt.day_of_week.to_numpy(dtype=float)
        dom = dt.dt.day.to_numpy(dtype=float)
        doy = dt.dt.day_of_year.to_numpy(dtype=float)
        dim = dt.dt.days_in_month.to_numpy(dtype=float)
        dtq = days_to_quarter_end(dt)
        dtm = dim - dom
        t_year = (dt - pd.Timestamp("2025-01-01")).dt.days.to_numpy(dtype=float) / 365.25
        is_qem = dt.dt.month.isin([3, 6, 9, 12]).to_numpy(dtype=float)
        qem_frac = is_qem * (dom / dim)
        qem_frac_sq = qem_frac ** 2

        # Distance to nearest US holiday (signed or abs <= 2 days)
        dt_days = dt.to_numpy(dtype="datetime64[D]")
        hol_days = US_HOLIDAYS.to_numpy(dtype="datetime64[D]")
        min_hol_dist = np.abs((dt_days[:, None] - hol_days[None, :]).astype("timedelta64[D]").astype(int)).min(axis=1)

        feats: Dict[str, np.ndarray] = {
            "distance": dist,
            "log_distance": log_dist,
            "sqrt_distance": np.sqrt(dist),
            "inv_distance": inv_dist,
            "is_min_dist_floor": (dist <= 70.5).astype(float),
            "haversine_miles": hav,
            "log_haversine": np.log(np.maximum(hav, 5.0)),
            "circuity": circuity,
            "pickup_lat": p_lat,
            "pickup_lon": p_lon,
            "delivery_lat": d_lat,
            "delivery_lon": d_lon,
            "mid_lat": 0.5 * (p_lat + d_lat),
            "mid_lon": 0.5 * (p_lon + d_lon),
            "delta_lat": d_lat - p_lat,
            "delta_lon": d_lon - p_lon,
            "abs_delta_lat": np.abs(d_lat - p_lat),
            "abs_delta_lon": np.abs(d_lon - p_lon),
            "bearing_sin": b_sin,
            "bearing_cos": b_cos,
            "weight_10k": w_10k,
            "weight_10k_sq": w_10k ** 2,
            "weight_is_missing": df["weight_is_missing"].to_numpy(dtype=float),
            "weight_was_negative": df["weight_was_negative"].to_numpy(dtype=float),
            "weight_per_mile": w_fill / dist,
            "is_heavy_40k": (w_fill >= 40_000.0).astype(float),
            "is_dry_van": is_dry_van,
            "is_reefer": is_reefer,
            "is_flatbed": is_flatbed,
            "reefer_x_logdist": is_reefer * log_dist,
            "flatbed_x_logdist": is_flatbed * log_dist,
            "reefer_x_invdist": is_reefer * inv_dist,
            "flatbed_x_invdist": is_flatbed * inv_dist,
            "reefer_x_weight": is_reefer * w_10k,
            "flatbed_x_weight": is_flatbed * w_10k,
            "daily_mi": daily_mi,
            "daily_mi_sq": (daily_mi - 1.0) ** 2,
            "daily_mi_x_reefer": daily_mi * is_reefer,
            "daily_mi_x_flatbed": daily_mi * is_flatbed,
            "dow": dow,
            "dow_sin": np.sin(2.0 * np.pi * dow / 7.0),
            "dow_cos": np.cos(2.0 * np.pi * dow / 7.0),
            "is_weekend": (dow >= 5).astype(float),
            "t_year": t_year,
            "is_qem": is_qem,
            "qem_frac": qem_frac,
            "qem_frac_sq": qem_frac_sq,
            "qem_x_reefer": qem_frac * is_reefer,
            "qem_x_flatbed": qem_frac * is_flatbed,
            "qem_sq_x_reefer": qem_frac_sq * is_reefer,
            "qem_sq_x_flatbed": qem_frac_sq * is_flatbed,
            "days_to_qend": np.minimum(dtq, 35.0),
            "qend_ramp_22": np.maximum(0.0, 1.0 - dtq / 22.0),
            "qend_ramp_12": np.maximum(0.0, 1.0 - dtq / 12.0),
            "qend_exp_8": np.exp(-dtq / 8.0),
            "qend_x_flatbed": np.maximum(0.0, 1.0 - dtq / 22.0) * is_flatbed,
            "qend_x_reefer": np.maximum(0.0, 1.0 - dtq / 22.0) * is_reefer,
            "days_to_mend": np.minimum(dtm, 15.0),
            "is_holiday": (min_hol_dist == 0).astype(float),
        }

        if self.use_within_mi:
            feats["mi_clean"] = mi_clean
            feats["mi_within"] = mi_within
            feats["mi_is_missing"] = df["mi_is_missing"].to_numpy(dtype=float)

        if self.use_harmonics:
            feats["doy_sin1"] = np.sin(2.0 * np.pi * doy / 365.25)
            feats["doy_cos1"] = np.cos(2.0 * np.pi * doy / 365.25)
            if self.use_k2_harmonic:
                feats["doy_sin2"] = np.sin(4.0 * np.pi * doy / 365.25)
                feats["doy_cos2"] = np.cos(4.0 * np.pi * doy / 365.25)

        if self.use_spatial_te and self.pickup_coords_ is not None and self.delivery_coords_ is not None:
            p_cities = df["pickup"].to_numpy()
            d_cities = df["delivery"].to_numpy()
            p_ref = self.pickup_coords_.to_numpy(dtype=float)
            d_ref = self.delivery_coords_.to_numpy(dtype=float)

            p_rbf3 = self._rbf_prior(p_lat, p_lon, p_cities, p_ref, self.pickup_eff_vec_, self.pickup_city_to_idx_, 3.0)
            d_rbf3 = self._rbf_prior(d_lat, d_lon, d_cities, d_ref, self.delivery_eff_vec_, self.delivery_city_to_idx_, 3.0)
            p_rbf6 = self._rbf_prior(p_lat, p_lon, p_cities, p_ref, self.pickup_eff_vec_, self.pickup_city_to_idx_, 6.0)
            d_rbf6 = self._rbf_prior(d_lat, d_lon, d_cities, d_ref, self.delivery_eff_vec_, self.delivery_city_to_idx_, 6.0)

            p_eb = np.empty(len(df), dtype=float)
            d_eb = np.empty(len(df), dtype=float)
            lane_eb = np.empty(len(df), dtype=float)

            clean_flags = self.train_clean_mask_ if is_train else None
            resids = self.train_city_resids_ if is_train else None

            for i in range(len(df)):
                pc = p_cities[i]
                dc = d_cities[i]
                ps, pn = self.pickup_sum_cnt_.get(pc, (0.0, 0))
                ds, dn = self.delivery_sum_cnt_.get(dc, (0.0, 0))
                ls, ln = self.lane_sum_cnt_.get((pc, dc), (0.0, 0))

                if is_train and clean_flags is not None and resids is not None and clean_flags[i]:
                    r_i = resids[i]
                    ps -= r_i
                    pn -= 1
                    ds -= r_i
                    dn -= 1
                    ls -= r_i
                    ln -= 1

                p_val = (ps + self.city_eb_prior_weight * p_rbf3[i]) / (pn + self.city_eb_prior_weight)
                d_val = (ds + self.city_eb_prior_weight * d_rbf3[i]) / (dn + self.city_eb_prior_weight)
                lane_prior = p_val + d_val
                l_val = (ls + self.lane_eb_prior_weight * lane_prior) / (ln + self.lane_eb_prior_weight)
                p_eb[i] = p_val
                d_eb[i] = d_val
                lane_eb[i] = l_val

            feats["pickup_rbf3"] = p_rbf3
            feats["delivery_rbf3"] = d_rbf3
            feats["pickup_rbf6"] = p_rbf6
            feats["delivery_rbf6"] = d_rbf6
            feats["pickup_eb_eff"] = p_eb
            feats["delivery_eb_eff"] = d_eb
            feats["city_sum_eb_eff"] = p_eb + d_eb
            feats["city_diff_eb_eff"] = p_eb - d_eb
            feats["lane_eb_eff"] = lane_eb

        if self.include_quote_signal and "quote_signal" in df.columns:
            feats["quote_signal"] = pd.to_numeric(df["quote_signal"], errors="coerce").fillna(2.05).to_numpy(dtype=float)

        out = pd.DataFrame(feats, index=df.index)
        self.feature_names_ = list(out.columns)
        return out
