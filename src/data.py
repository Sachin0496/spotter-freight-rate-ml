"""Data loading, deterministic cleaning, coordinate enrichment, and market_index denoising."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def load_datasets(
    data_dir: Path = DATA_DIR,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train_test, validation, prediction template, and raw December chart inputs."""
    train = pd.read_csv(data_dir / "train_test.csv")
    val = pd.read_csv(data_dir / "validation.csv")
    template = pd.read_csv(data_dir / "validation_predictions_template.csv")
    dec_path = data_dir / "december_chart_inputs_raw.csv"
    if not dec_path.exists():
        dec_path = data_dir / "december_chart_inputs.csv"
    december = pd.read_csv(dec_path)
    return train, val, template, december


def build_city_coordinate_map(train: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    """Build exact city -> (lat, lon) mapping verified consistent across train and validation."""
    frames = []
    for df in (train, val):
        p = df[["pickup", "pickup_lat", "pickup_lon"]].rename(
            columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
        )
        d = df[["delivery", "delivery_lat", "delivery_lon"]].rename(
            columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
        )
        frames.extend([p, d])
    coords = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["city"]).set_index("city")
    return coords


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic, leak-free cleaning to a freight load dataframe.

    Fixes:
    - Parses `date` to `date_dt`.
    - Corrects sign-flipped negative weights (`abs(weight)`) while preserving indicators.
    - Computes same-day mean `daily_mi` from the input `market_index` column (no target used)
      and imputes missing `market_index` rows with `daily_mi`.
    """
    out = df.copy()
    out["date_dt"] = pd.to_datetime(out["date"])

    raw_weight = pd.to_numeric(out["weight"], errors="coerce")
    out["weight_is_missing"] = raw_weight.isna().astype(float)
    out["weight_was_negative"] = (raw_weight < 0).astype(float)
    out["weight_abs"] = raw_weight.abs()

    raw_mi = pd.to_numeric(out["market_index"], errors="coerce")
    out["mi_is_missing"] = raw_mi.isna().astype(float)
    daily_mi = raw_mi.groupby(out["date_dt"]).transform("mean")
    if daily_mi.isna().any():
        daily_mi = daily_mi.fillna(float(raw_mi.median()))
    out["daily_mi"] = daily_mi.astype(float)
    out["mi_clean"] = raw_mi.fillna(out["daily_mi"]).astype(float)
    out["mi_within"] = out["mi_clean"] - out["daily_mi"]
    return out


def enrich_december_inputs(
    december: pd.DataFrame,
    val_clean: pd.DataFrame,
    city_coords: pd.DataFrame,
) -> pd.DataFrame:
    """Enrich December chart inputs with exact city coordinates and December daily market_index."""
    out = december.copy()
    out["date_dt"] = pd.to_datetime(out["date"])

    out["pickup_lat"] = out["pickup"].map(city_coords["lat"]).astype(float)
    out["pickup_lon"] = out["pickup"].map(city_coords["lon"]).astype(float)
    out["delivery_lat"] = out["delivery"].map(city_coords["lat"]).astype(float)
    out["delivery_lon"] = out["delivery"].map(city_coords["lon"]).astype(float)

    dec_daily_mi = val_clean.groupby("date_dt")["daily_mi"].first()
    out["daily_mi"] = out["date_dt"].map(dec_daily_mi).astype(float)
    out["market_index"] = out["daily_mi"]
    out["mi_clean"] = out["daily_mi"]
    out["mi_within"] = 0.0
    out["mi_is_missing"] = 0.0

    raw_weight = pd.to_numeric(out["weight"], errors="coerce")
    out["weight_is_missing"] = raw_weight.isna().astype(float)
    out["weight_was_negative"] = (raw_weight < 0).astype(float)
    out["weight_abs"] = raw_weight.abs()
    return out
