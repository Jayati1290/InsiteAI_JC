"""
Feature engineering utilities shared across elasticity, promo lift, and optimization notebooks.
"""

import pandas as pd
import numpy as np


def add_log_transforms(df: pd.DataFrame) -> pd.DataFrame:
    """Add log_price and log_units columns (required for log-log demand model)."""
    df = df.copy()
    df["log_price"] = np.log(df["actual_price"])
    df["log_units"] = np.log(df["units_sold"])
    return df


def add_seasonality(df: pd.DataFrame) -> pd.DataFrame:
    """Encode week-of-year as sin/cos harmonics to capture seasonality smoothly."""
    df = df.copy()
    df["week_of_year"] = df["week_start"].dt.isocalendar().week.astype(int)
    df["sin_week"]     = np.sin(2 * np.pi * df["week_of_year"] / 52)
    df["cos_week"]     = np.cos(2 * np.pi * df["week_of_year"] / 52)
    return df


def add_time_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Add a linear week index from the earliest date to capture secular demand drift."""
    df = df.copy()
    min_week        = df["week_start"].min()
    df["week_trend"] = (df["week_start"] - min_week).dt.days / 7
    return df


def add_relative_price(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add rel_price = actual_price / regular_price.
    Captures % discount independently of absolute price level.
    Defaults to 1.0 when regular_price is missing or zero.
    """
    df = df.copy()
    df["rel_price"] = np.where(
        df["regular_price"] > 0,
        df["actual_price"] / df["regular_price"],
        1.0,
    )
    return df


def build_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all feature engineering steps in sequence.
    Call once after building the core dataset and attaching promo features.
    """
    df = add_log_transforms(df)
    df = add_seasonality(df)
    df = add_time_trend(df)
    df = add_relative_price(df)
    return df


def assign_data_tier(sku_stats: pd.DataFrame,
                     threshold_high: int = 104,
                     threshold_medium: int = 52,
                     threshold_low: int = 26) -> pd.DataFrame:
    """
    Assign each SKU to a data tier based on observation count and price variation.

    Tiers
    -----
    HIGH     : n_obs >= threshold_high   AND price_cv >= 0.03  → full OLS
    MEDIUM   : n_obs >= threshold_medium AND price_cv >= 0.02  → full OLS
    LOW      : n_obs >= threshold_low                          → OLS + shrinkage
    EXCLUDED : n_obs <  threshold_low                          → no estimate
    """
    sku_stats = sku_stats.copy()

    def _tier(row):
        if row["n_obs"] < threshold_low:
            return "EXCLUDED"
        if row["n_obs"] >= threshold_high and row["price_cv"] >= 0.03:
            return "HIGH"
        if row["n_obs"] >= threshold_medium and row["price_cv"] >= 0.02:
            return "MEDIUM"
        return "LOW"

    sku_stats["data_tier"] = sku_stats.apply(_tier, axis=1)
    return sku_stats


def compute_sku_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-SKU statistics needed for tier assignment and downstream use.
    Expects df to already have log_price and is_promoted columns.
    """
    stats = (
        df.groupby("sku_id")
        .agg(
            n_obs      = ("log_price", "count"),
            price_cv   = ("log_price", lambda x: x.std() / abs(x.mean()) if abs(x.mean()) > 0 else 0),
            promo_rate = ("is_promoted", "mean"),
            n_stores   = ("store_id", "nunique"),
            n_weeks    = ("week_start", "nunique"),
        )
        .reset_index()
    )
    return assign_data_tier(stats)
