"""
Data loading and merging utilities shared across all notebooks.
"""

import pandas as pd
import numpy as np
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def audit_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-column null counts and percentages for columns that have any missing values."""
    n = len(df)
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    return pd.DataFrame({
        "missing_count": missing,
        "missing_pct":   (missing / n * 100).round(2),
    }).sort_values("missing_pct", ascending=False)


def load_all(data_dir: Path = DATA_DIR) -> dict[str, pd.DataFrame]:
    """Load all six raw CSV files. Returns a dict keyed by dataset name."""
    return {
        "pos":      pd.read_csv(data_dir / "pos_sales.csv",            parse_dates=["week_start"]),
        "pricing":  pd.read_csv(data_dir / "pricing_feed.csv",         parse_dates=["week_start"]),
        "products": pd.read_csv(data_dir / "product_master.csv"),
        "stores":   pd.read_csv(data_dir / "store_master.csv"),
        "promo":    pd.read_csv(data_dir / "promotional_calendar.csv", parse_dates=["start_week", "end_week"]),
        "panel":    pd.read_csv(data_dir / "panel_data.csv"),
    }


def impute_cogs(products: pd.DataFrame) -> pd.DataFrame:
    """Fill missing COGS with category-level median. Adds cogs_imputed and cogs_was_missing columns."""
    products = products.copy()
    cat_median = products.groupby("category")["cogs"].transform("median")
    products["cogs_imputed"]     = products["cogs"].fillna(cat_median)
    products["cogs_was_missing"] = products["cogs"].isnull()
    return products


def flag_list_price_stores(pricing: pd.DataFrame, threshold: float = 0.5) -> set:
    """Return store_ids where more than `threshold` fraction of price rows are list-price only."""
    pct = (
        pricing.groupby("store_id")["price_source"]
        .apply(lambda x: (x == "list").mean())
    )
    return set(pct[pct > threshold].index)


def build_core_dataset(
    pos: pd.DataFrame,
    pricing: pd.DataFrame,
    products: pd.DataFrame,
    stores: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge POS sales with pricing, product, and store attributes.
    Removes rows with non-positive price or units.
    Adds is_list_price flag and imputed COGS.
    """
    products = impute_cogs(products)
    list_price_stores = flag_list_price_stores(pricing)

    df = pos[(pos["actual_price"] > 0) & (pos["units_sold"] > 0)].copy()

    df = df.merge(
        pricing[["week_start", "sku_id", "store_id", "regular_price", "price_source"]],
        on=["week_start", "sku_id", "store_id"], how="left",
    )
    df = df.merge(
        products[["sku_id", "brand", "category", "cogs_imputed", "cogs_was_missing", "is_strategic"]],
        on="sku_id", how="left",
    )
    df = df.merge(
        stores[["store_id", "chain", "state", "dma", "urban_rural"]],
        on="store_id", how="left",
    )
    df["is_list_price"] = df["store_id"].isin(list_price_stores)
    return df


def expand_promo_calendar(promo: pd.DataFrame) -> pd.DataFrame:
    """
    Expand multi-week promo events into one row per week.
    Returns a DataFrame suitable for merging on (week_start, sku_id, chain).
    """
    rows = []
    for _, row in promo.iterrows():
        weeks = pd.date_range(start=row["start_week"], end=row["end_week"], freq="W-MON")
        for w in weeks:
            rows.append({
                "week_start":     w,
                "sku_id":         row["sku_id"],
                "chain":          row["chain"],
                "discount_depth": row["discount_depth"],
                "has_feature_ad": row["has_feature_ad"],
                "has_display":    row["has_display"],
                "is_tpr":         row["is_tpr"],
                "trade_spend_est": row.get("trade_spend_est", np.nan),
            })
    return pd.DataFrame(rows)


def attach_promo_features(df: pd.DataFrame, promo_weekly: pd.DataFrame) -> pd.DataFrame:
    """
    Left-join expanded promo calendar onto the core dataset.
    Fills non-promoted weeks with 0.
    """
    df = df.merge(
        promo_weekly[["week_start", "sku_id", "chain", "discount_depth",
                      "has_feature_ad", "has_display", "is_tpr"]],
        on=["week_start", "sku_id", "chain"], how="left",
    )
    for col in ["discount_depth", "has_feature_ad", "has_display", "is_tpr"]:
        df[col] = df[col].fillna(0)
    return df
