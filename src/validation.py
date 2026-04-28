"""
Validation and business-logic checks for model outputs.
Used across elasticity, promo lift, and optimization notebooks.
"""

import pandas as pd
import numpy as np


# ── Elasticity validation ────────────────────────────────────────────────────

ELASTICITY_UPPER = 0.0    # positive elasticity is economically implausible
ELASTICITY_LOWER = -6.0   # beyond -6 is extreme and warrants review
NEAR_ZERO_ABS    = 0.05   # near-zero likely reflects insufficient price variation


def flag_elasticity_plausibility(elasticity: float) -> str:
    """Return a plausibility flag string for a single elasticity value."""
    if elasticity > ELASTICITY_UPPER:
        return "FLAG: positive elasticity"
    if elasticity < ELASTICITY_LOWER:
        return "FLAG: extreme < -6"
    if abs(elasticity) < NEAR_ZERO_ABS:
        return "FLAG: near-zero"
    return "OK"


def validate_elasticity_df(elas: pd.DataFrame, max_positive_pct: float = 0.30) -> pd.DataFrame:
    """
    Apply plausibility flags to an elasticity DataFrame and run a hard assertion.

    Parameters
    ----------
    elas              : DataFrame with an 'elasticity' column
    max_positive_pct  : Execution stops if more than this fraction of SKUs have
                        positive elasticity — a sign of model mis-specification.

    Returns
    -------
    elas with a 'plausibility' column added.
    """
    elas = elas.copy()
    elas["plausibility"] = elas["elasticity"].apply(flag_elasticity_plausibility)

    positive_pct = (elas["elasticity"] > 0).mean()
    assert positive_pct < max_positive_pct, (
        f"VALIDATION FAILED: {positive_pct:.1%} of SKUs have positive elasticity "
        f"(threshold = {max_positive_pct:.0%}). "
        "Check model specification, data cleaning, or price/promo confounding."
    )
    return elas


def assign_confidence(row: pd.Series) -> str:
    """
    Assign a confidence tier to a single elasticity row.
    Expects 'data_tier', 'elasticity_pvalue', and 'is_shrunk' columns.
    """
    if row["data_tier"] == "HIGH" and row["elasticity_pvalue"] < 0.05:
        return "HIGH"
    if row["data_tier"] in ["HIGH", "MEDIUM"] and row["elasticity_pvalue"] < 0.10:
        return "MEDIUM"
    if row.get("is_shrunk", False):
        return "LOW (pooled)"
    return "LOW"


def pricing_action(row: pd.Series) -> str:
    """
    Translate an elasticity estimate into a brand-manager-readable pricing action.
    Expects 'plausibility', 'confidence', and 'elasticity' columns.
    """
    if row["plausibility"] != "OK":
        return "REVIEW — implausible estimate"
    if row["confidence"] in ["LOW", "LOW (pooled)"]:
        return "LOW CONFIDENCE — directional only"
    e = row["elasticity"]
    if e > -0.5:
        return "HOLD/RAISE — inelastic; margin headroom"
    if e > -1.0:
        return "MONITOR — moderate sensitivity"
    if e > -1.5:
        return "PROMOTE SELECTIVELY — elastic"
    return "AVOID PRICE INCREASE — highly elastic"


# ── Shared rollup utility ─────────────────────────────────────────────────────

def volume_weighted_rollup(df: pd.DataFrame, group_col: str,
                            value_col: str = "elasticity",
                            weight_col: str = "total_units") -> pd.DataFrame:
    """
    Compute volume-weighted average of value_col at the level of group_col.
    Also returns median, SKU count, and total units.
    """
    out = []
    for grp_val, g in df.groupby(group_col):
        out.append({
            group_col           : grp_val,
            f"weighted_avg_{value_col}": np.average(g[value_col], weights=g[weight_col]),
            f"median_{value_col}"      : g[value_col].median(),
            "n_skus"                   : len(g),
            weight_col                 : g[weight_col].sum(),
        })
    return pd.DataFrame(out).sort_values(f"weighted_avg_{value_col}")
