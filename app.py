"""
InsiteAI — CPG Price Elasticity Dashboard
Run with:  streamlit run app.py   (from project root, insiteai conda env)
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from matplotlib.lines import Line2D

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="InsiteAI — Price Elasticity",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for cleaner look
st.markdown("""
<style>
    .metric-card {
        background: #f8f9fa;
        border-radius: 8px;
        padding: 16px;
        border-left: 4px solid #1a5376;
    }
    .stMetric label { font-size: 13px !important; color: #555 !important; }
    div[data-testid="stSidebarNav"] { display: none; }
</style>
""", unsafe_allow_html=True)

OUTPUT_DIR = Path("outputs")
DATA_DIR   = Path("data")


# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data
def load_sku_elasticity():
    return pd.read_csv(OUTPUT_DIR / "sku_elasticity.csv")

@st.cache_data
def load_guidance():
    return pd.read_csv(OUTPUT_DIR / "pricing_guidance.csv")

@st.cache_data
def load_rollups():
    return {
        "category": pd.read_csv(OUTPUT_DIR / "elasticity_by_category.csv"),
        "chain":    pd.read_csv(OUTPUT_DIR / "elasticity_by_chain.csv"),
        "state":    pd.read_csv(OUTPUT_DIR / "elasticity_by_state.csv"),
        "dma":      pd.read_csv(OUTPUT_DIR / "elasticity_by_dma.csv"),
    }

@st.cache_data
def load_pos():
    return pd.read_csv(DATA_DIR / "pos_sales.csv", parse_dates=["week_start"])

@st.cache_data
def load_products():
    return pd.read_csv(DATA_DIR / "product_master.csv")


# ── Load ──────────────────────────────────────────────────────────────────────
try:
    elas     = load_sku_elasticity()
    guidance = load_guidance()
    rollups  = load_rollups()
    pos      = load_pos()
    products = load_products()
    data_ok  = True
except Exception as e:
    st.error(f"Could not load outputs. Run 02_elasticity.ipynb first.\n\n{e}")
    st.stop()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## InsiteAI")
    st.markdown("**CPG Price Elasticity**")
    st.markdown("---")
    view = st.radio(
        "Navigate",
        [
            "Executive Overview",
            "Pricing Guidance",
            "SKU Explorer",
            "Plausibility Monitor",
            "Rollup Heatmap",
            "Promotion Lift",
        ],
        label_visibility="collapsed",
    )
    st.markdown("---")
    n_skus   = elas["sku_id"].nunique()
    n_ok     = (elas["plausibility"] == "OK").sum()
    n_high   = (elas.get("confidence", pd.Series()) == "HIGH").sum()
    st.caption(f"**{n_skus}** SKUs  |  **{n_ok}** plausible  |  **{n_high}** HIGH confidence")
    st.caption("Source: `outputs/sku_elasticity.csv`")


# ══════════════════════════════════════════════════════════════════════════════
# HELPER: colour for elasticity value
# ══════════════════════════════════════════════════════════════════════════════
def elas_color(e):
    if e > -0.5:   return "steelblue"
    if e > -1.0:   return "cornflowerblue"
    if e > -1.5:   return "darkorange"
    return "tomato"

def action_badge(action):
    colors = {
        "HOLD/RAISE":       "#1e8449",
        "MONITOR":          "#1a5276",
        "PROMOTE":          "#d35400",
        "AVOID":            "#922b21",
        "LOW CONFIDENCE":   "#7d6608",
        "REVIEW":           "#6c3483",
    }
    for key, color in colors.items():
        if key in action:
            return f'<span style="background:{color};color:white;padding:3px 8px;border-radius:4px;font-size:12px">{action}</span>'
    return action


# ══════════════════════════════════════════════════════════════════════════════
# VIEW 1 — EXECUTIVE OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if view == "Executive Overview":
    st.title("Price Elasticity — Executive Overview")
    st.markdown("Key findings across the full SKU portfolio. All estimates come from `02_elasticity.ipynb`.")

    ok_elas = elas[elas["plausibility"] == "OK"]

    # ── KPI cards ─────────────────────────────────────────────────────────────
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total SKUs",         f"{elas['sku_id'].nunique():,}")
    k2.metric("Plausible estimates",f"{len(ok_elas):,}",
              delta=f"{len(ok_elas)/len(elas)*100:.0f}% of portfolio")
    k3.metric("HIGH confidence",    f"{(elas['confidence']=='HIGH').sum():,}")
    k4.metric("Median elasticity",  f"{ok_elas['elasticity'].median():.2f}")
    k5.metric("Positive (flagged)", f"{(elas['elasticity']>0).sum():,}",
              delta_color="inverse")

    st.markdown("---")

    col_a, col_b = st.columns(2)

    # Elasticity distribution
    with col_a:
        st.subheader("Distribution of Price Elasticities")
        fig, ax = plt.subplots(figsize=(7, 4))
        vals = ok_elas["elasticity"]
        ax.hist(vals, bins=40, color="steelblue", alpha=0.85, edgecolor="white")
        ax.axvline(vals.median(), color="black",    linestyle="--", lw=1.5, label=f"Median = {vals.median():.2f}")
        ax.axvline(-1.0,          color="tomato",   linestyle=":",  lw=1.2, label="Unit elastic (−1)")
        ax.axvline(-1.5,          color="darkorange",linestyle=":", lw=1.0, label="Highly elastic (−1.5)")
        ax.set_xlabel("Price Elasticity of Demand")
        ax.set_ylabel("SKU count")
        ax.legend(fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Pricing action breakdown
    with col_b:
        st.subheader("Pricing Action Breakdown")
        if "pricing_action" in elas.columns:
            action_counts = elas["pricing_action"].value_counts()
            short_labels = {
                "HOLD/RAISE — inelastic; margin headroom": "Hold / Raise",
                "MONITOR — moderate sensitivity":           "Monitor",
                "PROMOTE SELECTIVELY — elastic":            "Promote Selectively",
                "AVOID PRICE INCREASE — highly elastic":    "Avoid Price Increase",
                "LOW CONFIDENCE — directional only":        "Low Confidence",
                "REVIEW — implausible estimate":            "Review",
            }
            action_counts.index = [short_labels.get(i, i) for i in action_counts.index]
            palette = ["#1e8449","#1a5276","#d35400","#922b21","#7d6608","#6c3483"]
            fig, ax = plt.subplots(figsize=(7, 4))
            bars = ax.barh(action_counts.index[::-1], action_counts.values[::-1],
                           color=palette[:len(action_counts)], edgecolor="white", alpha=0.9)
            for bar, val in zip(bars, action_counts.values[::-1]):
                ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                        str(val), va="center", fontsize=10)
            ax.set_xlabel("Number of SKUs")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

    st.markdown("---")

    # Category rollup bar
    st.subheader("Elasticity by Category (Volume-Weighted)")
    cat_df = rollups["category"].sort_values("weighted_avg_elasticity")
    fig, ax = plt.subplots(figsize=(10, 3.5))
    colors  = [elas_color(e) for e in cat_df["weighted_avg_elasticity"]]
    bars    = ax.bar(cat_df["category"], cat_df["weighted_avg_elasticity"],
                     color=colors, edgecolor="white", alpha=0.9)
    ax.axhline(-1.0, color="black", linestyle="--", lw=1, label="Unit elastic (−1)")
    for bar, val in zip(bars, cat_df["weighted_avg_elasticity"]):
        ax.text(bar.get_x() + bar.get_width()/2, val - 0.05, f"{val:.2f}",
                ha="center", va="top", fontsize=10, color="white", fontweight="bold")
    ax.set_ylabel("Weighted Avg Elasticity")
    ax.set_ylim(min(cat_df["weighted_avg_elasticity"]) - 0.3, 0.2)
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Data tier summary
    st.markdown("---")
    st.subheader("Data Tier Summary")
    if "data_tier" in elas.columns:
        tier_order  = ["HIGH", "MEDIUM", "LOW", "EXCLUDED"]
        tier_counts = elas["data_tier"].value_counts().reindex(tier_order, fill_value=0)
        tier_colors = {"HIGH": "#1e8449", "MEDIUM": "#1a5276", "LOW": "#d35400", "EXCLUDED": "#922b21"}
        t1, t2, t3, t4 = st.columns(4)
        for col, tier in zip([t1, t2, t3, t4], tier_order):
            col.metric(f"{tier} tier", tier_counts.get(tier, 0))


# ══════════════════════════════════════════════════════════════════════════════
# VIEW 2 — PRICING GUIDANCE
# ══════════════════════════════════════════════════════════════════════════════
elif view == "Pricing Guidance":
    st.title("Pricing Guidance")
    st.markdown(
        "The main deliverable. Filter, sort, and download the per-SKU pricing recommendation. "
        "Only act on HIGH or MEDIUM confidence rows with plausibility = OK."
    )

    gdf = elas.copy()

    # Filters
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        cats = ["All"] + sorted(gdf["category"].dropna().unique().tolist())
        sel_cat = st.selectbox("Category", cats)
    with f2:
        confs = ["All", "HIGH", "MEDIUM", "LOW", "LOW (pooled)"]
        sel_conf = st.selectbox("Confidence", confs)
    with f3:
        actions = ["All"] + sorted(gdf["pricing_action"].dropna().unique().tolist())
        sel_act = st.selectbox("Pricing Action", actions)
    with f4:
        plaus_opts = ["OK only", "All (including flagged)"]
        sel_plaus = st.radio("Plausibility", plaus_opts, horizontal=True)

    if sel_cat  != "All":         gdf = gdf[gdf["category"]      == sel_cat]
    if sel_conf != "All":         gdf = gdf[gdf["confidence"]     == sel_conf]
    if sel_act  != "All":         gdf = gdf[gdf["pricing_action"] == sel_act]
    if sel_plaus == "OK only":    gdf = gdf[gdf["plausibility"]   == "OK"]

    st.markdown(f"**{len(gdf)} SKUs** match the filters.")

    # Display columns
    display_cols = [c for c in [
        "sku_id", "brand", "category", "elasticity", "elasticity_ci_lo", "elasticity_ci_hi",
        "confidence", "data_tier", "pricing_action", "plausibility",
        "n_obs", "price_cv", "r_squared", "total_units", "is_strategic",
    ] if c in gdf.columns]

    show_df = gdf[display_cols].sort_values("elasticity").reset_index(drop=True)

    # Colour-code elasticity column
    def highlight_elas(val):
        if not isinstance(val, float): return ""
        if val > 0:     return "background-color: #fce4e4"
        if val > -0.5:  return "background-color: #e8f4fd"
        if val > -1.0:  return "background-color: #d6eaf8"
        if val > -1.5:  return "background-color: #fdebd0"
        return "background-color: #fadbd8"

    styled = show_df.style.map(highlight_elas, subset=["elasticity"])
    st.dataframe(styled, use_container_width=True, height=420)

    dl1, dl2, _ = st.columns([1, 1, 4])
    with dl1:
        st.download_button(
            "Download (CSV)",
            show_df.to_csv(index=False).encode(),
            file_name="pricing_guidance_filtered.csv",
            mime="text/csv",
        )

    # Elasticity scatter for filtered set
    if len(gdf) > 0:
        st.markdown("---")
        st.subheader("Elasticity by SKU (filtered)")
        plot_df = gdf.sort_values("elasticity").head(60)
        fig, ax = plt.subplots(figsize=(13, max(4, len(plot_df) * 0.18)))
        colors  = [elas_color(e) for e in plot_df["elasticity"]]
        ax.barh(plot_df["sku_id"], plot_df["elasticity"], color=colors, alpha=0.85, edgecolor="white")
        if "elasticity_ci_lo" in plot_df.columns and "elasticity_ci_hi" in plot_df.columns:
            ax.errorbar(
                plot_df["elasticity"], plot_df["sku_id"],
                xerr=[
                    (plot_df["elasticity"] - plot_df["elasticity_ci_lo"]).clip(0),
                    (plot_df["elasticity_ci_hi"] - plot_df["elasticity"]).clip(0),
                ],
                fmt="none", color="gray", lw=0.8, alpha=0.6,
            )
        ax.axvline(-1, color="black", linestyle="--", lw=1, label="Unit elastic (−1)")
        ax.set_xlabel("Price Elasticity of Demand")
        ax.legend(fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# VIEW 3 — SKU EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
elif view == "SKU Explorer":
    st.title("SKU Explorer")
    st.markdown("Deep-dive into a single SKU — estimate, confidence interval, price–volume chart.")

    f1, f2, f3 = st.columns(3)
    with f1:
        cats = ["All"] + sorted(elas["category"].dropna().unique().tolist())
        sel_cat = st.selectbox("Filter by Category", cats)
    with f2:
        confs = ["All", "HIGH", "MEDIUM", "LOW", "LOW (pooled)"]
        sel_conf = st.selectbox("Filter by Confidence", confs)
    with f3:
        sel_ok = st.checkbox("Plausible only (OK)", value=True)

    filtered = elas.copy()
    if sel_cat  != "All":  filtered = filtered[filtered["category"]  == sel_cat]
    if sel_conf != "All":  filtered = filtered[filtered["confidence"]== sel_conf]
    if sel_ok:             filtered = filtered[filtered["plausibility"] == "OK"]

    sku_list = sorted(filtered["sku_id"].tolist())
    if not sku_list:
        st.warning("No SKUs match selected filters.")
        st.stop()

    selected_sku = st.selectbox("Select SKU", sku_list)
    row = elas[elas["sku_id"] == selected_sku].iloc[0]

    st.markdown("---")

    # Metric cards
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Elasticity",        f"{row['elasticity']:.3f}")
    m2.metric("Hier Elasticity",   f"{row['elasticity_hier']:.3f}" if "elasticity_hier" in row and pd.notna(row.get("elasticity_hier")) else "N/A")
    m3.metric("Confidence",        row["confidence"])
    m4.metric("Data Tier",         row["data_tier"])
    m5.metric("R²",                f"{row['r_squared']:.3f}" if "r_squared" in row else "N/A")
    m6.metric("Observations",      f"{int(row['n_obs']):,}" if "n_obs" in row else "N/A")

    plaus = row["plausibility"]
    if plaus == "OK":
        st.success(f"Plausibility: {plaus}")
    else:
        st.error(f"Plausibility: {plaus}")

    st.markdown(f"**Pricing action:** {row['pricing_action']}")
    if "elasticity_ci_lo" in row and "elasticity_ci_hi" in row:
        st.markdown(
            f"**95% CI:** [{row['elasticity_ci_lo']:.3f}, {row['elasticity_ci_hi']:.3f}]"
            f"  |  **Price CV:** {row['price_cv']:.4f}"
            f"  |  **Category:** {row.get('category','—')}"
            f"  |  **Brand:** {row.get('brand','—')}"
        )
    if "is_shrunk" in row and row["is_shrunk"]:
        st.info("This estimate was regularized using the Bayesian hierarchical model (DerSimonian-Laird). "
                "The hierarchical estimate is pulled toward the category mean.")

    # Price–volume scatter
    st.markdown("---")
    st.subheader("Price vs. Units Sold")

    sku_pos = pos[pos["sku_id"] == selected_sku].copy()
    sku_pos = sku_pos[(sku_pos["actual_price"] > 0) & (sku_pos["units_sold"] > 0)]

    if len(sku_pos) == 0:
        st.info("No POS data found for this SKU.")
    else:
        fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

        # Log-log scatter
        lp = np.log(sku_pos["actual_price"])
        lu = np.log(sku_pos["units_sold"])
        pt_colors = sku_pos["is_promoted"].map({0: "steelblue", 1: "tomato"})
        axes[0].scatter(lp, lu, c=pt_colors, alpha=0.45, s=14, edgecolors="none")
        if lp.std() > 0:
            m_slope, b_int = np.polyfit(lp, lu, 1)
            x_line = np.linspace(lp.min(), lp.max(), 100)
            axes[0].plot(x_line, m_slope * x_line + b_int, "k--", lw=1.8,
                         label=f"OLS slope ≈ {m_slope:.2f}")
        axes[0].set_xlabel("log(Price)")
        axes[0].set_ylabel("log(Units Sold)")
        axes[0].set_title(f"Log-Log Demand — {selected_sku}")
        axes[0].legend(handles=[
            Line2D([0],[0], marker='o', color='w', markerfacecolor='steelblue', markersize=8, label='Not promoted'),
            Line2D([0],[0], marker='o', color='w', markerfacecolor='tomato',    markersize=8, label='Promoted'),
            Line2D([0],[0], linestyle='--', color='k', label=f'OLS slope ≈ {m_slope:.2f}' if lp.std()>0 else 'OLS'),
        ], fontsize=8)
        axes[0].spines["top"].set_visible(False)
        axes[0].spines["right"].set_visible(False)

        # Volume over time
        weekly = sku_pos.groupby("week_start").agg(
            units=("units_sold", "sum"),
            promoted=("is_promoted", "max"),
        ).reset_index()
        promo_weeks   = weekly[weekly["promoted"] == 1]
        no_promo_weeks= weekly[weekly["promoted"] == 0]
        axes[1].bar(no_promo_weeks["week_start"], no_promo_weeks["units"],
                    width=6, color="steelblue", alpha=0.6, label="Not promoted")
        axes[1].bar(promo_weeks["week_start"],    promo_weeks["units"],
                    width=6, color="tomato",    alpha=0.75, label="Promoted")
        axes[1].set_xlabel("Week")
        axes[1].set_ylabel("Units Sold (all stores)")
        axes[1].set_title(f"Weekly Volume — {selected_sku}")
        axes[1].legend(fontsize=8)
        axes[1].spines["top"].set_visible(False)
        axes[1].spines["right"].set_visible(False)
        plt.xticks(rotation=30)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Summary stats table
        st.markdown("---")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**SKU Stats**")
            st.dataframe(pd.DataFrame({
                "Metric": ["Avg Price", "Price Std", "Avg Weekly Units", "Promo Rate", "Stores"],
                "Value": [
                    f"${sku_pos['actual_price'].mean():.2f}",
                    f"${sku_pos['actual_price'].std():.2f}",
                    f"{sku_pos.groupby('week_start')['units_sold'].sum().mean():.1f}",
                    f"{sku_pos['is_promoted'].mean()*100:.1f}%",
                    f"{sku_pos['store_id'].nunique()}",
                ],
            }), hide_index=True, use_container_width=True)
        with c2:
            st.markdown("**Elasticity Estimate**")
            est_data = {
                "Metric": ["OLS Elasticity", "OLS SE", "p-value", "95% CI Low", "95% CI High"],
                "Value": [
                    f"{row['elasticity']:.4f}",
                    f"{row.get('elasticity_se', 'N/A')}",
                    f"{row.get('elasticity_pvalue', 'N/A')}",
                    f"{row.get('elasticity_ci_lo', 'N/A')}",
                    f"{row.get('elasticity_ci_hi', 'N/A')}",
                ],
            }
            if "elasticity_hier" in row and pd.notna(row.get("elasticity_hier")):
                est_data["Metric"].append("Hierarchical Elasticity")
                est_data["Value"].append(f"{row['elasticity_hier']:.4f}")
                est_data["Metric"].append("Shrinkage Weight (B)")
                est_data["Value"].append(f"{row.get('shrinkage_B', 'N/A')}")
            st.dataframe(pd.DataFrame(est_data), hide_index=True, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# VIEW 4 — PLAUSIBILITY MONITOR
# ══════════════════════════════════════════════════════════════════════════════
elif view == "Plausibility Monitor":
    st.title("Plausibility Monitor")
    st.markdown(
        "All flagged SKUs that need review before any pricing action. "
        "A small number of flags is expected from sampling noise. A large number signals a model issue."
    )

    # Summary
    flag_counts = elas["plausibility"].value_counts()
    cols = st.columns(len(flag_counts))
    for col, (flag, count) in zip(cols, flag_counts.items()):
        col.metric(flag.replace("FLAG: ", ""), count)

    pct_positive = (elas["elasticity"] > 0).mean()
    if pct_positive > 0.15:
        st.warning(f"{pct_positive:.1%} of SKUs have positive elasticity — investigate model specification.")
    else:
        st.success(f"Only {pct_positive:.1%} of SKUs have positive elasticity — within normal bounds.")

    st.markdown("---")

    flag_type = st.selectbox(
        "Filter by flag type",
        ["All flags (exclude OK)", "FLAG: positive elasticity", "FLAG: extreme < -6", "FLAG: near-zero"],
    )

    if flag_type == "All flags (exclude OK)":
        flagged = elas[elas["plausibility"] != "OK"].copy()
    else:
        flagged = elas[elas["plausibility"] == flag_type].copy()

    st.markdown(f"**{len(flagged)} SKUs** match.")

    with st.expander("What causes these flags?"):
        st.markdown("""
**Positive elasticity** — price increase associated with *more* demand:
- Promotions running simultaneously with price changes (confounding)
- List price filling in for missing scan price — no real price variation
- Very thin data (< 26 obs) with high noise
- Holiday demand spikes coinciding with temporary price increases

**Extreme < −6** — implausibly high elasticity:
- Outlier weeks (stock-out at one store, competitor promotion)
- Very few observations with high leverage points
- Pack-size change during the observation window (mix of different products)

**Near-zero** — essentially no price response detected:
- Price never changed during observation period (low CV)
- All stores at the same price every week (between-store pricing, not within-store)
- Promotion perfectly collinear with price (model can't separate them)
        """)

    display_cols = [c for c in [
        "sku_id", "brand", "category", "elasticity",
        "elasticity_ci_lo", "elasticity_ci_hi", "confidence",
        "data_tier", "n_obs", "price_cv", "plausibility",
    ] if c in flagged.columns]

    st.dataframe(
        flagged[display_cols].sort_values("elasticity", ascending=False).reset_index(drop=True),
        use_container_width=True,
    )

    st.download_button(
        "Download flagged SKUs (CSV)",
        flagged[display_cols].to_csv(index=False).encode(),
        file_name="flagged_skus.csv",
        mime="text/csv",
    )

    st.markdown("---")
    st.subheader("Elasticity Distribution — OK vs Flagged")
    fig, ax = plt.subplots(figsize=(11, 4))
    ok_e  = elas.loc[elas["plausibility"] == "OK",  "elasticity"]
    bad_e = elas.loc[elas["plausibility"] != "OK",  "elasticity"]
    ax.hist(ok_e,  bins=45, alpha=0.75, color="steelblue", label=f"OK ({len(ok_e)})")
    ax.hist(bad_e, bins=45, alpha=0.75, color="tomato",    label=f"Flagged ({len(bad_e)})")
    ax.axvline(0,  color="black", linestyle="--", lw=1.5, label="Zero")
    ax.axvline(-6, color="red",   linestyle=":",  lw=1.2, label="Extreme threshold (−6)")
    ax.set_xlabel("Price Elasticity of Demand")
    ax.set_ylabel("SKU count")
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# VIEW 5 — ROLLUP HEATMAP
# ══════════════════════════════════════════════════════════════════════════════
elif view == "Rollup Heatmap":
    st.title("Rollup Heatmap")
    st.markdown(
        "Volume-weighted average elasticity at category, chain, and state level. "
        "All rollups aggregate from SKU-level estimates — nothing is estimated directly at the aggregate."
    )

    conf_only = st.checkbox("Use HIGH-confidence SKUs only", value=False)
    elas_base = elas[elas["confidence"] == "HIGH"] if conf_only else elas[elas["plausibility"] == "OK"]

    if len(elas_base) == 0:
        st.warning("No SKUs pass the filter.")
        st.stop()

    # Build chain-level volume from POS + store_master (sku_elasticity.csv has only
    # one chain per SKU — the mode chain — so we can't use it for the heatmap)
    stores    = pd.read_csv(DATA_DIR / "store_master.csv")[["store_id", "chain"]]
    pos_chain = pos.merge(stores, on="store_id", how="left")
    sku_chain_vol = (
        pos_chain.groupby(["sku_id", "chain"])["units_sold"]
        .sum().reset_index().rename(columns={"units_sold": "vol"})
    )
    sku_cat = elas_base[["sku_id", "category", "elasticity"]].drop_duplicates("sku_id")
    chain_cat_data = sku_chain_vol.merge(sku_cat, on="sku_id", how="inner")

    # ── Chain × Category pivot ─────────────────────────────────────────────
    st.subheader("Chain × Category Heatmap")

    pivot_rows = []
    for (chain, cat), g in chain_cat_data.groupby(["chain", "category"]):
        tot = g["vol"].sum()
        if tot == 0 or g.empty: continue
        pivot_rows.append({
            "chain": chain, "category": cat,
            "elasticity": np.average(g["elasticity"], weights=g["vol"]),
        })

    if pivot_rows:
        pivot_df  = pd.DataFrame(pivot_rows)
        pivot_mat = pivot_df.pivot(index="chain", columns="category", values="elasticity")
        fig, ax = plt.subplots(figsize=(max(9, len(pivot_mat.columns)*1.8), max(4, len(pivot_mat)*0.65)))
        sns.heatmap(
            pivot_mat, annot=True, fmt=".2f", cmap="RdBu",
            center=-1.0, linewidths=0.5, ax=ax,
            cbar_kws={"label": "Weighted Avg Elasticity"},
        )
        ax.set_title("Volume-Weighted Avg Elasticity  (red = more elastic, blue = more inelastic)")
        ax.set_xlabel(""); ax.set_ylabel("")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown("---")

    tab1, tab2 = st.columns(2)

    # Chain bar
    with tab1:
        st.subheader("By Chain")
        chain_df = rollups["chain"].sort_values("weighted_avg_elasticity")
        fig, ax  = plt.subplots(figsize=(6, max(3.5, len(chain_df)*0.45)))
        colors   = [elas_color(e) for e in chain_df["weighted_avg_elasticity"]]
        ax.barh(chain_df["chain"], chain_df["weighted_avg_elasticity"],
                color=colors, alpha=0.85, edgecolor="white")
        ax.axvline(-1, color="black", linestyle="--", lw=1)
        ax.set_xlabel("Weighted Avg Elasticity")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Category bar
    with tab2:
        st.subheader("By Category")
        cat_df = rollups["category"].sort_values("weighted_avg_elasticity")
        fig, ax = plt.subplots(figsize=(6, max(3.5, len(cat_df)*0.5)))
        colors  = [elas_color(e) for e in cat_df["weighted_avg_elasticity"]]
        ax.barh(cat_df["category"], cat_df["weighted_avg_elasticity"],
                color=colors, alpha=0.85, edgecolor="white")
        ax.axvline(-1, color="black", linestyle="--", lw=1)
        ax.set_xlabel("Weighted Avg Elasticity")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown("---")
    st.subheader("Raw Rollup Tables")
    t1, t2, t3, t4 = st.tabs(["Category", "Chain", "State", "DMA"])
    with t1: st.dataframe(rollups["category"].sort_values("weighted_avg_elasticity"), use_container_width=True)
    with t2: st.dataframe(rollups["chain"].sort_values("weighted_avg_elasticity"),    use_container_width=True)
    with t3: st.dataframe(rollups["state"].sort_values("weighted_avg_elasticity"),    use_container_width=True)
    with t4: st.dataframe(rollups["dma"].sort_values("weighted_avg_elasticity"),      use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# VIEW 6 — PROMOTION LIFT
# ══════════════════════════════════════════════════════════════════════════════
elif view == "Promotion Lift":
    st.title("Promotion Lift Analysis")
    st.markdown(
        "Volume lift from promotional activity, estimated by comparing promoted vs. "
        "non-promoted weeks within each category."
    )

    # Build lift from POS data directly
    merge_cols = [c for c in ["sku_id", "category", "brand"] if c in elas.columns]
    pos_cat = pos.merge(
        elas[merge_cols].drop_duplicates("sku_id"),
        on="sku_id", how="left"
    )
    pos_cat = pos_cat[(pos_cat["units_sold"] > 0) & (pos_cat["actual_price"] > 0)].copy()
    pos_cat["log_units"] = np.log(pos_cat["units_sold"])

    # Category-level lift
    lift_rows = []
    for cat, g in pos_cat.groupby("category"):
        promo   = g[g["is_promoted"] == 1]["log_units"].mean()
        no_promo= g[g["is_promoted"] == 0]["log_units"].mean()
        n_promo = (g["is_promoted"] == 1).sum()
        n_weeks_promo = g[g["is_promoted"]==1]["week_start"].nunique() if "week_start" in g.columns else 0
        lift_rows.append({
            "category":    cat,
            "lift_pct":    (np.exp(promo - no_promo) - 1) * 100 if not np.isnan(promo - no_promo) else np.nan,
            "promo_obs":   n_promo,
            "avg_log_promo":    promo,
            "avg_log_no_promo": no_promo,
        })

    lift_df = pd.DataFrame(lift_rows).dropna()

    if len(lift_df) == 0:
        st.info("No promotion data found. Ensure pos_sales.csv has an is_promoted column.")
    else:
        col_a, col_b = st.columns([1.2, 1])

        with col_a:
            st.subheader("Volume Lift by Category (%)")
            lift_df_s = lift_df.sort_values("lift_pct", ascending=True)
            fig, ax = plt.subplots(figsize=(7, 4))
            colors = ["steelblue" if v >= 0 else "tomato" for v in lift_df_s["lift_pct"]]
            bars = ax.barh(lift_df_s["category"], lift_df_s["lift_pct"],
                           color=colors, edgecolor="white", alpha=0.85)
            for bar, val in zip(bars, lift_df_s["lift_pct"]):
                ax.text(
                    bar.get_width() + 0.3 if val >= 0 else bar.get_width() - 0.3,
                    bar.get_y() + bar.get_height()/2,
                    f"{val:+.1f}%", va="center", fontsize=10,
                    ha="left" if val >= 0 else "right",
                )
            ax.axvline(0, color="black", lw=0.8)
            ax.set_xlabel("Estimated Lift (%)")
            ax.set_title("Promoted vs. Non-Promoted Weeks")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        with col_b:
            st.subheader("Lift Summary Table")
            st.dataframe(
                lift_df[["category", "lift_pct", "promo_obs"]]
                .rename(columns={"lift_pct": "Lift %", "promo_obs": "Promo Obs"})
                .sort_values("Lift %", ascending=False)
                .reset_index(drop=True),
                use_container_width=True,
            )

        st.markdown("---")
        st.subheader("Promoted vs. Non-Promoted Volume — All Categories")

        cats_all = sorted(pos_cat["category"].dropna().unique().tolist())
        sel_cats = st.multiselect("Select categories", cats_all, default=cats_all[:3])

        if sel_cats:
            plot_data = pos_cat[pos_cat["category"].isin(sel_cats)].copy()
            fig, axes = plt.subplots(1, len(sel_cats), figsize=(5 * len(sel_cats), 4), sharey=False)
            if len(sel_cats) == 1:
                axes = [axes]
            for ax, cat in zip(axes, sel_cats):
                g = plot_data[plot_data["category"] == cat]
                promo_vals    = g[g["is_promoted"] == 1]["log_units"]
                no_promo_vals = g[g["is_promoted"] == 0]["log_units"]
                ax.hist(no_promo_vals, bins=30, alpha=0.6, color="steelblue", label="Not promoted", density=True)
                ax.hist(promo_vals,    bins=30, alpha=0.6, color="tomato",    label="Promoted",     density=True)
                ax.axvline(no_promo_vals.mean(), color="steelblue", linestyle="--", lw=1.5)
                ax.axvline(promo_vals.mean(),    color="tomato",    linestyle="--", lw=1.5)
                ax.set_title(cat)
                ax.set_xlabel("log(Units)")
                ax.legend(fontsize=8)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
            plt.suptitle("Log-Units Distribution: Promoted vs. Not Promoted", y=1.02, fontsize=12)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
