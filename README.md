# InsiteAI — CPG Price Elasticity of Demand

A data science project that estimates price elasticity for ~250 consumer-packaged-goods (CPG) SKUs across a retail network, and translates those estimates into actionable pricing guidance.

**View notebooks (GitHub can't render them inline — use these links):**
- [01 — Exploratory Data Analysis](https://nbviewer.org/github/Jayati1290/InsiteAI_JC/blob/main/notebooks/01_eda.ipynb)
- [02 — Elasticity Modeling & Pricing Guidance](https://nbviewer.org/github/Jayati1290/InsiteAI_JC/blob/main/notebooks/02_elasticity.ipynb)

---

## What this project does

Brand managers and category teams need to know how sensitive their products are to price changes. This project answers two questions:

1. **If I raise this SKU's price by 1%, how much volume do I expect to lose?** — the price elasticity of demand.
2. **How much volume lift do promotions actually deliver, net of the normal price-demand relationship?** — the promotion lift.

The analysis runs end-to-end from raw transactional data to a `pricing_guidance.csv` table that maps every eligible SKU to a recommended action (hold/raise, monitor, promote selectively, avoid price increase).

---

## Project structure

```
InsiteAI_JC/
│
├── data/                         # Raw input files (not committed to version control)
│   ├── pos_sales.csv             # Weekly SKU × store point-of-sale: units sold, actual price
│   ├── pricing_feed.csv          # Weekly SKU × store: regular price, price source flag
│   ├── product_master.csv        # SKU attributes: brand, category, COGS, strategic flag
│   ├── store_master.csv          # Store attributes: chain, state, DMA, urban/rural
│   ├── promotional_calendar.csv  # Promo events: SKU × chain, date range, discount depth, trade tactics
│   └── panel_data.csv            # Household panel: purchase frequency and basket-size data
│
├── notebooks/
│   ├── 01_eda.ipynb              # Exploratory data analysis — data quality, distributions,
│   │                             #   correlations, promo patterns, panel structure
│   └── 02_elasticity.ipynb       # Elasticity estimation — OLS, Bayesian hierarchical,
│                                 #   validation, rollups, pricing guidance, promo lift
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py            # Load CSVs, merge into core dataset, expand promo calendar
│   ├── features.py               # Log transforms, seasonality harmonics, data-tier assignment
│   └── validation.py             # Plausibility flags, confidence tiers, pricing action labels,
│                                 #   volume-weighted rollup utility
│
├── outputs/                      # Generated charts and result tables (reproduced by notebooks)
│   ├── sku_elasticity.csv        # One row per SKU: OLS + hierarchical elasticity, SE, tier, flags
│   ├── pricing_guidance.csv      # Adds confidence tier and pricing action label
│   ├── elasticity_by_category.csv
│   ├── elasticity_by_chain.csv
│   ├── elasticity_by_state.csv
│   ├── elasticity_by_dma.csv
│   ├── elasticity_sanity_check.csv
│   └── *.png                     # All charts produced by both notebooks
│
├── app.py                        # (Streamlit dashboard — work in progress)
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

---

## Data sources

| File | Grain | Key columns |
|---|---|---|
| `pos_sales.csv` | week × SKU × store | `units_sold`, `actual_price` |
| `pricing_feed.csv` | week × SKU × store | `regular_price`, `price_source` |
| `product_master.csv` | SKU | `brand`, `category`, `cogs`, `is_strategic` |
| `store_master.csv` | store | `chain`, `state`, `dma`, `urban_rural` |
| `promotional_calendar.csv` | event (multi-week) | `discount_depth`, `has_feature_ad`, `has_display`, `is_tpr` |
| `panel_data.csv` | household | purchase frequency, basket data |

---

## How to run

### 1. Set up the environment

```bash
conda create -n insiteai python=3.11
conda activate insiteai
pip install -r requirements.txt
python -m ipykernel install --user --name insiteai --display-name "insiteai"
```

### 2. Run the notebooks in order

Open Jupyter and run cells top-to-bottom:

```
notebooks/01_eda.ipynb        # ~5–10 min, produces all eda_*.png outputs
notebooks/02_elasticity.ipynb # ~10–20 min, produces sku_elasticity.csv and pricing_guidance.csv
```

### 3. (Optional) Launch the Streamlit dashboard

```bash
conda activate insiteai
streamlit run app.py
```

---

## Outputs explained

### `sku_elasticity.csv`

| Column | Meaning |
|---|---|
| `sku_id` | Product identifier |
| `elasticity` | OLS price elasticity (log-log coefficient) |
| `elasticity_se` | Standard error of the OLS estimate |
| `elasticity_pvalue` | p-value for the null hypothesis elasticity = 0 |
| `elasticity_hier` | Bayesian hierarchical (shrunk) elasticity |
| `hier_post_std` | Posterior standard deviation of the hierarchical estimate |
| `shrinkage_B` | Fraction of shrinkage toward the category mean (0 = no shrinkage, 1 = full) |
| `data_tier` | HIGH / MEDIUM / LOW / EXCLUDED based on observation count and price variation |
| `plausibility` | OK / FLAG: positive elasticity / FLAG: extreme < -6 / FLAG: near-zero |
| `total_units` | Total units sold over the full sample period |

### `pricing_guidance.csv`

Adds `confidence` (HIGH / MEDIUM / LOW / LOW (pooled)) and `pricing_action`:

| Action | Interpretation |
|---|---|
| HOLD/RAISE — inelastic; margin headroom | Elasticity between 0 and –0.5; customers barely react to price |
| MONITOR — moderate sensitivity | Elasticity between –0.5 and –1.0 |
| PROMOTE SELECTIVELY — elastic | Elasticity between –1.0 and –1.5; price increases will cost volume |
| AVOID PRICE INCREASE — highly elastic | Elasticity below –1.5; very sensitive to price |
| LOW CONFIDENCE — directional only | Estimate exists but data is thin; use with caution |
| REVIEW — implausible estimate | Estimate failed plausibility checks; investigate before acting |

### Rollup CSVs

`elasticity_by_category.csv`, `elasticity_by_chain.csv`, `elasticity_by_state.csv`, `elasticity_by_dma.csv` — volume-weighted average and median elasticity at each aggregation level, for category management and regional pricing decisions.

---

## Methodology summary

### Elasticity model

Price elasticity is estimated from a **log-log OLS regression** fit separately for each SKU:

```
log(units_sold) = β·log(actual_price) + γ·promo_features + seasonality + time_trend + store_FE + ε
```

The coefficient β is the price elasticity of demand directly — a 1% price increase leads to β% change in units.

**Controls included:**
- Promotion features: discount depth, feature ad flag, display flag, TPR flag
- Seasonality: sin/cos harmonic encoding of week-of-year
- Linear time trend to capture secular volume drift
- Store fixed effects (demeaning within each store)

### Data tiers

SKUs are stratified before modeling based on how much usable data they have:

| Tier | Minimum observations | Minimum price CV | Approach |
|---|---|---|---|
| HIGH | 104 weeks | 3% | Full OLS, estimates trusted directly |
| MEDIUM | 52 weeks | 2% | Full OLS, used with moderate confidence |
| LOW | 26 weeks | — | OLS + Bayesian shrinkage toward category mean |
| EXCLUDED | < 26 weeks | — | Insufficient data, no estimate produced |

### Bayesian hierarchical model (DerSimonian-Laird)

For LOW-tier SKUs, the OLS estimate is noisy. The project applies **Normal-Normal Bayesian shrinkage** using the DerSimonian-Laird meta-analysis estimator:

1. Estimate the between-SKU variance τ² within each category from the OLS residuals
2. Compute shrinkage weight B = σ²/(σ² + τ²) — how much of the posterior comes from the category prior vs the SKU-level data
3. Posterior estimate: β_post = (1 − B)·β_OLS + B·μ_category

SKUs with high OLS standard errors (noisy, data-thin) shrink heavily toward their category mean. SKUs with low OLS standard errors (data-rich) keep most of their individual estimate.

### Validation

- **Plausibility checks:** positive elasticity, extreme values (< −6), near-zero values all flagged
- **Hard assertion:** if more than 30% of SKUs show positive elasticity, the notebook halts — this signals a model specification problem
- **Out-of-sample rolling-window RMSE:** model is retrained on expanding windows and validated on held-out periods
- **Industry benchmark comparison:** estimated elasticities are compared against CPG benchmarks by category
- **Promotion coefficient sanity:** promo lift from the regression γ is compared to raw EDA lift as a cross-check

---

## Dependencies

See `requirements.txt`. Key packages:

| Package | Purpose |
|---|---|
| pandas, numpy | Data manipulation |
| statsmodels | OLS regression with HC3 robust standard errors |
| scipy | Kruskal-Wallis test, statistical utilities |
| matplotlib, seaborn | Charts |
| scikit-learn | Rolling-window cross-validation, BayesianRidge (secondary check) |
| streamlit | Dashboard (app.py) |
