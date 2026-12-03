# SmartStock AI — Demand Forecasting & Inventory Decision Support System

End-to-end Industrial Engineering & Data Science portfolio project combining **data engineering (Python + SQL)**, **machine learning demand forecasting**, **stochastic inventory optimization & Monte Carlo simulation**, and an **interactive AI-assisted decision support dashboard**.

## Architecture (4 Phases)

```text
[Retail & Quick-Commerce Sales Data]
        │
        ▼
  Phase 1: Data Pipeline, SQL Warehouse & ABC-XYZ Segmentation  [COMPLETE]
        │
        ▼
  Phase 2: Demand Forecasting (Statistical Baselines vs. ML)    [COMPLETE]
        │
        ▼
  Phase 3: Inventory Optimization (Safety Stock, ROP, Monte Carlo)
        │
        ▼
  Phase 4: Streamlit Decision Dashboard & AI Operations Assistant
```

## Phase 1 Highlights
- **Reproducible 50-SKU Quick-Commerce Dataset:** 2 years (730 days) of daily SKU sales across 5 categories with Pareto revenue concentration, 3 demand volatility archetypes, promotional lifts, and realistic raw-data defects.
- **Automated Data Cleaning & SQLite Warehouse:** Deduplication, return separation, outlier capping, and indexed SQL analytics.
- **ABC-XYZ Segmentation:** Revenue Pareto (A/B/C) × Demand Volatility CV (X/Y/Z) 9-cell matrix with tailored IE replenishment policies.

## Phase 2 Highlights (Current)
- **Complete Daily Panel & Leakage-Free Features:** Zero-filled Cartesian date×SKU panel with strictly past lag (`1, 7, 14, 28`) and shifted rolling statistics, calendar encodings, and promotional flags.
- **Temporal Validation (60-Day Holdout):** Evaluates `Seasonal Naive (Lag-7)`, `MA-7`, `MA-28`, and `HistGradientBoostingRegressor` using retail metrics (`WAPE`, `MAE`, `RMSE`, `Bias`) overall and by ABC segment.
- **Forecast Uncertainty Export:** Computes per-SKU residual standard deviation (`sku_forecast_summary.csv`) to feed Phase 3 dynamic Safety Stock optimization.

## Quickstart

```bash
# Run Phase 1 & Phase 2 pipelines
python3 -m src.run_phase1
python3 -m src.run_phase2

# Run all unit tests
pytest -v
```
