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
  Phase 2: Demand Forecasting (Statistical Baselines vs. LightGBM)
        │
        ▼
  Phase 3: Inventory Optimization (Safety Stock, ROP, Monte Carlo)
        │
        ▼
  Phase 4: Streamlit Decision Dashboard & AI Operations Assistant
```

## Phase 1 Highlights (Current)
- **Reproducible 50-SKU Quick-Commerce Dataset:** 2 years (730 days) of daily SKU sales across 5 categories with Pareto revenue concentration, 3 demand volatility archetypes (stable, seasonal, erratic), promotional lifts, and realistic raw-data defects.
- **Automated Data Cleaning:** Deduplication, invalid-SKU filtering, return separation, missing-value handling, and per-SKU outlier capping with a structured `cleaning_report.json`.
- **SQLite Analytical Warehouse:** Relational schema (`sales`, `sku_catalog`) with indexed SQL queries for category KPIs and promotional lift analysis.
- **ABC-XYZ Inventory Segmentation:** Revenue Pareto (A/B/C) × Demand Volatility CV (X/Y/Z) 9-cell matrix with tailored IE replenishment policies and publication-ready charts.

## Quickstart

```bash
# Run Phase 1 end-to-end pipeline
python3 -m src.run_phase1

# Run unit tests
pytest -v
```

## Project Structure

```text
smart-inventory-dss/
├── docs/superpowers/
│   ├── specs/2026-12-03-smart-inventory-dss-design.md
│   └── plans/2026-12-03-phase1-data-abc-xyz.md
├── src/
│   ├── data/
│   │   ├── generate_dataset.py
│   │   ├── clean_data.py
│   │   └── warehouse.py
│   ├── analytics/
│   │   ├── abc_xyz.py
│   │   └── visualize_phase1.py
│   └── run_phase1.py
├── tests/
│   └── test_phase1.py
├── data/
│   ├── raw/
│   └── processed/
└── reports/figures/
```
