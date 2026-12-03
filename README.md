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
  Phase 3: Inventory Optimization (Safety Stock, ROP, Monte Carlo) [COMPLETE]
        │
        ▼
  Phase 4: Streamlit Decision Dashboard & AI Operations Assistant
```

## Phase 1–3 Highlights
- **Phase 1 (Data & ABC-XYZ):** Reproducible 50-SKU dataset, automated cleaning, SQLite SQL warehouse, and 9-cell ABC-XYZ segmentation.
- **Phase 2 (Demand Forecasting):** Leakage-free temporal feature engineering and 60-day holdout comparison (`HistGradientBoostingRegressor` vs. `Seasonal Naive`, `MA-7`, `MA-28`) using `WAPE`, `MAE`, `RMSE`, and `Bias`.
- **Phase 3 (IE Optimization & Simulation):** ABC-XYZ tailored `(s, S)` policies with dynamic Safety Stock (demand + lead-time uncertainty) validated through Common-Random-Numbers Monte Carlo simulation (200 runs/SKU).

## Quickstart

```bash
# Run Phases 1, 2, and 3 pipelines
python3 -m src.run_phase1
python3 -m src.run_phase2
python3 -m src.run_phase3

# Run all unit tests
pytest -v
```
