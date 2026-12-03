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
  Phase 4: Streamlit Decision Dashboard & AI Operations Assistant [COMPLETE]
```

## Features
- **Bring Your Own CSV & Real-Data Hygiene:** Upload any external retail/e-commerce sales CSV via the Streamlit sidebar, auto-map arbitrary column names, automatically filter non-inventory/service rows (postage, fees, manual adjustments), and run the full pipeline live in memory.
- **Probabilistic Quantile Forecasting & Auto-Champion:** Trains `P50/P90/P95` quantile `HistGradientBoosting` models and automatically selects the lowest-MAE champion model per SKU on a leakage-free internal validation window.
- **Budget & MOQ MILP Optimizer (Operations Research):** Uses `scipy.optimize.milp` to maximize protected stockout value under purchasing budget caps and supplier Minimum Order Quantities (MOQ).
- **5-Tab Decision Dashboard & AI Operations Assistant:** Executive KPIs, ML + Quantile forecast plots, live What-If scenario simulator, bilingual operations Q&A, and MILP purchase order planner.

## Key Verified Results

| Area | Metric | Baseline | SmartStock AI | Impact |
| :--- | :--- | :---: | :---: | :--- |
| **ABC-XYZ Segmentation** | Pareto Concentration | — | 13 A-SKUs (26%) | **81.11%** of total revenue |
| **Demand Forecasting (60d)** | Overall WAPE | 118.78% (Seasonal Naive) | **87.96%** (`HistGBM`) | **-30.82 pp** error reduction |
| **Inventory Simulation (60d)** | Total Portfolio Cost | 422,984.71 | **355,115.43** | **-16.05%** (`67,869.28` saved) |
| **Service Level (60d)** | Avg Fill Rate | 92.95% | **94.95%** | **+2.00 pp** higher availability |
| **Stockout Risk (60d)** | Stockout Day Rate | 3.13% | **2.39%** | **-23.6%** fewer stockout days |

## Quickstart

```bash
# 1. Run the 4-phase analytical pipeline (optional; outputs are pre-generated)
python3 -m src.run_phase1
python3 -m src.run_phase2
python3 -m src.run_phase3

# 2. Launch the interactive Streamlit Decision Dashboard
streamlit run app.py

# 3. Run the automated test suite (18 tests)
pytest -v
```

## Project Structure

```text
smart-inventory-dss/
├── app.py                              # 4-tab Streamlit + Plotly Decision Dashboard
├── README.md
├── docs/
│   ├── CV_AND_INTERVIEW_GUIDE.md       # Ready-to-use CV bullets & IE interview Q&A
│   └── superpowers/
│       ├── specs/2026-12-03-smart-inventory-dss-design.md
│       └── plans/
├── src/
│   ├── data/                           # Dataset generator, cleaning, SQLite warehouse
│   ├── analytics/                      # ABC-XYZ segmentation & Phase 1 charts
│   ├── forecasting/                    # Temporal features, Baselines vs HistGBM, metrics
│   ├── inventory/                      # (s, S) Safety Stock/ROP & Monte Carlo simulator
│   ├── assistant/                      # Grounded bilingual AI Operations Assistant
│   ├── run_phase1.py
│   ├── run_phase2.py
│   └── run_phase3.py
├── tests/                              # 18 pytest unit & integration tests
├── data/
│   ├── raw/
│   └── processed/
└── reports/figures/                    # 7 publication-ready PNG figures
```
