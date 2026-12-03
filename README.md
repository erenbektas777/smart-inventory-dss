# SmartStock AI — Demand Forecasting & Inventory Decision Support System

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://smartstockproject.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)

> **Try the Live App:** [https://smartstockproject.streamlit.app/](https://smartstockproject.streamlit.app/)

End-to-end Industrial Engineering & Data Science portfolio project combining **data engineering (Python + SQL)**, **probabilistic machine learning demand forecasting**, **stochastic inventory optimization & Monte Carlo simulation**, **Mixed-Integer Linear Programming (MILP) budget/MOQ optimization**, and an **interactive 5-tab Streamlit decision dashboard**.

---

## Architecture (4 Phases)

```text
[Retail & Quick-Commerce Sales Data (Built-in or Custom CSV)]
        │
        ▼
  Phase 1: Data Pipeline, SQL Warehouse & ABC-XYZ Segmentation     [COMPLETE]
        │
        ▼
  Phase 2: Demand Forecasting (Baselines, ML, Quantiles, Auto-Champ) [COMPLETE]
        │
        ▼
  Phase 3: Inventory Optimization (Safety Stock, ROP, Monte Carlo)  [COMPLETE]
        │
        ▼
  Phase 4: 5-Tab Streamlit Dashboard, AI Assistant & MILP Optimizer [COMPLETE]
```

## Key Features
- **Production Forward Forecasting & ERP Order Plan:** Refits ML & Quantile models on 100% of historical data to recursively forecast the next **14, 30, or 60 future days**, compute Days of Supply, flag `URGENT` replenishment items, and export an ERP-ready Purchase Order CSV.
- **Bring Your Own CSV & Real-Data Hygiene:** Upload any external retail/e-commerce sales CSV via the Streamlit sidebar, auto-map arbitrary column names (including optional `current_stock`), automatically filter non-inventory/service rows, and run the full pipeline live in memory.
- **Probabilistic Quantile Forecasting & Auto-Champion:** Trains `P50/P90/P95` quantile `HistGradientBoosting` models and automatically selects the lowest-MAE champion model per SKU on a leakage-free internal validation window.
- **Stochastic `(s, S)` Policy & Monte Carlo Validation:** Computes ABC-XYZ tailored Safety Stock (accounting for both demand and lead-time uncertainty) and validates cost & fill-rate gains across 10,000 Common-Random-Numbers simulation trajectories.
- **Budget & MOQ MILP Optimizer (Operations Research):** Uses `scipy.optimize.milp` to maximize protected stockout value under purchasing budget caps and supplier Minimum Order Quantities (MOQ).
- **Grounded AI Operations Assistant (Dual-Mode: Gemini Text-to-SQL + Expanded Local Engine):** Bilingual (English & Turkish) operations Q&A supporting free-form read-only Text-to-SQL via Gemini (`GEMINI_API_KEY`) and 100% offline SKU, Category, ABC-XYZ Segment, MILP Budget, and Risk analytics.

---

## Key Verified Results

| Area | Metric | Baseline | SmartStock AI | Impact |
| :--- | :--- | :---: | :---: | :--- |
| **ABC-XYZ Segmentation** | Pareto Concentration | — | 13 A-SKUs (26%) | **81.11%** of total revenue |
| **Demand Forecasting (60d)** | Overall WAPE | 118.78% (Seasonal Naive) | **86.71%** (`Auto-Champion`) | **-32.07 pp** error reduction |
| **Inventory Simulation (60d)** | Total Portfolio Cost | 422,984.71 | **355,115.43** | **-16.05%** (`67,869.28` saved) |
| **Service Level (60d)** | Avg Fill Rate | 92.95% | **94.95%** | **+2.00 pp** higher availability |
| **Stockout Risk (60d)** | Stockout Day Rate | 3.13% | **2.39%** | **-23.6%** fewer stockout days |
| **MILP Budget Optimizer** | 75% Cap / MOQ=12 | 176,733.48 ideal | **132,536.42** allocated | **99.99%** budget utilization; 99.97% A-class funded |

---

## Visual Highlights

| ABC-XYZ Segmentation Matrix | Forecast Model Comparison | Portfolio Cost Comparison |
| :---: | :---: | :---: |
| ![ABC-XYZ Matrix](reports/figures/02_abc_xyz_heatmap.png) | ![Forecast Model Comparison](reports/figures/03_model_comparison_wape.png) | ![Policy Cost Comparison](reports/figures/06_policy_cost_comparison.png) |

---

## How to Run Locally (Step-by-Step)

### Prerequisites
- **Python 3.10+** (tested on Python 3.13)
- **Git**

### 1. Clone the Repository
```bash
git clone https://github.com/erenbektas777/smart-inventory-dss.git
cd smart-inventory-dss
```

### 2. Create & Activate a Virtual Environment

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch the Interactive Dashboard
```bash
streamlit run app.py
```
Your browser will open automatically at **`http://localhost:8501`**. All pre-generated demo outputs load immediately—no extra setup required.

### 5. (Optional) Test with a Real External Retail CSV
1. In the left sidebar, switch **Data Source** to **Upload Custom CSV**.
2. Upload **`data/external/online_retail_top30_skus.csv`** (a real 30-SKU sample extracted from the 541,909-row UCI Online Retail dataset) or any of your own sales CSVs.
3. Verify the auto-detected column mappings (`Date`, `SKU ID`, `Units Sold`, `Unit Price`) and click **Run Live Analysis**.

### 6. (Optional) Enable Gemini LLM Narrative Mode
The AI Operations Assistant works 100% offline with zero API keys. To optionally enable natural-language narrative polishing via Gemini:

**macOS / Linux:**
```bash
pip install google-genai
export GEMINI_API_KEY="your_api_key_here"
streamlit run app.py
```

**Windows (PowerShell):**
```powershell
pip install google-genai
$env:GEMINI_API_KEY="your_api_key_here"
streamlit run app.py
```

### 7. (Optional) Re-Run Pipelines, External Validator & Automated Tests
```bash
# Re-generate all Phase 1–3 processed datasets and figures
python3 -m src.run_phase1
python3 -m src.run_phase2
python3 -m src.run_phase3

# Run 5-point engineering validation on an external CSV
python3 -m src.validate_external_csv data/external/online_retail_top30_skus.csv

# Run the full automated test suite (27 tests)
pytest -v
```

---

## Free Cloud Deployment (Streamlit Community Cloud)
1. Push this repository to a public GitHub repository.
2. Sign in to [share.streamlit.io](https://share.streamlit.io/) with GitHub and click **New app**.
3. Select your repository, branch `main`, and main file path `app.py`, then click **Deploy!** (Streamlit automatically installs `requirements.txt` and serves your live public URL).

---

## Project Structure

```text
smart-inventory-dss/
├── app.py                              # 5-tab Streamlit + Plotly Decision Dashboard
├── requirements.txt                    # Python dependencies for local & cloud setup
├── README.md
├── docs/
│   ├── CV_AND_INTERVIEW_GUIDE.md       # Ready-to-use CV bullets & IE interview Q&A
│   └── superpowers/
│       ├── specs/2026-12-03-smart-inventory-dss-design.md
│       └── plans/
├── src/
│   ├── data/                           # Dataset generator, cleaning, SQLite, custom CSV adapter
│   ├── analytics/                      # ABC-XYZ segmentation & Phase 1 charts
│   ├── forecasting/                    # Temporal features, Baselines, HistGBM, Quantiles, Auto-Champ
│   ├── inventory/                      # (s, S) Safety Stock/ROP, Monte Carlo, MILP Budget/MOQ
│   ├── assistant/                      # Grounded bilingual AI Operations Assistant
│   ├── run_phase1.py
│   ├── run_phase2.py
│   ├── run_phase3.py
│   └── validate_external_csv.py        # 5-point engineering sanity-check validator
├── tests/                              # 27 pytest unit & integration tests
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/online_retail_top30_skus.csv
└── reports/figures/                    # 7 publication-ready PNG figures
```
