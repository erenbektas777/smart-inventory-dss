# Design Doc: SmartStock AI — Demand Forecasting & Inventory Decision Support System

**Date:** 2026-12-03
**Author:** Eren Bektaş (ITU Industrial Engineering) & AI Mentor

## 1. Intent & Why
Build an end-to-end, interview-ready Industrial Engineering & Data Science portfolio project that bridges **ML demand forecasting** with **IE inventory optimization and simulation**. Rather than stopping at forecast accuracy metrics, the system translates forecast uncertainty into actionable replenishment decisions (Safety Stock, Reorder Point, `(s, S)` policy) and quantifies financial impact via Monte Carlo simulation.

## 2. Goals, Non-Goals & Anti-Goals
- **Goals:**
  - Clean, reproducible retail/quick-commerce dataset with realistic IE cost & lead-time parameters.
  - SQL analytical warehouse (SQLite) + ABC-XYZ 9-cell inventory segmentation.
  - Leakage-free temporal forecasting comparison (statistical baselines vs. LightGBM).
  - Dynamic Safety Stock, ROP, `(s, S)` optimization, and 1,000+ run Monte Carlo simulation proving cost & stockout reduction.
  - Interactive Streamlit dashboard with scenario sliders and an AI Operations Assistant.
  - Educational checkpoints at every phase so every formula, SQL query, and modeling choice is deeply understood.
- **Non-Goals:** Live ERP integration, user authentication, deep learning sequence models on small tabular data, or heavy cloud infrastructure.
- **Anti-Goals:** "Black-box" code without business interpretation or IE justification.

## 3. Approaches Considered & Selection
1. **Option 1 (Selected): Smart Inventory & Replenishment Decision Support System** — Combines retail/e-commerce demand forecasting, ABC-XYZ segmentation, stochastic inventory optimization, and interactive scenario simulation. Best fit for learning Python/data workflows progressively while showcasing core IE value.
2. **Option 2: Dynamic Pricing & Markdown Optimization** — Strong commercial/pricing focus, but price elasticity estimation is less intuitive as a first coding-heavy IE project.
3. **Option 3: Quick-Commerce Courier & Shift Scheduling Simulator** — Strong operations/discrete-event simulation focus, but excludes inventory/retail replenishment.

## 4. 4-Phase Architecture & Tech Stack
- **Phase 1:** Data generation, cleaning, SQLite SQL warehouse, ABC-XYZ segmentation, visualizations.
- **Phase 2:** Temporal train/test split, lag/rolling/calendar/promo features, Baselines vs. LightGBM (WAPE, MAE, Bias).
- **Phase 3:** Dynamic Safety Stock, ROP, `(s, S)` policy, Monte Carlo simulation comparing static baseline vs. SmartStock AI.
- **Phase 4:** Streamlit dashboard, AI Assistant (Gemini API with deterministic local fallback), GitHub polish & CV bullets.
- **Tech Stack:** Python 3.13 (`pandas`, `numpy`, `sqlite3`, `matplotlib`, `seaborn`, `scipy`, `scikit-learn`, `lightgbm`, `streamlit`, `pytest`).
