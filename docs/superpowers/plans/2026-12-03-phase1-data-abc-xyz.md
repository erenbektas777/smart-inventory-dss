# Phase 1 Implementation Plan: Data Pipeline, SQL Warehouse & ABC-XYZ Segmentation

**Goal:** Implement and verify Phase 1 of SmartStock AI in `smart-inventory-dss`: reproducible 50-SKU dataset generation, data cleaning, SQLite analytical warehouse, ABC-XYZ segmentation with Pareto and heatmap charts, end-to-end runner, and pytest suite.

## Tasks
1. Scaffold repository structure, `.gitignore`, `README.md`, Design Doc, and package `__init__.py` files.
2. Implement `src/data/generate_dataset.py` (`generate_retail_dataset`) producing `sku_catalog.csv` and `raw_sales.csv` with Pareto demand, 3 volatility archetypes, seasonality, promo lifts, and realistic raw defects.
3. Implement `src/data/clean_data.py` (`clean_sales_data`) and `src/data/warehouse.py` (`load_to_sqlite`, `run_sql_query`, `get_category_kpis`, `get_sku_summary_sql`).
4. Implement `src/analytics/abc_xyz.py` (`compute_abc_xyz`, `build_abc_xyz_matrix`) and `src/analytics/visualize_phase1.py` (`plot_abc_pareto`, `plot_abc_xyz_heatmap`).
5. Implement `src/run_phase1.py` to execute the full Phase 1 pipeline and print summary metrics.
6. Implement `tests/test_phase1.py` covering reproducibility, cleaning, SQLite parity, ABC-XYZ edge cases, and end-to-end artifacts; verify with `pytest -v` and `python3 -m src.run_phase1`, then commit.
