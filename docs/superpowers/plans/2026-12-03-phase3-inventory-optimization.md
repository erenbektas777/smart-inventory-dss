# Phase 3 Implementation Plan: Stochastic Inventory Optimization & Monte Carlo Simulation

**Goal:** Build and verify Phase 3 of SmartStock AI: ABC-XYZ tailored `(s, S)` inventory optimization (dynamic Safety Stock & Reorder Point), Common-Random-Numbers Monte Carlo simulation comparing Static Baseline vs. SmartStock AI, visualizations, and pytest suite.

## Tasks
1. Scaffold `src/inventory/__init__.py` and save plan doc.
2. Implement `src/inventory/policy.py` (`SERVICE_LEVEL_MAP`, `CYCLE_DAYS_MAP`, `calculate_safety_stock`, `compute_inventory_policies`).
3. Implement `src/inventory/simulator.py` (`simulate_sku_policy`, `run_portfolio_simulation`).
4. Implement `src/inventory/visualize_phase3.py` (`plot_policy_cost_comparison`, `plot_inventory_trajectory`).
5. Implement `src/run_phase3.py` and update `README.md`.
6. Implement `tests/test_phase3.py`, run `pytest -v` and `python3 -m src.run_phase3`, and commit.
