# Phase 2 Implementation Plan: Demand Forecasting (Baselines vs. ML)

**Goal:** Build and verify Phase 2 of SmartStock AI: complete daily time-series panel, leakage-free feature engineering, statistical baselines vs. `HistGradientBoostingRegressor`, retail forecast evaluation (`WAPE`, `MAE`, `RMSE`, `Bias`), visualizations, and pytest suite.

## Tasks
1. Scaffold `src/forecasting/__init__.py` and save plan doc.
2. Implement `src/forecasting/metrics.py` (`evaluate_forecasts`, `evaluate_by_group`).
3. Implement `src/forecasting/features.py` (`build_complete_daily_panel`, `create_forecast_features`, `temporal_train_test_split`).
4. Implement `src/forecasting/models.py` (`FEATURE_COLUMNS`, `predict_baselines`, `train_and_predict_ml`).
5. Implement `src/forecasting/visualize_phase2.py` (`plot_model_comparison`, `plot_actual_vs_forecast`, `plot_feature_importance`).
6. Implement `src/run_phase2.py` and update `README.md`.
7. Implement `tests/test_phase2.py`, run `pytest -v` and `python3 -m src.run_phase2`, and commit.
