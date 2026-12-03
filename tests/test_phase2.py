"""Unit and integration tests for SmartStock AI Phase 2."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.clean_data import clean_sales_data
from src.data.generate_dataset import generate_retail_dataset
from src.forecasting.features import (
    build_complete_daily_panel,
    create_forecast_features,
    temporal_train_test_split,
)
from src.forecasting.metrics import evaluate_forecasts
from src.forecasting.models import FEATURE_COLUMNS, predict_baselines, train_and_predict_ml
from src.run_phase1 import run_phase1
from src.run_phase2 import run_phase2


def test_complete_daily_panel_has_no_date_gaps(tmp_path: Path) -> None:
    raw, catalog = generate_retail_dataset(tmp_path, n_skus=10, n_days=40, seed=42)
    clean_df, _ = clean_sales_data(raw, catalog)
    panel = build_complete_daily_panel(clean_df, catalog)

    expected_days = pd.to_datetime(clean_df["date"]).nunique()
    counts_per_sku = panel.groupby("sku_id")["date"].nunique()
    assert (counts_per_sku == expected_days).all()
    assert panel["units_sold"].isna().sum() == 0


def test_feature_engineering_has_no_data_leakage(tmp_path: Path) -> None:
    raw, catalog = generate_retail_dataset(tmp_path, n_skus=6, n_days=90, seed=7)
    clean_df, _ = clean_sales_data(raw, catalog)
    panel = build_complete_daily_panel(clean_df, catalog)

    feat_orig = create_forecast_features(panel)
    cutoff = feat_orig["date"].max() - pd.Timedelta(days=20)

    # Perturb future units_sold massively
    panel_perturbed = panel.copy()
    panel_perturbed.loc[panel_perturbed["date"] >= cutoff, "units_sold"] *= 100.0
    feat_perturbed = create_forecast_features(panel_perturbed)

    orig_past = feat_orig[feat_orig["date"] < cutoff].reset_index(drop=True)
    pert_past = feat_perturbed[feat_perturbed["date"] < cutoff].reset_index(drop=True)

    pd.testing.assert_frame_equal(orig_past[FEATURE_COLUMNS], pert_past[FEATURE_COLUMNS])


def test_forecast_metrics_accuracy_and_zero_guard() -> None:
    y_true = np.array([10.0, 20.0, 30.0])
    y_pred = np.array([12.0, 18.0, 33.0])
    m = evaluate_forecasts(y_true, y_pred)

    assert m["mae"] == pytest.approx((2.0 + 2.0 + 3.0) / 3.0, rel=1e-4)
    assert m["wape_pct"] == pytest.approx(100.0 * 7.0 / 60.0, rel=1e-4)
    assert m["bias_pct"] == pytest.approx(100.0 * 3.0 / 60.0, rel=1e-4)

    zero_m = evaluate_forecasts(np.array([0.0, 0.0]), np.array([0.0, 0.0]))
    assert zero_m["wape_pct"] == 0.0
    assert zero_m["bias_pct"] == 0.0


def test_temporal_split_and_ml_beats_naive(tmp_path: Path) -> None:
    raw, catalog = generate_retail_dataset(tmp_path, n_skus=20, n_days=240, seed=42)
    clean_df, _ = clean_sales_data(raw, catalog)
    panel = build_complete_daily_panel(clean_df, catalog)
    featured = create_forecast_features(panel)
    train_df, test_df = temporal_train_test_split(featured, test_days=60)

    assert train_df["date"].max() < test_df["date"].min()

    test_preds = predict_baselines(test_df)
    ml_preds, _, imp_df = train_and_predict_ml(train_df, test_df, random_state=42)

    assert (ml_preds >= 0.0).all()
    assert len(imp_df) == len(FEATURE_COLUMNS)

    naive_wape = evaluate_forecasts(test_preds["units_sold"], test_preds["pred_seasonal_naive"])["wape_pct"]
    ml_wape = evaluate_forecasts(test_preds["units_sold"], ml_preds)["wape_pct"]
    assert ml_wape < naive_wape


def test_phase2_pipeline_outputs_exist(tmp_path: Path) -> None:
    run_phase1(base_dir=tmp_path)
    run_phase2(base_dir=tmp_path, test_days=60)

    expected = [
        tmp_path / "data" / "processed" / "phase2_model_comparison.csv",
        tmp_path / "data" / "processed" / "phase2_metrics_by_abc.csv",
        tmp_path / "data" / "processed" / "sku_forecast_summary.csv",
        tmp_path / "data" / "processed" / "phase2_test_predictions.csv",
        tmp_path / "data" / "processed" / "phase2_feature_importance.csv",
        tmp_path / "reports" / "figures" / "03_model_comparison_wape.png",
        tmp_path / "reports" / "figures" / "04_actual_vs_forecast_sample.png",
        tmp_path / "reports" / "figures" / "05_feature_importance.png",
    ]
    for path in expected:
        assert path.exists(), f"Missing output file: {path}"
        assert path.stat().st_size > 0, f"Empty output file: {path}"
