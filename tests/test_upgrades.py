"""Unit tests for Quantile Forecasting, Auto-Champion, MILP Optimizer, and Non-Inventory Filter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.clean_data import clean_sales_data
from src.data.custom_upload import adapt_uploaded_csv
from src.data.generate_dataset import generate_retail_dataset
from src.forecasting.features import (
    build_complete_daily_panel,
    create_forecast_features,
    temporal_train_test_split,
)
from src.forecasting.models import (
    predict_baselines,
    select_auto_champion_per_sku,
    train_and_predict_ml,
    train_quantile_forecasts,
)
from src.inventory.budget_optimizer import optimize_budget_constrained_orders


def test_non_inventory_filter_removes_service_and_postage_rows() -> None:
    raw = pd.DataFrame(
        {
            "InvoiceDate": ["2026-01-01", "2026-01-01", "2026-01-01", "2026-01-02"],
            "StockCode": ["M", "DOT", "22423", "85123A"],
            "Description": ["Manual", "DOTCOM POSTAGE", "REGENCY CAKESTAND", "WHITE T-LIGHT HOLDER"],
            "Quantity": [1, 1, 10, 12],
            "UnitPrice": [500.0, 200.0, 12.75, 2.55],
        }
    )
    col_map = {
        "date": "InvoiceDate",
        "sku_id": "StockCode",
        "units_sold": "Quantity",
        "unit_price": "UnitPrice",
        "sku_name": "Description",
    }
    daily_sales, catalog = adapt_uploaded_csv(raw, col_map=col_map, exclude_non_inventory=True)
    assert set(catalog["sku_id"]) == {"22423", "85123A"}
    assert "M" not in set(daily_sales["sku_id"])
    assert "DOT" not in set(daily_sales["sku_id"])


def test_quantile_forecasts_are_monotonic_and_non_negative(tmp_path: Path) -> None:
    raw, catalog = generate_retail_dataset(tmp_path, n_skus=8, n_days=120, seed=42)
    clean_df, _ = clean_sales_data(raw, catalog)
    panel = build_complete_daily_panel(clean_df, catalog)
    featured = create_forecast_features(panel)
    train_df, test_df = temporal_train_test_split(featured, test_days=30)

    q_df = train_quantile_forecasts(train_df, test_df, random_state=42)
    assert list(q_df.columns) == ["pred_q50", "pred_q90", "pred_q95"]
    assert (q_df["pred_q50"] >= 0.0).all()
    assert (q_df["pred_q90"] >= q_df["pred_q50"]).all()
    assert (q_df["pred_q95"] >= q_df["pred_q90"]).all()


def test_auto_champion_selects_per_sku_without_leakage(tmp_path: Path) -> None:
    raw, catalog = generate_retail_dataset(tmp_path, n_skus=8, n_days=150, seed=7)
    clean_df, _ = clean_sales_data(raw, catalog)
    panel = build_complete_daily_panel(clean_df, catalog)
    featured = create_forecast_features(panel)
    train_df, test_df = temporal_train_test_split(featured, test_days=30)

    test_preds = predict_baselines(test_df)
    ml_preds, _, _ = train_and_predict_ml(train_df, test_df, random_state=42)
    test_preds["pred_ml"] = ml_preds

    updated_test, champions = select_auto_champion_per_sku(train_df, test_preds, val_days=25, random_state=42)
    assert len(champions) == 8
    assert "pred_champion" in updated_test.columns
    assert "champion_model" in updated_test.columns
    assert (updated_test["pred_champion"] >= 0.0).all()


def test_milp_budget_optimizer_respects_budget_and_moq() -> None:
    policies_df = pd.read_csv(
        Path(__file__).resolve().parent.parent / "data" / "processed" / "phase3_inventory_policies.csv"
    )
    res = optimize_budget_constrained_orders(policies_df, budget_ratio=0.70, default_moq=12)

    assert res["status"] == "optimal"
    assert res["allocated_budget"] <= res["budget_limit"] + 1e-2
    assert res["skus_ordered"] > 0
    assert res["skus_deferred"] > 0

    alloc = res["allocation_df"]
    ordered = alloc[alloc["optimized_qty"] > 0]
    assert (ordered["optimized_qty"] >= ordered["moq_units"]).all()
