"""Unit and integration tests for production forward recursive forecasting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.analytics.abc_xyz import compute_abc_xyz
from src.data.clean_data import clean_sales_data
from src.data.custom_upload import adapt_uploaded_csv, run_custom_pipeline
from src.data.generate_dataset import generate_retail_dataset
from src.forecasting.features import build_complete_daily_panel
from src.forecasting.future import forecast_future_horizon
from src.inventory.policy import compute_inventory_policies


def _build_fixture(tmp_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw, catalog = generate_retail_dataset(tmp_path, n_skus=8, n_days=120, seed=42)
    clean_df, _ = clean_sales_data(raw, catalog)
    abc_xyz_df = compute_abc_xyz(clean_df)
    panel = build_complete_daily_panel(clean_df, catalog)
    policies = compute_inventory_policies(panel, catalog, abc_xyz_df)
    return panel, catalog, policies


def test_future_forecast_dates_strictly_after_history(tmp_path: Path) -> None:
    panel, catalog, policies = _build_fixture(tmp_path)
    max_hist = pd.to_datetime(panel["date"]).max()

    future_daily, _ = forecast_future_horizon(panel, catalog, policies, horizon_days=14)
    min_future = pd.to_datetime(future_daily["date"]).min()
    max_future = pd.to_datetime(future_daily["date"]).max()

    assert min_future == max_hist + pd.Timedelta(days=1)
    assert max_future == max_hist + pd.Timedelta(days=14)
    assert len(future_daily) == 8 * 14


def test_future_forecast_quantiles_monotonic_and_non_negative(tmp_path: Path) -> None:
    panel, catalog, policies = _build_fixture(tmp_path)
    future_daily, _ = forecast_future_horizon(panel, catalog, policies, horizon_days=14)

    assert (future_daily["forecast_units"] >= 0.0).all()
    assert (future_daily["pred_q50"] >= 0.0).all()
    assert (future_daily["pred_q90"] >= future_daily["pred_q50"]).all()
    assert (future_daily["pred_q95"] >= future_daily["pred_q90"]).all()


def test_future_action_plan_flags_urgent_low_stock_skus(tmp_path: Path) -> None:
    panel, catalog, policies = _build_fixture(tmp_path)
    low_sku = str(policies["sku_id"].iloc[0])
    high_sku = str(policies["sku_id"].iloc[1])
    high_rop = float(policies.loc[policies["sku_id"] == high_sku, "smart_rop"].iloc[0])

    stock_map = {low_sku: 0.0, high_sku: high_rop * 2.0 + 50.0}
    _, action_plan = forecast_future_horizon(
        panel, catalog, policies, horizon_days=14, current_stock_map=stock_map
    )
    ap = action_plan.set_index("sku_id")

    assert ap.loc[low_sku, "order_priority"] == "URGENT"
    assert ap.loc[low_sku, "recommended_order_qty"] > 0
    assert ap.loc[high_sku, "order_priority"] == "Healthy"
    assert ap.loc[high_sku, "recommended_order_qty"] == 0


def test_custom_pipeline_returns_future_forecast_and_action_plan() -> None:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2026-01-01", periods=90, freq="D")
    rows = []
    for sku, base, price, stock in [("ITEM-1", 20, 40.0, 5.0), ("ITEM-2", 6, 80.0, 500.0)]:
        for d in dates:
            rows.append(
                {
                    "date": d.strftime("%Y-%m-%d"),
                    "sku_id": sku,
                    "units_sold": int(rng.poisson(base)),
                    "unit_price": price,
                    "current_stock": stock,
                }
            )
    raw = pd.DataFrame(rows)
    col_map = {
        "date": "date",
        "sku_id": "sku_id",
        "units_sold": "units_sold",
        "unit_price": "unit_price",
        "current_stock": "current_stock",
    }
    daily_sales, catalog = adapt_uploaded_csv(raw, col_map=col_map)
    res = run_custom_pipeline(daily_sales, catalog, n_simulations=20)

    assert "future_daily" in res and "future_action_plan" in res
    assert len(res["future_daily"]) == 2 * 30
    ap = res["future_action_plan"].set_index("sku_id")
    assert float(ap.loc["ITEM-1", "current_stock"]) == 5.0
    assert ap.loc["ITEM-1", "order_priority"] == "URGENT"
    assert ap.loc["ITEM-2", "order_priority"] == "Healthy"
