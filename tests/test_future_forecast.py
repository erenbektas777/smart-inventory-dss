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
from src.forecasting.metrics import compute_quantile_coverage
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


def test_bias_calibration_and_drift_damping_guardrails(tmp_path: Path) -> None:
    panel, catalog, policies = _build_fixture(tmp_path)
    sku_ids = sorted(policies["sku_id"].astype(str).unique())
    fc_summary = pd.DataFrame(
        {
            "sku_id": sku_ids,
            "wape_ml_pct": [25.0] * len(sku_ids),
            "bias_ml_pct": [-25.0] * len(sku_ids),
            "residual_std_ml": [3.0] * len(sku_ids),
        }
    )
    _, ap = forecast_future_horizon(
        panel, catalog, policies, horizon_days=30, forecast_summary_df=fc_summary
    )
    assert (ap["bias_calibration_factor"] == 1.25).all()


def test_conformal_fan_chart_widens_with_horizon(tmp_path: Path) -> None:
    panel, catalog, policies = _build_fixture(tmp_path)
    sku_ids = sorted(policies["sku_id"].astype(str).unique())
    fc_summary = pd.DataFrame(
        {
            "sku_id": sku_ids,
            "wape_ml_pct": [30.0] * len(sku_ids),
            "bias_ml_pct": [0.0] * len(sku_ids),
            "residual_std_ml": [8.0] * len(sku_ids),
        }
    )
    fut_daily, _ = forecast_future_horizon(
        panel, catalog, policies, horizon_days=30, forecast_summary_df=fc_summary
    )
    fut_daily["band_width"] = fut_daily["pred_q95"] - fut_daily["pred_q50"]
    day1_width = float(fut_daily[fut_daily["date"] == fut_daily["date"].min()]["band_width"].mean())
    day30_width = float(fut_daily[fut_daily["date"] == fut_daily["date"].max()]["band_width"].mean())
    assert day30_width > day1_width


def test_confidence_badges_assign_high_medium_low(tmp_path: Path) -> None:
    panel, catalog, policies = _build_fixture(tmp_path)
    # Pick SKUs with high active_days_ratio so WAPE thresholds drive High / Medium / Low cleanly
    active_ratios = panel.groupby("sku_id")["units_sold"].apply(lambda s: (s > 0).mean())
    active_skus = active_ratios[active_ratios >= 0.75].index.tolist()
    high_sku, med_sku, low_sku = active_skus[0], active_skus[1], active_skus[2]

    sku_ids = sorted(policies["sku_id"].astype(str).unique())
    wape_map = {sid: 50.0 for sid in sku_ids}
    wape_map[high_sku] = 20.0
    wape_map[med_sku] = 70.0
    wape_map[low_sku] = 130.0

    fc_summary = pd.DataFrame(
        {
            "sku_id": sku_ids,
            "wape_ml_pct": [wape_map[s] for s in sku_ids],
            "bias_ml_pct": [0.0] * len(sku_ids),
            "residual_std_ml": [2.0] * len(sku_ids),
        }
    )
    _, ap = forecast_future_horizon(
        panel, catalog, policies, horizon_days=14, forecast_summary_df=fc_summary
    )
    ap_idx = ap.set_index("sku_id")
    assert ap_idx.loc[high_sku, "forecast_confidence"] == "High"
    assert ap_idx.loc[med_sku, "forecast_confidence"] == "Medium"
    assert ap_idx.loc[low_sku, "forecast_confidence"] == "Low"


def test_compute_quantile_coverage_accuracy() -> None:
    y_true = np.array([10.0, 12.0, 15.0, 25.0])
    y_upper = np.array([12.0, 12.0, 18.0, 20.0])
    assert compute_quantile_coverage(y_true, y_upper) == 75.0
