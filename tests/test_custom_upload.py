"""Unit and integration tests for custom CSV upload and live pipeline."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.custom_upload import (
    adapt_uploaded_csv,
    auto_detect_columns,
    read_csv_resilient,
    run_custom_pipeline,
)
from src.validate_external_csv import validate_external_dataset


def test_auto_detect_columns_matches_common_retail_schemas() -> None:
    df = pd.DataFrame(
        {
            "Order_Date": ["2026-01-01"],
            "Product_ID": ["A-10"],
            "Quantity": [5],
            "Selling_Price": [29.99],
            "Category": ["Snacks"],
        }
    )
    detected = auto_detect_columns(df)
    assert detected["date"] == "Order_Date"
    assert detected["sku_id"] == "Product_ID"
    assert detected["units_sold"] == "Quantity"
    assert detected["unit_price"] == "Selling_Price"
    assert detected["category"] == "Category"


def test_adapt_uploaded_csv_aggregates_intraday_and_builds_catalog() -> None:
    raw = pd.DataFrame(
        {
            "tx_date": ["2026-01-01", "2026-01-01", "2026-01-02", "2026-01-02"],
            "item": ["X1", "X1", "X1", "X2"],
            "qty": [3, 4, -1, 10],
            "price": [50.0, 50.0, 50.0, 20.0],
        }
    )
    col_map = {"date": "tx_date", "sku_id": "item", "units_sold": "qty", "unit_price": "price"}
    daily_sales, catalog = adapt_uploaded_csv(raw, col_map=col_map, default_margin=0.40)

    assert len(daily_sales) == 2
    x1_jan1 = daily_sales[(daily_sales["sku_id"] == "X1") & (daily_sales["date"] == "2026-01-01")]
    assert float(x1_jan1["units_sold"].iloc[0]) == 7.0
    assert set(catalog.columns) >= {
        "sku_id",
        "sku_name",
        "category",
        "unit_price",
        "unit_cost",
        "holding_cost_rate",
        "stockout_penalty_rate",
        "lead_time_mean_days",
        "lead_time_std_days",
        "shelf_life_days",
    }
    assert float(catalog[catalog["sku_id"] == "X1"]["unit_cost"].iloc[0]) == pytest.approx(30.0, rel=1e-4)


def test_run_custom_pipeline_end_to_end_short_dataset() -> None:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2026-01-01", periods=90, freq="D")
    rows = []
    for sku, base, price in [("ITEM-1", 25, 40.0), ("ITEM-2", 8, 85.0), ("ITEM-3", 4, 20.0)]:
        for d in dates:
            rows.append(
                {
                    "tx_day": d.strftime("%Y-%m-%d"),
                    "code": sku,
                    "sold": int(rng.poisson(base)),
                    "px": price,
                }
            )
    raw = pd.DataFrame(rows)
    col_map = {"date": "tx_day", "sku_id": "code", "units_sold": "sold", "unit_price": "px"}
    daily_sales, catalog = adapt_uploaded_csv(raw, col_map=col_map)
    res = run_custom_pipeline(daily_sales, catalog, n_simulations=20)

    expected_keys = {
        "abc_xyz",
        "model_comp",
        "test_preds",
        "feat_imp",
        "forecast_summary",
        "policies",
        "sim_results",
        "portfolio_summary",
    }
    assert expected_keys.issubset(res.keys())
    assert len(res["abc_xyz"]) == 3
    assert len(res["portfolio_summary"]) == 2
    assert len(res["model_comp"]) == 5


def test_run_custom_pipeline_rejects_too_short_history() -> None:
    dates = pd.date_range("2026-01-01", periods=20, freq="D")
    raw = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "sku_id": ["SKU-1"] * 20,
            "units_sold": [10] * 20,
            "unit_price": [25.0] * 20,
        }
    )
    col_map = {"date": "date", "sku_id": "sku_id", "units_sold": "units_sold", "unit_price": "unit_price"}
    daily_sales, catalog = adapt_uploaded_csv(raw, col_map=col_map)

    with pytest.raises(ValueError, match="at least 45 calendar days"):
        run_custom_pipeline(daily_sales, catalog)


def test_validate_external_dataset_passes_all_five_checks(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    dates = pd.date_range("2026-01-01", periods=100, freq="D")
    rows = []
    for sku, base, price in [("S-1", 40, 50.0), ("S-2", 15, 30.0), ("S-3", 5, 20.0)]:
        for d in dates:
            rows.append(
                {
                    "InvoiceDate": d.strftime("%Y-%m-%d"),
                    "StockCode": sku,
                    "Quantity": int(rng.poisson(base)),
                    "UnitPrice": price,
                }
            )
    csv_path = tmp_path / "ext.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    report = validate_external_dataset(csv_path, max_skus=10, n_simulations=20)
    assert report["all_passed"] is True
    assert len(report["checks"]) == 5


def test_read_csv_resilient_handles_latin1_and_semicolon_csv() -> None:
    latin1_bytes = b"Order Date,Product Name,Order Quantity,Unit Price\n2026-01-01,Widget \xa8Pro,4,19.50\n"
    df_latin1 = read_csv_resilient(io.BytesIO(latin1_bytes))
    assert len(df_latin1) == 1
    assert list(df_latin1.columns) == ["Order Date", "Product Name", "Order Quantity", "Unit Price"]

    tr_csv = "Tarih;Ürün;Adet;Fiyat\n2026-01-01;Süt;10;25.0\n".encode("cp1254")
    df_tr = read_csv_resilient(io.BytesIO(tr_csv))
    assert len(df_tr) == 1
    assert list(df_tr.columns) == ["Tarih", "Ürün", "Adet", "Fiyat"]
