"""Unit and integration tests for SmartStock AI Phase 1."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.analytics.abc_xyz import compute_abc_xyz
from src.data.clean_data import clean_sales_data
from src.data.generate_dataset import generate_retail_dataset
from src.data.warehouse import get_category_kpis, load_to_sqlite
from src.run_phase1 import run_phase1


def test_dataset_generation_reproducible_and_has_dirty_data(tmp_path: Path) -> None:
    raw1, cat1 = generate_retail_dataset(tmp_path / "run1", n_skus=50, n_days=60, seed=42)
    raw2, cat2 = generate_retail_dataset(tmp_path / "run2", n_skus=50, n_days=60, seed=42)

    assert len(cat1) == 50
    pd.testing.assert_frame_equal(raw1, raw2)
    pd.testing.assert_frame_equal(cat1, cat2)

    assert raw1["units_sold"].isna().sum() > 0
    assert (raw1["units_sold"] < 0).sum() > 0
    assert raw1.duplicated(subset=["date", "sku_id"]).sum() > 0


def test_clean_sales_data_fixes_all_defects(tmp_path: Path) -> None:
    raw, catalog = generate_retail_dataset(tmp_path, n_skus=50, n_days=90, seed=42)
    clean_df, report = clean_sales_data(raw, catalog)

    assert clean_df["units_sold"].isna().sum() == 0
    assert (clean_df["units_sold"] < 0).sum() == 0
    assert clean_df.duplicated(subset=["date", "sku_id"]).sum() == 0
    assert report["duplicates_removed"] > 0
    assert report["returns_removed"] > 0
    assert report["missing_units_filled"] > 0
    assert report["clean_rows"] > 0


def test_sqlite_warehouse_matches_pandas(tmp_path: Path) -> None:
    raw, catalog = generate_retail_dataset(tmp_path, n_skus=20, n_days=30, seed=7)
    clean_df, _ = clean_sales_data(raw, catalog)

    db_path = tmp_path / "test.db"
    load_to_sqlite(clean_df, catalog, db_path)
    kpis = get_category_kpis(db_path)

    assert len(kpis) > 0
    assert kpis["total_revenue"].sum() == pytest.approx(clean_df["revenue"].sum(), rel=1e-4)


def test_abc_xyz_classification_and_edge_cases() -> None:
    # Edge case 1: Single dominant SKU (>80% revenue) still gets A, zero-demand SKU gets Z
    df = pd.DataFrame(
        [
            {"date": "2026-01-01", "sku_id": "SKU-A", "sku_name": "Top", "category": "Cat", "units_sold": 100.0, "revenue": 900.0},
            {"date": "2026-01-02", "sku_id": "SKU-A", "sku_name": "Top", "category": "Cat", "units_sold": 100.0, "revenue": 900.0},
            {"date": "2026-01-01", "sku_id": "SKU-B", "sku_name": "Mid", "category": "Cat", "units_sold": 10.0, "revenue": 100.0},
            {"date": "2026-01-02", "sku_id": "SKU-B", "sku_name": "Mid", "category": "Cat", "units_sold": 30.0, "revenue": 100.0},
            {"date": "2026-01-01", "sku_id": "SKU-Z", "sku_name": "Zero", "category": "Cat", "units_sold": 0.0, "revenue": 0.0},
            {"date": "2026-01-02", "sku_id": "SKU-Z", "sku_name": "Zero", "category": "Cat", "units_sold": 0.0, "revenue": 0.0},
        ]
    )
    res = compute_abc_xyz(df).set_index("sku_id")

    assert res.loc["SKU-A", "abc_class"] == "A"
    assert res.loc["SKU-A", "xyz_class"] == "X"
    assert res.loc["SKU-B", "abc_class"] == "B"
    assert res.loc["SKU-Z", "xyz_class"] == "Z"
    assert res.loc["SKU-Z", "cv"] == float("inf")


def test_phase1_pipeline_outputs_exist(tmp_path: Path) -> None:
    results = run_phase1(base_dir=tmp_path)

    expected_files = [
        tmp_path / "data" / "raw" / "raw_sales.csv",
        tmp_path / "data" / "raw" / "sku_catalog.csv",
        tmp_path / "data" / "processed" / "clean_sales.csv",
        tmp_path / "data" / "processed" / "cleaning_report.json",
        tmp_path / "data" / "processed" / "smartstock.db",
        tmp_path / "data" / "processed" / "abc_xyz_results.csv",
        tmp_path / "reports" / "figures" / "01_abc_pareto_curve.png",
        tmp_path / "reports" / "figures" / "02_abc_xyz_heatmap.png",
    ]
    for path in expected_files:
        assert path.exists(), f"Missing output file: {path}"
        assert path.stat().st_size > 0, f"Empty output file: {path}"

    populated_cells = (results["matrix_df"]["sku_count"] > 0).sum()
    assert populated_cells >= 6
