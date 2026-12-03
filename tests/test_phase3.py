"""Unit and integration tests for SmartStock AI Phase 3."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.clean_data import clean_sales_data
from src.data.generate_dataset import generate_retail_dataset
from src.forecasting.features import build_complete_daily_panel
from src.inventory.policy import (
    SERVICE_LEVEL_MAP,
    calculate_safety_stock,
    compute_inventory_policies,
)
from src.inventory.simulator import run_portfolio_simulation, simulate_sku_policy
from src.analytics.abc_xyz import compute_abc_xyz
from src.run_phase1 import run_phase1
from src.run_phase2 import run_phase2
from src.run_phase3 import run_phase3


def test_safety_stock_monotonicity() -> None:
    ss_base = calculate_safety_stock(20.0, 5.0, 3.0, 0.5, 0.90)
    ss_higher_sl = calculate_safety_stock(20.0, 5.0, 3.0, 0.5, 0.98)
    ss_higher_std = calculate_safety_stock(20.0, 12.0, 3.0, 0.5, 0.90)
    ss_higher_lt_std = calculate_safety_stock(20.0, 5.0, 3.0, 1.5, 0.90)

    assert ss_higher_sl > ss_base
    assert ss_higher_std > ss_base
    assert ss_higher_lt_std > ss_base


def test_abc_xyz_service_level_mapping() -> None:
    expected_keys = {f"{a}{x}" for a in ("A", "B", "C") for x in ("X", "Y", "Z")}
    assert set(SERVICE_LEVEL_MAP.keys()) == expected_keys
    assert SERVICE_LEVEL_MAP["AX"] > SERVICE_LEVEL_MAP["CZ"]


def test_simulator_zero_demand_edge_case() -> None:
    res = simulate_sku_policy(
        demand_series=np.zeros(30),
        lead_time_mean=2.0,
        lead_time_std=0.5,
        rop=5.0,
        order_up_to=10.0,
        unit_price=50.0,
        unit_cost=30.0,
        holding_cost_rate=0.20,
        stockout_penalty_rate=0.35,
        n_simulations=10,
        seed=42,
    )
    assert res["fill_rate_pct"] == 100.0
    assert res["stockout_cost"] == 0.0


def test_smartstock_beats_static_baseline_in_simulation(tmp_path: Path) -> None:
    raw, catalog = generate_retail_dataset(tmp_path, n_skus=15, n_days=180, seed=42)
    clean_df, _ = clean_sales_data(raw, catalog)
    abc_xyz_df = compute_abc_xyz(clean_df)
    panel = build_complete_daily_panel(clean_df, catalog)

    cutoff = panel["date"].max() - pd.Timedelta(days=59)
    train_panel = panel[panel["date"] < cutoff].copy()
    test_panel = panel[panel["date"] >= cutoff].copy()

    policies = compute_inventory_policies(train_panel, catalog, abc_xyz_df)
    _, summary = run_portfolio_simulation(policies, test_panel, n_simulations=40, seed=42)

    static_cost = float(summary[summary["policy"] == "Static Baseline"]["total_cost"].iloc[0])
    smart_cost = float(summary[summary["policy"] == "SmartStock AI"]["total_cost"].iloc[0])
    assert smart_cost < static_cost


def test_phase3_pipeline_outputs_exist(tmp_path: Path) -> None:
    run_phase1(base_dir=tmp_path)
    run_phase2(base_dir=tmp_path, test_days=60)
    run_phase3(base_dir=tmp_path, n_simulations=30, test_days=60)

    expected = [
        tmp_path / "data" / "processed" / "phase3_inventory_policies.csv",
        tmp_path / "data" / "processed" / "phase3_simulation_results.csv",
        tmp_path / "data" / "processed" / "phase3_portfolio_summary.csv",
        tmp_path / "reports" / "figures" / "06_policy_cost_comparison.png",
        tmp_path / "reports" / "figures" / "07_inventory_trajectory_sample.png",
    ]
    for path in expected:
        assert path.exists(), f"Missing output file: {path}"
        assert path.stat().st_size > 0, f"Empty output file: {path}"
