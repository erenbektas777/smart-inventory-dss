"""End-to-end runner for SmartStock AI Phase 3 (Inventory Optimization & Simulation)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.forecasting.features import build_complete_daily_panel
from src.forecasting.future import forecast_future_horizon
from src.inventory.policy import compute_inventory_policies
from src.inventory.simulator import run_portfolio_simulation, simulate_sku_policy
from src.inventory.visualize_phase3 import (
    plot_inventory_trajectory,
    plot_policy_cost_comparison,
)


def run_phase3(
    base_dir: Path | None = None,
    n_simulations: int = 200,
    test_days: int = 60,
) -> dict:
    """Execute Phase 3 inventory optimization and Monte Carlo simulation."""
    root = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent.parent
    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed"
    figures_dir = root / "reports" / "figures"

    processed_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Phase 1 & Phase 2 outputs
    clean_sales = pd.read_csv(processed_dir / "clean_sales.csv")
    sku_catalog = pd.read_csv(raw_dir / "sku_catalog.csv")
    abc_xyz_df = pd.read_csv(processed_dir / "abc_xyz_results.csv")
    test_preds_df = pd.read_csv(processed_dir / "phase2_test_predictions.csv")
    forecast_summary_df = pd.read_csv(processed_dir / "sku_forecast_summary.csv")

    # 2. Slice complete daily panel strictly before test window (zero leakage)
    panel_df = build_complete_daily_panel(clean_sales, sku_catalog)
    cutoff_date = pd.to_datetime(test_preds_df["date"]).min()
    train_panel = panel_df[panel_df["date"] < cutoff_date].copy()

    # 3. Compute Static Baseline and SmartStock AI (s, S) policies
    policies_df = compute_inventory_policies(train_panel, sku_catalog, abc_xyz_df)
    policies_df.to_csv(processed_dir / "phase3_inventory_policies.csv", index=False)

    # 4. Run Common-Random-Numbers Monte Carlo simulation across all 50 SKUs
    sku_sim_df, portfolio_summary_df = run_portfolio_simulation(
        policies_df=policies_df,
        test_preds_df=test_preds_df,
        n_simulations=n_simulations,
        fixed_order_cost=150.0,
        seed=42,
    )
    sku_sim_df.to_csv(processed_dir / "phase3_simulation_results.csv", index=False)
    portfolio_summary_df.to_csv(processed_dir / "phase3_portfolio_summary.csv", index=False)

    # 4b. Production forward forecast (next 30 days beyond max history date)
    future_daily_df, future_action_plan_df = forecast_future_horizon(
        panel_df=panel_df,
        sku_catalog=sku_catalog,
        policies_df=policies_df,
        horizon_days=30,
        promo_plan_flag=0,
        forecast_summary_df=forecast_summary_df,
        test_preds_df=test_preds_df,
    )
    future_daily_df.to_csv(processed_dir / "phase4_future_forecast_daily.csv", index=False)
    future_action_plan_df.to_csv(processed_dir / "phase4_future_action_plan.csv", index=False)

    # 5. Select top-saving AZ/A SKU for trajectory visualization
    az_candidates = sku_sim_df[sku_sim_df["abc_xyz_class"].isin(["AZ", "AY", "AX"])]
    target_pool = az_candidates if len(az_candidates) > 0 else sku_sim_df
    sample_row_sim = target_pool.sort_values("cost_savings", ascending=False).iloc[0]
    sample_sku_id = str(sample_row_sim["sku_id"])

    policy_row = policies_df[policies_df["sku_id"] == sample_sku_id].iloc[0]
    sku_demand = (
        test_preds_df[test_preds_df["sku_id"] == sample_sku_id]
        .sort_values("date")["units_sold"]
        .to_numpy(dtype=float)
    )

    static_traj_res = simulate_sku_policy(
        demand_series=sku_demand,
        lead_time_mean=float(policy_row["lead_time_mean_days"]),
        lead_time_std=float(policy_row["lead_time_std_days"]),
        rop=float(policy_row["static_rop"]),
        order_up_to=float(policy_row["static_order_up_to"]),
        unit_price=float(policy_row["unit_price"]),
        unit_cost=float(policy_row["unit_cost"]),
        holding_cost_rate=float(policy_row["holding_cost_rate"]),
        stockout_penalty_rate=float(policy_row["stockout_penalty_rate"]),
        fixed_order_cost=150.0,
        n_simulations=n_simulations,
        seed=99,
        return_sample_trajectory=True,
    )
    smart_traj_res = simulate_sku_policy(
        demand_series=sku_demand,
        lead_time_mean=float(policy_row["lead_time_mean_days"]),
        lead_time_std=float(policy_row["lead_time_std_days"]),
        rop=float(policy_row["smart_rop"]),
        order_up_to=float(policy_row["smart_order_up_to"]),
        unit_price=float(policy_row["unit_price"]),
        unit_cost=float(policy_row["unit_cost"]),
        holding_cost_rate=float(policy_row["holding_cost_rate"]),
        stockout_penalty_rate=float(policy_row["stockout_penalty_rate"]),
        fixed_order_cost=150.0,
        n_simulations=n_simulations,
        seed=99,
        return_sample_trajectory=True,
    )

    cost_chart = figures_dir / "06_policy_cost_comparison.png"
    traj_chart = figures_dir / "07_inventory_trajectory_sample.png"
    plot_policy_cost_comparison(portfolio_summary_df, cost_chart)
    plot_inventory_trajectory(
        sku_meta={
            "sku_id": sample_sku_id,
            "sku_name": policy_row["sku_name"],
            "abc_xyz_class": policy_row["abc_xyz_class"],
        },
        static_traj=static_traj_res["sample_trajectory"],
        smart_traj=smart_traj_res["sample_trajectory"],
        static_rop=float(policy_row["static_rop"]),
        smart_rop=float(policy_row["smart_rop"]),
        output_path=traj_chart,
    )

    return {
        "policies_df": policies_df,
        "sku_sim_df": sku_sim_df,
        "portfolio_summary_df": portfolio_summary_df,
        "sample_sku_id": sample_sku_id,
        "cost_chart": cost_chart,
        "traj_chart": traj_chart,
    }


def main() -> None:
    """CLI entry point for Phase 3."""
    res = run_phase3()
    print("=== SmartStock AI — Phase 3 Summary (200 Monte Carlo Runs / SKU) ===")
    print("\n1. Portfolio Cost & Service Level Comparison (60-Day Horizon):")
    print(res["portfolio_summary_df"].to_string(index=False))

    print("\n2. Top 5 SKUs by Cost Savings:")
    top5 = res["sku_sim_df"].sort_values("cost_savings", ascending=False).head(5)[
        ["sku_id", "sku_name", "abc_xyz_class", "static_total_cost", "smart_total_cost", "cost_savings", "smart_fill_rate_pct"]
    ]
    print(top5.to_string(index=False))


if __name__ == "__main__":
    main()
