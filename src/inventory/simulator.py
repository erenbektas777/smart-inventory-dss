"""Stochastic Monte Carlo inventory simulator with Common Random Numbers."""

from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_sku_policy(
    demand_series: np.ndarray,
    lead_time_mean: float,
    lead_time_std: float,
    rop: float,
    order_up_to: float,
    unit_price: float,
    unit_cost: float,
    holding_cost_rate: float,
    stockout_penalty_rate: float,
    fixed_order_cost: float = 150.0,
    n_simulations: int = 200,
    seed: int = 42,
    return_sample_trajectory: bool = False,
) -> dict:
    """Run Monte Carlo simulations of an (s, S) inventory policy for one SKU."""
    rng = np.random.default_rng(seed)
    base_demand = np.asarray(demand_series, dtype=float)
    horizon = len(base_demand)

    daily_holding_cost_per_unit = unit_cost * (holding_cost_rate / 365.0)
    unit_stockout_cost = (unit_price - unit_cost) + unit_price * stockout_penalty_rate

    holding_costs = np.zeros(n_simulations)
    stockout_costs = np.zeros(n_simulations)
    ordering_costs = np.zeros(n_simulations)
    fill_rates = np.zeros(n_simulations)
    stockout_day_rates = np.zeros(n_simulations)
    avg_on_hands = np.zeros(n_simulations)
    orders_counts = np.zeros(n_simulations)

    sample_trajectory: dict | None = None

    for sim_idx in range(n_simulations):
        on_hand = float(order_up_to)
        pipeline: dict[int, float] = {}

        shocks = rng.normal(1.0, 0.10, size=horizon).clip(0.5, 1.8)
        realized_demand = base_demand * shocks

        sim_holding = 0.0
        sim_stockout = 0.0
        sim_ordering = 0.0
        total_demand = 0.0
        total_sold = 0.0
        stockout_days = 0
        on_hand_sum = 0.0
        orders_placed = 0

        traj_on_hand: list[float] = []
        traj_unmet: list[float] = []

        for t in range(horizon):
            # 1. Receive arriving orders
            on_hand += pipeline.pop(t, 0.0)

            # 2. Serve daily demand
            d_t = float(realized_demand[t])
            sold = min(on_hand, d_t)
            unmet = max(0.0, d_t - on_hand)
            on_hand -= sold

            total_demand += d_t
            total_sold += sold
            if unmet > 1e-9:
                stockout_days += 1

            # 3. Record daily holding and stockout costs
            sim_holding += on_hand * daily_holding_cost_per_unit
            sim_stockout += unmet * unit_stockout_cost
            on_hand_sum += on_hand

            # 4. Check (s, S) reorder trigger
            inv_pos = on_hand + sum(pipeline.values())
            if inv_pos <= rop:
                order_qty = max(1.0, float(round(order_up_to - inv_pos)))
                lt = max(1, int(round(float(rng.normal(lead_time_mean, lead_time_std)))))
                arrival_day = t + lt
                pipeline[arrival_day] = pipeline.get(arrival_day, 0.0) + order_qty
                sim_ordering += fixed_order_cost
                orders_placed += 1

            if return_sample_trajectory and sim_idx == 0:
                traj_on_hand.append(round(on_hand, 2))
                traj_unmet.append(round(unmet, 2))

        if return_sample_trajectory and sim_idx == 0:
            sample_trajectory = {
                "day": list(range(1, horizon + 1)),
                "on_hand": traj_on_hand,
                "demand": [round(float(x), 2) for x in realized_demand],
                "unmet": traj_unmet,
            }

        holding_costs[sim_idx] = sim_holding
        stockout_costs[sim_idx] = sim_stockout
        ordering_costs[sim_idx] = sim_ordering
        fill_rates[sim_idx] = 100.0 if total_demand == 0.0 else 100.0 * total_sold / total_demand
        stockout_day_rates[sim_idx] = 100.0 * stockout_days / horizon if horizon > 0 else 0.0
        avg_on_hands[sim_idx] = on_hand_sum / horizon if horizon > 0 else 0.0
        orders_counts[sim_idx] = float(orders_placed)

    mean_holding = float(np.mean(holding_costs))
    mean_stockout = float(np.mean(stockout_costs))
    mean_ordering = float(np.mean(ordering_costs))

    result: dict = {
        "total_cost": round(mean_holding + mean_stockout + mean_ordering, 2),
        "holding_cost": round(mean_holding, 2),
        "stockout_cost": round(mean_stockout, 2),
        "ordering_cost": round(mean_ordering, 2),
        "fill_rate_pct": round(float(np.mean(fill_rates)), 2),
        "stockout_day_rate_pct": round(float(np.mean(stockout_day_rates)), 2),
        "avg_on_hand_units": round(float(np.mean(avg_on_hands)), 2),
        "avg_orders_placed": round(float(np.mean(orders_counts)), 2),
    }
    if return_sample_trajectory:
        result["sample_trajectory"] = sample_trajectory
    return result


def run_portfolio_simulation(
    policies_df: pd.DataFrame,
    test_preds_df: pd.DataFrame,
    n_simulations: int = 200,
    fixed_order_cost: float = 150.0,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare Static Baseline vs SmartStock AI across the full SKU portfolio."""
    sku_rows: list[dict] = []

    for idx, row in policies_df.iterrows():
        sku_id = str(row["sku_id"])
        sku_demand = (
            test_preds_df[test_preds_df["sku_id"] == sku_id]
            .sort_values("date")["units_sold"]
            .to_numpy(dtype=float)
        )
        sku_seed = seed + int(idx)

        static_res = simulate_sku_policy(
            demand_series=sku_demand,
            lead_time_mean=float(row["lead_time_mean_days"]),
            lead_time_std=float(row["lead_time_std_days"]),
            rop=float(row["static_rop"]),
            order_up_to=float(row["static_order_up_to"]),
            unit_price=float(row["unit_price"]),
            unit_cost=float(row["unit_cost"]),
            holding_cost_rate=float(row["holding_cost_rate"]),
            stockout_penalty_rate=float(row["stockout_penalty_rate"]),
            fixed_order_cost=fixed_order_cost,
            n_simulations=n_simulations,
            seed=sku_seed,
        )
        smart_res = simulate_sku_policy(
            demand_series=sku_demand,
            lead_time_mean=float(row["lead_time_mean_days"]),
            lead_time_std=float(row["lead_time_std_days"]),
            rop=float(row["smart_rop"]),
            order_up_to=float(row["smart_order_up_to"]),
            unit_price=float(row["unit_price"]),
            unit_cost=float(row["unit_cost"]),
            holding_cost_rate=float(row["holding_cost_rate"]),
            stockout_penalty_rate=float(row["stockout_penalty_rate"]),
            fixed_order_cost=fixed_order_cost,
            n_simulations=n_simulations,
            seed=sku_seed,
        )

        cost_savings = round(static_res["total_cost"] - smart_res["total_cost"], 2)
        sku_rows.append(
            {
                "sku_id": sku_id,
                "sku_name": row["sku_name"],
                "category": row["category"],
                "abc_xyz_class": row["abc_xyz_class"],
                "static_total_cost": static_res["total_cost"],
                "static_holding_cost": static_res["holding_cost"],
                "static_stockout_cost": static_res["stockout_cost"],
                "static_ordering_cost": static_res["ordering_cost"],
                "static_fill_rate_pct": static_res["fill_rate_pct"],
                "static_stockout_day_rate_pct": static_res["stockout_day_rate_pct"],
                "static_avg_on_hand": static_res["avg_on_hand_units"],
                "smart_total_cost": smart_res["total_cost"],
                "smart_holding_cost": smart_res["holding_cost"],
                "smart_stockout_cost": smart_res["stockout_cost"],
                "smart_ordering_cost": smart_res["ordering_cost"],
                "smart_fill_rate_pct": smart_res["fill_rate_pct"],
                "smart_stockout_day_rate_pct": smart_res["stockout_day_rate_pct"],
                "smart_avg_on_hand": smart_res["avg_on_hand_units"],
                "cost_savings": cost_savings,
            }
        )

    sku_sim_df = pd.DataFrame(sku_rows)

    static_total = float(sku_sim_df["static_total_cost"].sum())
    smart_total = float(sku_sim_df["smart_total_cost"].sum())
    savings_total = static_total - smart_total
    savings_pct = (100.0 * savings_total / static_total) if static_total > 0 else 0.0

    portfolio_summary_df = pd.DataFrame(
        [
            {
                "policy": "Static Baseline",
                "total_cost": round(static_total, 2),
                "holding_cost": round(float(sku_sim_df["static_holding_cost"].sum()), 2),
                "stockout_cost": round(float(sku_sim_df["static_stockout_cost"].sum()), 2),
                "ordering_cost": round(float(sku_sim_df["static_ordering_cost"].sum()), 2),
                "avg_fill_rate_pct": round(float(sku_sim_df["static_fill_rate_pct"].mean()), 2),
                "avg_stockout_day_rate_pct": round(float(sku_sim_df["static_stockout_day_rate_pct"].mean()), 2),
                "avg_on_hand_units": round(float(sku_sim_df["static_avg_on_hand"].mean()), 2),
                "cost_savings": 0.0,
                "cost_reduction_pct": 0.0,
            },
            {
                "policy": "SmartStock AI",
                "total_cost": round(smart_total, 2),
                "holding_cost": round(float(sku_sim_df["smart_holding_cost"].sum()), 2),
                "stockout_cost": round(float(sku_sim_df["smart_stockout_cost"].sum()), 2),
                "ordering_cost": round(float(sku_sim_df["smart_ordering_cost"].sum()), 2),
                "avg_fill_rate_pct": round(float(sku_sim_df["smart_fill_rate_pct"].mean()), 2),
                "avg_stockout_day_rate_pct": round(float(sku_sim_df["smart_stockout_day_rate_pct"].mean()), 2),
                "avg_on_hand_units": round(float(sku_sim_df["smart_avg_on_hand"].mean()), 2),
                "cost_savings": round(savings_total, 2),
                "cost_reduction_pct": round(savings_pct, 2),
            },
        ]
    )
    return sku_sim_df, portfolio_summary_df
