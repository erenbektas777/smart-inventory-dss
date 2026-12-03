"""Mixed-Integer Linear Programming (MILP) Budget & MOQ Replenishment Optimizer."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

ABC_PRIORITY_MULTIPLIER: dict[str, float] = {
    "A": 1.50,
    "B": 1.15,
    "C": 1.00,
}


def optimize_budget_constrained_orders(
    policies_df: pd.DataFrame,
    budget_ratio: float = 0.75,
    default_moq: int = 12,
) -> dict:
    """Solve a MILP to maximize protected stockout value under budget and MOQ constraints."""
    df = policies_df.copy().reset_index(drop=True)
    n = len(df)

    unit_costs = np.maximum(0.01, df["unit_cost"].to_numpy(dtype=float))
    unit_prices = np.maximum(unit_costs, df["unit_price"].to_numpy(dtype=float))
    penalty_rates = df["stockout_penalty_rate"].to_numpy(dtype=float)
    abc_mults = np.array([ABC_PRIORITY_MULTIPLIER.get(str(c), 1.0) for c in df["abc_class"]], dtype=float)

    # Priority economic value protected per unit ordered
    unit_values = ((unit_prices - unit_costs) + unit_prices * penalty_rates) * abc_mults

    raw_targets = np.maximum(0.0, np.round(df["smart_order_up_to"] - df["smart_rop"])).astype(int)
    active_mask = (df["train_mean_demand"].to_numpy(dtype=float) > 0) & (raw_targets > 0)

    moq_arr = np.where(active_mask, int(max(1, default_moq)), 0)
    upper_arr = np.where(active_mask, np.maximum(raw_targets, moq_arr), 0)

    unconstrained_budget = float(np.sum(unit_costs * upper_arr))
    budget_limit = unconstrained_budget * float(budget_ratio)

    if n == 0 or unconstrained_budget <= 0.0:
        empty_alloc = pd.DataFrame(
            columns=[
                "sku_id",
                "sku_name",
                "abc_xyz_class",
                "unit_cost",
                "moq_units",
                "unconstrained_qty",
                "optimized_qty",
                "unconstrained_spend",
                "optimized_spend",
                "fill_pct",
                "action",
            ]
        )
        return {
            "status": "empty",
            "unconstrained_budget": 0.0,
            "budget_limit": 0.0,
            "allocated_budget": 0.0,
            "budget_utilization_pct": 0.0,
            "total_protected_value": 0.0,
            "skus_ordered": 0,
            "skus_deferred": 0,
            "allocation_df": empty_alloc,
        }

    # Decision variables: [x_0..x_{n-1}, y_0..y_{n-1}]
    c_obj = np.concatenate([-unit_values, np.zeros(n, dtype=float)])
    integrality = np.ones(2 * n, dtype=int)
    lb = np.zeros(2 * n, dtype=float)
    ub = np.concatenate([upper_arr.astype(float), np.ones(n, dtype=float)])
    bounds = Bounds(lb=lb, ub=ub)

    # Constraints matrix A:
    # Row 0: sum(unit_costs * x_i) <= budget_limit
    # Rows 1..n: x_i - U_i * y_i <= 0
    # Rows n+1..2n: moq_i * y_i - x_i <= 0
    n_rows = 1 + 2 * n
    a_mat = np.zeros((n_rows, 2 * n), dtype=float)
    a_mat[0, :n] = unit_costs

    for i in range(n):
        a_mat[1 + i, i] = 1.0
        a_mat[1 + i, n + i] = -float(upper_arr[i])
        a_mat[1 + n + i, i] = -1.0
        a_mat[1 + n + i, n + i] = float(moq_arr[i])

    ub_vec = np.zeros(n_rows, dtype=float)
    ub_vec[0] = budget_limit
    lb_vec = np.full(n_rows, -np.inf, dtype=float)
    constraints = LinearConstraint(a_mat, lb=lb_vec, ub=ub_vec)

    sol = milp(c=c_obj, integrality=integrality, bounds=bounds, constraints=constraints)

    if sol.success and sol.x is not None:
        opt_qty = np.rint(sol.x[:n]).astype(int)
        status = "optimal"
    else:
        opt_qty = np.zeros(n, dtype=int)
        status = "infeasible_or_fallback"

    unconstrained_spend = np.round(unit_costs * upper_arr, 2)
    optimized_spend = np.round(unit_costs * opt_qty, 2)
    fill_pct = np.where(upper_arr > 0, np.round(100.0 * opt_qty / upper_arr, 1), 0.0)

    actions: list[str] = []
    for o_q, u_q in zip(opt_qty, upper_arr):
        if o_q <= 0:
            actions.append("Deferred")
        elif o_q >= u_q:
            actions.append("Full Order")
        else:
            actions.append("Partial Order")

    allocation_df = pd.DataFrame(
        {
            "sku_id": df["sku_id"],
            "sku_name": df["sku_name"],
            "abc_xyz_class": df["abc_xyz_class"],
            "unit_cost": np.round(unit_costs, 2),
            "moq_units": moq_arr,
            "unconstrained_qty": upper_arr,
            "optimized_qty": opt_qty,
            "unconstrained_spend": unconstrained_spend,
            "optimized_spend": optimized_spend,
            "fill_pct": fill_pct,
            "action": actions,
        }
    ).sort_values(["optimized_spend", "unconstrained_spend"], ascending=False).reset_index(drop=True)

    allocated_budget = float(optimized_spend.sum())
    budget_util = (100.0 * allocated_budget / budget_limit) if budget_limit > 0 else 0.0
    protected_value = float(np.sum(unit_values * opt_qty))

    return {
        "status": status,
        "unconstrained_budget": round(unconstrained_budget, 2),
        "budget_limit": round(budget_limit, 2),
        "allocated_budget": round(allocated_budget, 2),
        "budget_utilization_pct": round(budget_util, 2),
        "total_protected_value": round(protected_value, 2),
        "skus_ordered": int((opt_qty > 0).sum()),
        "skus_deferred": int((opt_qty == 0).sum()),
        "allocation_df": allocation_df,
    }
