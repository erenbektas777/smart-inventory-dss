"""ABC-XYZ inventory segmentation and replenishment policy mapping."""

from __future__ import annotations

import numpy as np
import pandas as pd

POLICY_MAP: dict[str, str] = {
    "AX": "JIT / Automated frequent replenishment; tight safety stock & high service level (98%)",
    "AY": "Dynamic ML forecasting + periodic review; buffer for seasonality/promos (96%)",
    "AZ": "Close manual/AI monitoring; high safety stock or make-to-order buffer (95%)",
    "BX": "Standard EOQ / automated (s, S) replenishment; low-moderate safety stock (95%)",
    "BY": "Periodic (s, S) review with ML-adjusted safety stock (93%)",
    "BZ": "Moderate safety stock; investigate demand spikes & vendor lead time (90%)",
    "CX": "Low-touch bulk ordering (high batch, infrequent orders) to minimize order cost (92%)",
    "CY": "Periodic review with simple moving-average buffer (88%)",
    "CZ": "Order-on-demand / minimal stock; evaluate SKU rationalization (85%)",
}


def compute_abc_xyz(
    clean_sales: pd.DataFrame,
    abc_thresholds: tuple[float, float] = (0.80, 0.95),
    xyz_thresholds: tuple[float, float] = (0.50, 1.00),
) -> pd.DataFrame:
    """Compute ABC (Pareto revenue) and XYZ (demand CV) segmentation per SKU.

    Args:
        clean_sales: Cleaned daily sales DataFrame with ``sku_id``, ``sku_name``,
            ``category``, ``units_sold``, and ``revenue``.
        abc_thresholds: Cumulative revenue share cutoffs for A and B classes.
        xyz_thresholds: Coefficient of variation (CV) cutoffs for X and Y classes.

    Returns:
        DataFrame sorted by ``total_revenue`` descending with ABC, XYZ, combined
        ``abc_xyz_class``, and ``recommended_policy``.
    """
    grouped = (
        clean_sales.groupby(["sku_id", "sku_name", "category"], as_index=False)
        .agg(
            total_units=("units_sold", "sum"),
            total_revenue=("revenue", "sum"),
            mean_daily_demand=("units_sold", "mean"),
            std_daily_demand=("units_sold", "std"),
        )
    )
    grouped["std_daily_demand"] = grouped["std_daily_demand"].fillna(0.0)

    # Guard against zero-demand SKUs when computing Coefficient of Variation (CV)
    grouped["cv"] = np.where(
        grouped["mean_daily_demand"] > 0,
        grouped["std_daily_demand"] / grouped["mean_daily_demand"],
        float("inf"),
    )

    # Sort descending by revenue for Pareto ranking
    grouped = grouped.sort_values("total_revenue", ascending=False).reset_index(drop=True)
    total_rev_sum = float(grouped["total_revenue"].sum())
    if total_rev_sum > 0:
        grouped["revenue_share"] = grouped["total_revenue"] / total_rev_sum
    else:
        grouped["revenue_share"] = 0.0
    grouped["cumulative_revenue_share"] = grouped["revenue_share"].cumsum()

    # Use previous cumulative share so a single SKU >80% still receives class A
    prev_cum_share = grouped["cumulative_revenue_share"].shift(1, fill_value=0.0)
    grouped["abc_class"] = np.where(
        prev_cum_share < abc_thresholds[0],
        "A",
        np.where(prev_cum_share < abc_thresholds[1], "B", "C"),
    )

    grouped["xyz_class"] = np.where(
        grouped["cv"] <= xyz_thresholds[0],
        "X",
        np.where(grouped["cv"] <= xyz_thresholds[1], "Y", "Z"),
    )

    grouped["abc_xyz_class"] = grouped["abc_class"] + grouped["xyz_class"]
    grouped["recommended_policy"] = grouped["abc_xyz_class"].map(POLICY_MAP)
    return grouped


def build_abc_xyz_matrix(abc_xyz_df: pd.DataFrame) -> pd.DataFrame:
    """Build a tidy 3x3 ABC-XYZ summary table with SKU counts and revenue shares."""
    rows = ["A", "B", "C"]
    cols = ["X", "Y", "Z"]

    records: list[dict] = []
    for abc in rows:
        for xyz in cols:
            subset = abc_xyz_df[(abc_xyz_df["abc_class"] == abc) & (abc_xyz_df["xyz_class"] == xyz)]
            records.append(
                {
                    "abc_class": abc,
                    "xyz_class": xyz,
                    "abc_xyz_class": f"{abc}{xyz}",
                    "sku_count": int(len(subset)),
                    "revenue_share_pct": round(float(subset["revenue_share"].sum() * 100.0), 2),
                }
            )
    return pd.DataFrame(records)
