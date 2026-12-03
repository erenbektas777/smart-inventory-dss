"""Stochastic inventory optimization policies (Safety Stock, ROP, and (s, S) levels)."""

from __future__ import annotations

import math

import pandas as pd
from scipy.stats import norm

SERVICE_LEVEL_MAP: dict[str, float] = {
    "AX": 0.98,
    "AY": 0.96,
    "AZ": 0.95,
    "BX": 0.95,
    "BY": 0.93,
    "BZ": 0.90,
    "CX": 0.92,
    "CY": 0.88,
    "CZ": 0.85,
}

CYCLE_DAYS_MAP: dict[str, float] = {
    "A": 3.0,
    "B": 5.0,
    "C": 10.0,
}


def calculate_safety_stock(
    mean_demand: float,
    std_demand: float,
    lead_time_mean: float,
    lead_time_std: float,
    service_level: float,
) -> float:
    """Calculate dynamic Safety Stock accounting for demand and lead-time uncertainty."""
    z = float(norm.ppf(service_level))
    sigma_lt_demand = math.sqrt(
        max(0.0, lead_time_mean) * (max(0.0, std_demand) ** 2)
        + (max(0.0, mean_demand) ** 2) * (max(0.0, lead_time_std) ** 2)
    )
    return max(0.0, z * sigma_lt_demand)


def compute_inventory_policies(
    train_sales: pd.DataFrame,
    sku_catalog: pd.DataFrame,
    abc_xyz_df: pd.DataFrame,
    static_cover_days: float = 2.0,
    static_cycle_days: float = 7.0,
) -> pd.DataFrame:
    """Compute Static Baseline and SmartStock AI (s, S) policies per SKU from training data."""
    demand_stats = (
        train_sales.groupby("sku_id", as_index=False)
        .agg(
            train_mean_demand=("units_sold", "mean"),
            train_std_demand=("units_sold", "std"),
        )
    )
    demand_stats["train_std_demand"] = demand_stats["train_std_demand"].fillna(0.0)

    seg_cols = abc_xyz_df[["sku_id", "abc_class", "xyz_class", "abc_xyz_class"]].drop_duplicates("sku_id")
    merged = (
        sku_catalog.merge(demand_stats, on="sku_id", how="inner")
        .merge(seg_cols, on="sku_id", how="left")
    )

    records: list[dict] = []
    for _, row in merged.iterrows():
        mean_d = float(row["train_mean_demand"])
        std_d = float(row["train_std_demand"])
        lt_mean = float(row["lead_time_mean_days"])
        lt_std = float(row["lead_time_std_days"])
        shelf_life = float(row["shelf_life_days"])
        abc_cls = str(row["abc_class"])
        abc_xyz = str(row["abc_xyz_class"])

        # Static Rule-of-Thumb Baseline
        static_ss = static_cover_days * mean_d
        static_rop = mean_d * lt_mean + static_ss
        static_s = static_rop + static_cycle_days * mean_d

        # SmartStock AI Dynamic Policy
        service_level = SERVICE_LEVEL_MAP.get(abc_xyz, 0.90)
        z_score = float(norm.ppf(service_level))
        smart_ss = calculate_safety_stock(mean_d, std_d, lt_mean, lt_std, service_level)
        smart_rop = mean_d * lt_mean + smart_ss
        smart_cycle_days = min(CYCLE_DAYS_MAP.get(abc_cls, 5.0), max(1.0, 0.75 * shelf_life))
        smart_s = smart_rop + smart_cycle_days * mean_d

        records.append(
            {
                "sku_id": row["sku_id"],
                "sku_name": row["sku_name"],
                "category": row["category"],
                "abc_class": abc_cls,
                "xyz_class": row["xyz_class"],
                "abc_xyz_class": abc_xyz,
                "unit_price": float(row["unit_price"]),
                "unit_cost": float(row["unit_cost"]),
                "holding_cost_rate": float(row["holding_cost_rate"]),
                "stockout_penalty_rate": float(row["stockout_penalty_rate"]),
                "lead_time_mean_days": lt_mean,
                "lead_time_std_days": lt_std,
                "shelf_life_days": shelf_life,
                "train_mean_demand": round(mean_d, 4),
                "train_std_demand": round(std_d, 4),
                "target_service_level": service_level,
                "z_score": round(z_score, 4),
                "static_safety_stock": round(static_ss, 2),
                "static_rop": round(static_rop, 2),
                "static_order_up_to": round(static_s, 2),
                "smart_safety_stock": round(smart_ss, 2),
                "smart_rop": round(smart_rop, 2),
                "smart_cycle_days": round(smart_cycle_days, 2),
                "smart_order_up_to": round(smart_s, 2),
            }
        )

    return pd.DataFrame(records).sort_values("sku_id").reset_index(drop=True)
