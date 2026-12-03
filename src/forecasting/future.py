"""Production forward recursive demand forecasting and ERP purchase order planning."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.forecasting.features import create_forecast_features
from src.forecasting.models import FEATURE_COLUMNS


def forecast_future_horizon(
    panel_df: pd.DataFrame,
    sku_catalog: pd.DataFrame,
    policies_df: pd.DataFrame,
    horizon_days: int = 30,
    promo_plan_flag: int = 0,
    current_stock_map: dict[str, float] | None = None,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Refit on 100% of history and recursively forecast the next horizon_days."""
    featured_df = create_forecast_features(panel_df)
    X_all = featured_df[FEATURE_COLUMNS]
    y_all = featured_df["units_sold"]

    point_model = HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.05,
        max_depth=8,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=random_state,
    )
    point_model.fit(X_all, y_all)

    quantile_models: dict[str, HistGradientBoostingRegressor] = {}
    for q in (0.50, 0.90, 0.95):
        qm = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q,
            max_iter=150,
            learning_rate=0.05,
            max_depth=7,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=random_state,
        )
        qm.fit(X_all, y_all)
        quantile_models[f"pred_q{int(round(q * 100))}"] = qm

    # Deterministic SKU & category codes matching create_forecast_features
    panel_sorted = panel_df.copy()
    panel_sorted["date"] = pd.to_datetime(panel_sorted["date"])
    panel_sorted = panel_sorted.sort_values(["sku_id", "date"]).reset_index(drop=True)

    sku_list = sorted(panel_sorted["sku_id"].astype(str).unique())
    cat_list = sorted(panel_sorted["category"].astype(str).unique())
    sku_map = {s: i for i, s in enumerate(sku_list)}
    cat_map = {c: i for i, c in enumerate(cat_list)}

    meta_df = (
        policies_df[["sku_id", "sku_name", "category", "abc_xyz_class", "unit_price"]]
        .drop_duplicates("sku_id")
        .set_index("sku_id")
        .loc[sku_list]
        .reset_index()
    )
    meta_df["sku_code"] = meta_df["sku_id"].map(sku_map).astype(int)
    meta_df["category_code"] = meta_df["category"].map(cat_map).astype(int)

    # Per-SKU rolling history buffer (at least last 28 days)
    buffers: dict[str, list[float]] = {
        str(sku_id): grp["units_sold"].astype(float).tolist()
        for sku_id, grp in panel_sorted.groupby("sku_id", sort=False)
    }

    max_hist_date = panel_sorted["date"].max()
    future_rows: list[pd.DataFrame] = []

    for step in range(1, horizon_days + 1):
        f_date = max_hist_date + pd.Timedelta(days=step)
        dow = int(f_date.dayofweek)
        is_wknd = 1 if dow >= 4 else 0
        month = int(f_date.month)
        doy = int(f_date.dayofyear)
        sin_doy = float(np.sin(2.0 * np.pi * doy / 365.0))
        cos_doy = float(np.cos(2.0 * np.pi * doy / 365.0))

        feat_records: list[dict] = []
        for _, mrow in meta_df.iterrows():
            buf = buffers[str(mrow["sku_id"])]
            last_7 = buf[-7:] if len(buf) >= 7 else buf
            last_28 = buf[-28:] if len(buf) >= 28 else buf
            feat_records.append(
                {
                    "day_of_week": dow,
                    "is_weekend": is_wknd,
                    "month": month,
                    "sin_doy": sin_doy,
                    "cos_doy": cos_doy,
                    "promo_flag": int(promo_plan_flag),
                    "unit_price": float(mrow["unit_price"]),
                    "lag_1": float(buf[-1]) if len(buf) >= 1 else 0.0,
                    "lag_7": float(buf[-7]) if len(buf) >= 7 else float(np.mean(last_7)),
                    "lag_14": float(buf[-14]) if len(buf) >= 14 else float(np.mean(last_28)),
                    "lag_28": float(buf[-28]) if len(buf) >= 28 else float(np.mean(last_28)),
                    "rolling_mean_7": float(np.mean(last_7)),
                    "rolling_std_7": float(np.std(last_7, ddof=1)) if len(last_7) > 1 else 0.0,
                    "rolling_mean_28": float(np.mean(last_28)),
                    "rolling_std_28": float(np.std(last_28, ddof=1)) if len(last_28) > 1 else 0.0,
                    "sku_code": int(mrow["sku_code"]),
                    "category_code": int(mrow["category_code"]),
                }
            )

        X_step = pd.DataFrame(feat_records)[FEATURE_COLUMNS]
        p_hat = np.clip(point_model.predict(X_step), a_min=0.0, a_max=None)
        q50 = np.clip(quantile_models["pred_q50"].predict(X_step), a_min=0.0, a_max=None)
        q90 = np.maximum(q50, np.clip(quantile_models["pred_q90"].predict(X_step), a_min=0.0, a_max=None))
        q95 = np.maximum(q90, np.clip(quantile_models["pred_q95"].predict(X_step), a_min=0.0, a_max=None))

        for i, sku_id in enumerate(meta_df["sku_id"]):
            buffers[str(sku_id)].append(float(p_hat[i]))

        step_df = pd.DataFrame(
            {
                "date": f_date.strftime("%Y-%m-%d"),
                "sku_id": meta_df["sku_id"],
                "sku_name": meta_df["sku_name"],
                "category": meta_df["category"],
                "abc_xyz_class": meta_df["abc_xyz_class"],
                "forecast_units": np.round(p_hat, 2),
                "pred_q50": np.round(q50, 2),
                "pred_q90": np.round(q90, 2),
                "pred_q95": np.round(q95, 2),
            }
        )
        future_rows.append(step_df)

    future_daily_df = pd.concat(future_rows, ignore_index=True)

    # Aggregate into actionable per-SKU ERP purchase order plan
    agg_future = (
        future_daily_df.groupby("sku_id", as_index=False)
        .agg(
            horizon_forecast_units=("forecast_units", "sum"),
            avg_future_daily_demand=("forecast_units", "mean"),
            p95_horizon_units=("pred_q95", "sum"),
        )
    )

    plan_df = policies_df[
        [
            "sku_id",
            "sku_name",
            "category",
            "abc_xyz_class",
            "unit_cost",
            "smart_safety_stock",
            "smart_rop",
            "smart_order_up_to",
        ]
    ].merge(agg_future, on="sku_id", how="left")

    action_rows: list[dict] = []
    for _, row in plan_df.iterrows():
        sku_id = str(row["sku_id"])
        rop = float(row["smart_rop"])
        order_up_to = float(row["smart_order_up_to"])
        avg_d = float(row["avg_future_daily_demand"])
        unit_cost = float(row["unit_cost"])

        if current_stock_map is not None and sku_id in current_stock_map:
            curr_stock = float(current_stock_map[sku_id])
        else:
            curr_stock = round(rop * 0.90, 1)

        dos = round(curr_stock / avg_d, 1) if avg_d > 0 else 999.0
        rec_qty = int(max(0, round(order_up_to - curr_stock))) if curr_stock <= rop else 0

        if curr_stock <= rop:
            priority = "URGENT"
        elif curr_stock <= rop * 1.25:
            priority = "Order Soon"
        else:
            priority = "Healthy"

        action_rows.append(
            {
                "sku_id": sku_id,
                "sku_name": row["sku_name"],
                "category": row["category"],
                "abc_xyz_class": row["abc_xyz_class"],
                "current_stock": round(curr_stock, 1),
                "smart_safety_stock": round(float(row["smart_safety_stock"]), 1),
                "smart_rop": round(rop, 1),
                "smart_order_up_to": round(order_up_to, 1),
                "horizon_forecast_units": round(float(row["horizon_forecast_units"]), 1),
                "avg_future_daily_demand": round(avg_d, 2),
                "p95_horizon_units": round(float(row["p95_horizon_units"]), 1),
                "days_of_supply": dos,
                "order_priority": priority,
                "recommended_order_qty": rec_qty,
                "estimated_order_cost": round(rec_qty * unit_cost, 2),
                "unit_cost": round(unit_cost, 2),
            }
        )

    priority_rank = {"URGENT": 0, "Order Soon": 1, "Healthy": 2}
    future_action_plan_df = pd.DataFrame(action_rows)
    future_action_plan_df["_prio_rank"] = future_action_plan_df["order_priority"].map(priority_rank)
    future_action_plan_df = (
        future_action_plan_df.sort_values(["_prio_rank", "estimated_order_cost"], ascending=[True, False])
        .drop(columns=["_prio_rank"])
        .reset_index(drop=True)
    )
    return future_daily_df, future_action_plan_df
