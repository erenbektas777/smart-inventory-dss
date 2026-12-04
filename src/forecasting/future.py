"""Production forward recursive demand forecasting with calibration, fan charts, and confidence."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.forecasting.features import create_forecast_features
from src.forecasting.models import FEATURE_COLUMNS


def _assign_confidence(
    xyz_class: str,
    wape_pct: float | None,
    active_days_ratio: float,
) -> tuple[str, str]:
    """Assign High / Medium / Low forecast confidence and a concise explanation."""
    if wape_pct is not None and not np.isnan(wape_pct):
        if (wape_pct <= 45.0 and active_days_ratio >= 0.70) or (xyz_class == "X" and wape_pct <= 60.0):
            return "High", "Stable demand & strong backtest accuracy"
        if wape_pct <= 95.0 and active_days_ratio >= 0.40:
            return "Medium", "Moderate variability — protected via dynamic Safety Stock"
        return "Low", "High volatility or intermittent demand — manual review recommended"

    if xyz_class == "X" and active_days_ratio >= 0.70:
        return "High", "Stable demand pattern"
    if xyz_class == "Y" and active_days_ratio >= 0.40:
        return "Medium", "Moderate variability — protected via dynamic Safety Stock"
    return "Low", "High volatility or intermittent demand — manual review recommended"


def forecast_future_horizon(
    panel_df: pd.DataFrame,
    sku_catalog: pd.DataFrame,
    policies_df: pd.DataFrame,
    horizon_days: int = 30,
    promo_plan_flag: int = 0,
    current_stock_map: dict[str, float] | None = None,
    forecast_summary_df: pd.DataFrame | None = None,
    test_preds_df: pd.DataFrame | None = None,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Refit on 100% of history and recursively forecast the next horizon_days with guardrails."""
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

    # Extract per-SKU backtest calibration metrics
    bias_pct_map: dict[str, float] = {}
    wape_map: dict[str, float] = {}
    res_std_map: dict[str, float] = {}
    if forecast_summary_df is not None and not forecast_summary_df.empty:
        for _, frow in forecast_summary_df.iterrows():
            sid = str(frow["sku_id"])
            if "bias_ml_pct" in frow and pd.notna(frow["bias_ml_pct"]):
                bias_pct_map[sid] = float(frow["bias_ml_pct"])
            if "wape_ml_pct" in frow and pd.notna(frow["wape_ml_pct"]):
                wape_map[sid] = float(frow["wape_ml_pct"])
            if "residual_std_ml" in frow and pd.notna(frow["residual_std_ml"]):
                res_std_map[sid] = float(frow["residual_std_ml"])

    # Extract per-SKU Conformal 95th-percentile non-conformity adjustments
    conformal_adj_map: dict[str, float] = {}
    if test_preds_df is not None and {"sku_id", "units_sold", "pred_q95"}.issubset(test_preds_df.columns):
        for sid, grp in test_preds_df.groupby("sku_id", sort=False):
            excess = np.maximum(0.0, grp["units_sold"].to_numpy(dtype=float) - grp["pred_q95"].to_numpy(dtype=float))
            if len(excess) > 0:
                conformal_adj_map[str(sid)] = float(np.quantile(excess, 0.95))

    # Per-SKU rolling history buffer & empirical stats
    buffers: dict[str, list[float]] = {}
    recent_28d_means = np.zeros(len(sku_list), dtype=float)
    hist_max_arr = np.zeros(len(sku_list), dtype=float)
    sigma_err_arr = np.zeros(len(sku_list), dtype=float)
    bias_factors = np.ones(len(sku_list), dtype=float)
    conformal_adjs = np.zeros(len(sku_list), dtype=float)
    active_ratios: dict[str, float] = {}

    for i, sid in enumerate(sku_list):
        series = panel_sorted[panel_sorted["sku_id"].astype(str) == sid]["units_sold"].astype(float).tolist()
        buffers[sid] = series
        last_28 = series[-28:] if len(series) >= 28 else series
        last_60 = series[-60:] if len(series) >= 60 else series
        recent_mean = float(np.mean(last_28)) if last_28 else 0.0
        hist_std = float(np.std(last_60, ddof=1)) if len(last_60) > 1 else 0.0

        recent_28d_means[i] = recent_mean
        hist_max_arr[i] = float(np.max(last_60)) if last_60 else 0.0
        sigma_err_arr[i] = res_std_map.get(sid, hist_std)
        active_ratios[sid] = float(np.mean(np.array(series) > 0.0)) if series else 0.0

        b_pct = bias_pct_map.get(sid, 0.0)
        bias_factors[i] = float(np.clip(1.0 / max(0.5, 1.0 + (b_pct / 100.0)), 0.85, 1.25))
        conformal_adjs[i] = conformal_adj_map.get(sid, 0.0)

    upper_guardrail = np.maximum(hist_max_arr * 1.5, np.maximum(recent_28d_means * 3.0, 1.0))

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
        raw_p_hat = np.clip(point_model.predict(X_step), a_min=0.0, a_max=None)

        # Upgrade #1: Bounded Bias Calibration + Long-Horizon Drift Damping + Guardrail Clip
        damp_w = min(0.30, 0.006 * (step - 1))
        calibrated_p = raw_p_hat * bias_factors
        p_hat = (1.0 - damp_w) * calibrated_p + damp_w * recent_28d_means
        p_hat = np.clip(p_hat, 0.0, upper_guardrail)

        # Upgrade #2: Conformal-Calibrated Horizon-Widening Fan Chart
        raw_q50 = np.clip(quantile_models["pred_q50"].predict(X_step), a_min=0.0, a_max=None)
        raw_q90 = np.clip(quantile_models["pred_q90"].predict(X_step), a_min=0.0, a_max=None)
        raw_q95 = np.clip(quantile_models["pred_q95"].predict(X_step), a_min=0.0, a_max=None)

        fan_spread = 0.20 * sigma_err_arr * (np.sqrt(float(step)) - 1.0)
        q50 = np.clip(raw_q50 * bias_factors, 0.0, upper_guardrail)
        q90 = np.maximum(q50, raw_q90 * bias_factors + 0.65 * conformal_adjs + 0.70 * fan_spread)
        q95 = np.maximum(np.maximum(q90, p_hat), raw_q95 * bias_factors + conformal_adjs + fan_spread)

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

    sku_to_bias_factor = {sid: float(bias_factors[i]) for i, sid in enumerate(sku_list)}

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

        xyz_cls = str(row["abc_xyz_class"])[-1] if pd.notna(row["abc_xyz_class"]) else "Z"
        wape_val = wape_map.get(sku_id)
        conf_label, conf_reason = _assign_confidence(
            xyz_class=xyz_cls,
            wape_pct=wape_val,
            active_days_ratio=active_ratios.get(sku_id, 0.0),
        )

        action_rows.append(
            {
                "sku_id": sku_id,
                "sku_name": row["sku_name"],
                "category": row["category"],
                "abc_xyz_class": row["abc_xyz_class"],
                "forecast_confidence": conf_label,
                "confidence_reason": conf_reason,
                "backtest_wape_pct": round(wape_val, 2) if wape_val is not None else np.nan,
                "bias_calibration_factor": round(sku_to_bias_factor.get(sku_id, 1.0), 2),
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
