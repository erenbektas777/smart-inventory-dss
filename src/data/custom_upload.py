"""Custom CSV upload adapter and in-memory end-to-end pipeline."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analytics.abc_xyz import compute_abc_xyz
from src.data.clean_data import clean_sales_data
from src.forecasting.features import (
    build_complete_daily_panel,
    create_forecast_features,
    temporal_train_test_split,
)
from src.forecasting.future import forecast_future_horizon
from src.forecasting.metrics import evaluate_forecasts
from src.forecasting.models import (
    predict_baselines,
    select_auto_champion_per_sku,
    train_and_predict_ml,
    train_quantile_forecasts,
)
from src.inventory.policy import compute_inventory_policies
from src.inventory.simulator import run_portfolio_simulation

AUTO_DETECT_PATTERNS: dict[str, tuple[str, ...]] = {
    "date": ("date", "day", "timestamp", "order_date", "tarih"),
    "sku_id": ("sku_id", "sku", "product_id", "stockcode", "item_id", "product", "urun"),
    "units_sold": ("units_sold", "units", "qty", "quantity", "sales", "demand", "adet"),
    "unit_price": ("unit_price", "price", "selling_price", "fiyat"),
    "sku_name": ("sku_name", "name", "description", "title", "urun_adi"),
    "category": ("category", "dept", "group", "kategori"),
    "promo_flag": ("promo_flag", "promo", "discount", "campaign", "kampanya"),
    "unit_cost": ("unit_cost", "cost", "cogs", "maliyet"),
    "current_stock": ("current_stock", "on_hand", "inventory", "stock", "mevcut_stok", "stok"),
}

NON_INVENTORY_SKU_CODES: set[str] = {
    "M",
    "DOT",
    "POST",
    "D",
    "C2",
    "BANK CHARGES",
    "AMAZONFEE",
    "CRUK",
    "PADS",
    "S",
    "B",
}

NON_INVENTORY_KEYWORDS: tuple[str, ...] = (
    "postage",
    "manual",
    "shipping",
    "freight",
    "discount",
    "bank charge",
    "delivery charge",
    "adjustment",
    "voucher",
    "gift card",
    "amazon fee",
    "samples",
)


def filter_non_inventory_skus(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove non-physical service, postage, fee, and manual adjustment rows."""
    code_mask = df["sku_id"].astype(str).str.strip().str.upper().isin(NON_INVENTORY_SKU_CODES)
    name_lower = df["sku_name"].astype(str).str.lower()
    kw_mask = pd.Series(False, index=df.index)
    for kw in NON_INVENTORY_KEYWORDS:
        kw_mask = kw_mask | name_lower.str.contains(kw, regex=False, na=False)
    drop_mask = code_mask | kw_mask
    removed_count = int(drop_mask.sum())
    return df[~drop_mask].copy(), removed_count


def read_csv_resilient(source: Any) -> pd.DataFrame:
    """Read a CSV file or uploaded stream across common encodings and delimiters."""
    if isinstance(source, (str, Path)):
        raw_bytes = Path(source).read_bytes()
    elif hasattr(source, "getvalue"):
        raw_bytes = source.getvalue()
    else:
        if hasattr(source, "seek"):
            source.seek(0)
        raw_bytes = source.read()

    if isinstance(raw_bytes, str):
        text = raw_bytes
    else:
        text = None
        for enc in ("utf-8-sig", "utf-8", "cp1254", "cp1252", "latin-1"):
            try:
                text = raw_bytes.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            text = raw_bytes.decode("latin-1", errors="replace")

    first_line = text.splitlines()[0] if text.splitlines() else ""
    sep = ";" if first_line.count(";") > first_line.count(",") else ","
    return pd.read_csv(io.StringIO(text), sep=sep)


def auto_detect_columns(df: pd.DataFrame) -> dict[str, str | None]:
    """Guess column mappings from common retail CSV header names."""
    cols = list(df.columns)
    lowered = {col: str(col).strip().lower() for col in cols}
    mapping: dict[str, str | None] = {}
    used: set[str] = set()

    for target, patterns in AUTO_DETECT_PATTERNS.items():
        match: str | None = None
        for pattern in patterns:
            for col in cols:
                if col in used:
                    continue
                if pattern in lowered[col]:
                    match = col
                    break
            if match is not None:
                break
        if match is not None:
            used.add(match)
        mapping[target] = match
    return mapping


def adapt_uploaded_csv(
    raw_df: pd.DataFrame,
    col_map: dict[str, str | None],
    default_margin: float = 0.30,
    default_lead_time_mean: float = 3.0,
    default_lead_time_std: float = 0.8,
    default_holding_rate: float = 0.20,
    default_stockout_penalty: float = 0.35,
    default_shelf_life: int = 90,
    max_skus: int = 100,
    exclude_non_inventory: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalize an external retail CSV into raw_sales and sku_catalog DataFrames."""
    required = ("date", "sku_id", "units_sold", "unit_price")
    for req in required:
        mapped_col = col_map.get(req)
        if not mapped_col or mapped_col not in raw_df.columns:
            raise ValueError(f"Required column '{req}' is not mapped or missing from uploaded CSV.")

    df = pd.DataFrame()
    df["date"] = pd.to_datetime(raw_df[col_map["date"]], errors="coerce")
    df["sku_id"] = raw_df[col_map["sku_id"]].astype(str).str.strip()
    df["units_sold"] = pd.to_numeric(raw_df[col_map["units_sold"]], errors="coerce")
    df["unit_price"] = pd.to_numeric(raw_df[col_map["unit_price"]], errors="coerce")

    name_col = col_map.get("sku_name")
    df["sku_name"] = (
        raw_df[name_col].astype(str).str.strip()
        if name_col and name_col in raw_df.columns
        else df["sku_id"]
    )
    cat_col = col_map.get("category")
    df["category"] = (
        raw_df[cat_col].astype(str).str.strip()
        if cat_col and cat_col in raw_df.columns
        else "General"
    )
    promo_col = col_map.get("promo_flag")
    df["promo_flag"] = (
        pd.to_numeric(raw_df[promo_col], errors="coerce").fillna(0).clip(0, 1).astype(int)
        if promo_col and promo_col in raw_df.columns
        else 0
    )
    cost_col = col_map.get("unit_cost")
    if cost_col and cost_col in raw_df.columns:
        df["unit_cost"] = pd.to_numeric(raw_df[cost_col], errors="coerce")
    else:
        df["unit_cost"] = df["unit_price"] * (1.0 - default_margin)

    stock_col = col_map.get("current_stock")
    if stock_col and stock_col in raw_df.columns:
        df["current_stock"] = pd.to_numeric(raw_df[stock_col], errors="coerce")
    else:
        df["current_stock"] = np.nan

    # Drop invalid dates, empty SKUs, invalid prices, and negative returns before daily aggregation
    df = df.dropna(subset=["date", "unit_price"])
    df = df[(df["sku_id"] != "") & (df["sku_id"].str.lower() != "nan")]
    df = df[df["unit_price"] > 0]
    df = df[df["units_sold"].isna() | (df["units_sold"] >= 0)].copy()

    if exclude_non_inventory and not df.empty:
        df, _ = filter_non_inventory_skus(df)

    if df.empty:
        raise ValueError("No valid sales rows remain after parsing dates, prices, and quantities.")

    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    df["units_sold"] = df["units_sold"].fillna(0.0)
    df["unit_cost"] = df["unit_cost"].fillna(df["unit_price"] * (1.0 - default_margin)).clip(lower=0.01)

    # Cap to top N SKUs by revenue if the uploaded file is huge
    df["_rev"] = df["units_sold"] * df["unit_price"]
    if df["sku_id"].nunique() > max_skus:
        top_skus = (
            df.groupby("sku_id")["_rev"]
            .sum()
            .sort_values(ascending=False)
            .head(max_skus)
            .index
        )
        df = df[df["sku_id"].isin(top_skus)].copy()

    # Aggregate intraday transactions to daily (date, sku_id)
    daily_sales = (
        df.groupby(["date", "sku_id"], as_index=False)
        .agg(
            units_sold=("units_sold", "sum"),
            promo_flag=("promo_flag", "max"),
            unit_price=("unit_price", "mean"),
        )
    )
    daily_sales["unit_price"] = daily_sales["unit_price"].round(2)

    sku_catalog = (
        df.sort_values("date")
        .groupby("sku_id", as_index=False)
        .agg(
            sku_name=("sku_name", "first"),
            category=("category", "first"),
            unit_price=("unit_price", "mean"),
            unit_cost=("unit_cost", "mean"),
            current_stock=("current_stock", "last"),
        )
    )
    sku_catalog["unit_price"] = sku_catalog["unit_price"].round(2)
    sku_catalog["unit_cost"] = sku_catalog["unit_cost"].round(2)
    sku_catalog["holding_cost_rate"] = float(default_holding_rate)
    sku_catalog["stockout_penalty_rate"] = float(default_stockout_penalty)
    sku_catalog["lead_time_mean_days"] = float(default_lead_time_mean)
    sku_catalog["lead_time_std_days"] = float(default_lead_time_std)
    sku_catalog["shelf_life_days"] = int(default_shelf_life)

    return daily_sales, sku_catalog


def run_custom_pipeline(
    raw_sales: pd.DataFrame,
    sku_catalog: pd.DataFrame,
    test_days: int | None = None,
    n_simulations: int = 80,
) -> dict:
    """Execute Phases 1–3 in memory on an adapted external dataset."""
    dates = pd.to_datetime(raw_sales["date"])
    total_days = int((dates.max() - dates.min()).days) + 1
    if total_days < 45:
        raise ValueError(
            "Uploaded dataset must span at least 45 calendar days for time-series forecasting."
        )

    resolved_test_days = (
        test_days
        if test_days is not None
        else min(60, max(14, int((total_days - 28) * 0.25)))
    )

    # Phase 1: Clean & ABC-XYZ
    clean_sales, cleaning_report = clean_sales_data(raw_sales, sku_catalog)
    abc_xyz_df = compute_abc_xyz(clean_sales)

    # Phase 2: Complete Panel, Features, Baselines vs ML
    panel_df = build_complete_daily_panel(clean_sales, sku_catalog)
    featured_df = create_forecast_features(panel_df)
    train_df, test_df = temporal_train_test_split(featured_df, test_days=resolved_test_days)

    test_preds = predict_baselines(test_df)
    ml_preds, _, importance_df = train_and_predict_ml(train_df, test_df, random_state=42)
    test_preds["pred_ml"] = ml_preds

    quantile_df = train_quantile_forecasts(train_df, test_df, random_state=42)
    for col in quantile_df.columns:
        test_preds[col] = quantile_df[col].to_numpy()

    test_preds, sku_champions_df = select_auto_champion_per_sku(train_df, test_preds, val_days=30, random_state=42)

    seg_cols = abc_xyz_df[["sku_id", "abc_class", "xyz_class", "abc_xyz_class"]].drop_duplicates("sku_id")
    test_preds = test_preds.merge(seg_cols, on="sku_id", how="left")

    model_cols = {
        "Seasonal Naive (Lag-7)": "pred_seasonal_naive",
        "Moving Average (7-Day)": "pred_ma7",
        "Moving Average (28-Day)": "pred_ma28",
        "ML (HistGradientBoosting)": "pred_ml",
        "Auto-Champion (Per-SKU)": "pred_champion",
    }
    model_comp = pd.DataFrame(
        [
            {"model": name, **evaluate_forecasts(test_preds["units_sold"], test_preds[col])}
            for name, col in model_cols.items()
        ]
    ).sort_values("wape_pct").reset_index(drop=True)

    sku_rows: list[dict] = []
    for sku_id, grp in test_preds.groupby("sku_id", sort=True):
        m = evaluate_forecasts(grp["units_sold"], grp["pred_ml"])
        residuals = grp["units_sold"].to_numpy(dtype=float) - grp["pred_ml"].to_numpy(dtype=float)
        sku_rows.append(
            {
                "sku_id": sku_id,
                "sku_name": grp["sku_name"].iloc[0],
                "category": grp["category"].iloc[0],
                "abc_xyz_class": grp["abc_xyz_class"].iloc[0],
                "test_mean_actual": round(float(grp["units_sold"].mean()), 4),
                "test_mean_pred_ml": round(float(grp["pred_ml"].mean()), 4),
                "mae_ml": m["mae"],
                "wape_ml_pct": m["wape_pct"],
                "bias_ml_pct": m["bias_pct"],
                "residual_std_ml": round(float(np.std(residuals, ddof=1)) if len(residuals) > 1 else 0.0, 4),
            }
        )
    forecast_summary = pd.DataFrame(sku_rows)

    # Phase 3: Policies & Monte Carlo
    cutoff_date = pd.to_datetime(test_preds["date"]).min()
    train_panel = panel_df[panel_df["date"] < cutoff_date].copy()
    policies_df = compute_inventory_policies(train_panel, sku_catalog, abc_xyz_df)
    sim_results, portfolio_summary = run_portfolio_simulation(
        policies_df=policies_df,
        test_preds_df=test_preds,
        n_simulations=n_simulations,
        fixed_order_cost=150.0,
        seed=42,
    )

    current_stock_map: dict[str, float] | None = None
    if "current_stock" in sku_catalog.columns and sku_catalog["current_stock"].notna().any():
        valid_stocks = sku_catalog.dropna(subset=["current_stock"])
        current_stock_map = {
            str(r["sku_id"]): max(0.0, float(r["current_stock"]))
            for _, r in valid_stocks.iterrows()
        }

    future_daily, future_action_plan = forecast_future_horizon(
        panel_df=panel_df,
        sku_catalog=sku_catalog,
        policies_df=policies_df,
        horizon_days=30,
        promo_plan_flag=0,
        current_stock_map=current_stock_map,
        forecast_summary_df=forecast_summary,
        test_preds_df=test_preds,
    )

    return {
        "clean_sales": clean_sales,
        "panel_df": panel_df,
        "sku_catalog": sku_catalog,
        "abc_xyz": abc_xyz_df,
        "model_comp": model_comp,
        "test_preds": test_preds,
        "feat_imp": importance_df,
        "forecast_summary": forecast_summary,
        "sku_champions": sku_champions_df,
        "policies": policies_df,
        "sim_results": sim_results,
        "portfolio_summary": portfolio_summary,
        "future_daily": future_daily,
        "future_action_plan": future_action_plan,
        "cleaning_report": cleaning_report,
        "test_days": resolved_test_days,
        "n_skus": int(sku_catalog["sku_id"].nunique()),
        "n_days": total_days,
    }
