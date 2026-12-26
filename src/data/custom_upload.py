"""Custom CSV/Excel upload adapter, pre-flight inspector, and in-memory pipeline."""

from __future__ import annotations

import io
import re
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
    "units_sold": ("units_sold", "units", "qty", "quantity", "demand", "adet", "sales"),
    "unit_price": ("unit_price", "price", "selling_price", "fiyat"),
    "total_sales": ("total_sales", "revenue", "amount", "tutar", "ciro", "sales"),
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


def parse_numeric_series(series: pd.Series) -> pd.Series:
    """Parse numeric values with currency symbols and US or Turkish/EU decimal formats."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)

    def _clean_val(val: Any) -> str | float:
        if pd.isna(val):
            return np.nan
        s = str(val).strip()
        if not s or s.lower() in {"nan", "none", "null", "-", "n/a"}:
            return np.nan
        s = re.sub(r"(?i)\b(TRY|USD|EUR|GBP|TL)\b", "", s)
        s = re.sub(r"[$€£₺%\s]", "", s).strip()
        if not s:
            return np.nan

        if "," in s and "." in s:
            # Determine decimal separator by whichever appears last
            if s.rfind(",") > s.rfind("."):
                # Turkish/EU format: 1.250,50 -> 1250.50
                s = s.replace(".", "").replace(",", ".")
            else:
                # US format: 1,250.50 -> 1250.50
                s = s.replace(",", "")
        elif "," in s:
            parts = s.split(",")
            if len(parts) == 2 and len(parts[1]) in (1, 2):
                s = s.replace(",", ".")
            else:
                s = s.replace(",", "")
        return s

    cleaned = series.map(_clean_val)
    return pd.to_numeric(cleaned, errors="coerce")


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


def read_tabular_resilient(source: Any, filename: str | None = None) -> pd.DataFrame:
    """Read either an Excel (.xlsx/.xls) or CSV file/stream resiliently."""
    name = filename or (getattr(source, "name", None) if not isinstance(source, (str, Path)) else str(source))
    ext = Path(str(name)).suffix.lower() if name else ""
    if ext in {".xlsx", ".xls"}:
        if hasattr(source, "seek"):
            source.seek(0)
        return pd.read_excel(source, engine="openpyxl")
    return read_csv_resilient(source)


def auto_detect_columns(df: pd.DataFrame) -> dict[str, str | None]:
    """Guess column mappings from common retail CSV/Excel header names."""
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


def estimate_scale_aware_order_cost(
    daily_sales: pd.DataFrame,
    sku_catalog: pd.DataFrame | None = None,
) -> float:
    """Estimate a realistic fixed_order_cost proportional to median active-day SKU revenue."""
    if daily_sales.empty or "units_sold" not in daily_sales.columns or "unit_price" not in daily_sales.columns:
        return 150.0
    active = daily_sales[daily_sales["units_sold"] > 0]
    if active.empty:
        return 150.0
    revs = (active["units_sold"].astype(float) * active["unit_price"].astype(float)).to_numpy()
    median_rev = float(np.median(revs))
    return round(float(np.clip(median_rev * 0.25, 10.0, 500.0)), 2)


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
    min_active_days: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalize an external retail CSV/Excel into raw_sales and sku_catalog DataFrames."""
    for req in ("date", "sku_id", "units_sold"):
        mapped_col = col_map.get(req)
        if not mapped_col or mapped_col not in raw_df.columns:
            raise ValueError(f"Required column '{req}' is not mapped or missing from uploaded file.")

    price_col = col_map.get("unit_price")
    sales_col = col_map.get("total_sales")
    has_price = bool(price_col and price_col in raw_df.columns)
    has_sales = bool(sales_col and sales_col in raw_df.columns)
    if not has_price and not has_sales:
        raise ValueError("Map either 'unit_price' or 'total_sales' so unit pricing can be determined.")

    df = pd.DataFrame()
    df["date"] = pd.to_datetime(raw_df[col_map["date"]], errors="coerce")
    df["sku_id"] = raw_df[col_map["sku_id"]].astype(str).str.strip()
    df["units_sold"] = parse_numeric_series(raw_df[col_map["units_sold"]])

    if has_price:
        df["unit_price"] = parse_numeric_series(raw_df[price_col])
    else:
        total_sales_vals = parse_numeric_series(raw_df[sales_col])
        pos_units = df["units_sold"].where(df["units_sold"] > 0)
        df["unit_price"] = (total_sales_vals / pos_units).replace([np.inf, -np.inf], np.nan)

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
        parse_numeric_series(raw_df[promo_col]).fillna(0).clip(0, 1).astype(int)
        if promo_col and promo_col in raw_df.columns
        else 0
    )
    cost_col = col_map.get("unit_cost")
    if cost_col and cost_col in raw_df.columns:
        df["unit_cost"] = parse_numeric_series(raw_df[cost_col])
    else:
        df["unit_cost"] = df["unit_price"] * (1.0 - default_margin)

    stock_col = col_map.get("current_stock")
    if stock_col and stock_col in raw_df.columns:
        df["current_stock"] = parse_numeric_series(raw_df[stock_col])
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

    # Filter sparse SKUs with very few active days (with graceful fallback)
    if min_active_days > 1:
        active_counts = (
            daily_sales[daily_sales["units_sold"] > 0]
            .groupby("sku_id")["date"]
            .nunique()
        )
        eligible = active_counts[active_counts >= min_active_days].index
        if len(eligible) == 0:
            eligible = active_counts[active_counts >= 2].index
        if len(eligible) > 0:
            daily_sales = daily_sales[daily_sales["sku_id"].isin(eligible)].copy()
            df = df[df["sku_id"].isin(eligible)].copy()

    # Cap to top N SKUs by revenue if the uploaded file is huge
    if daily_sales["sku_id"].nunique() > max_skus:
        rev_series = (
            daily_sales.assign(_rev=daily_sales["units_sold"] * daily_sales["unit_price"])
            .groupby("sku_id")["_rev"]
            .sum()
            .sort_values(ascending=False)
            .head(max_skus)
        )
        top_skus = rev_series.index
        daily_sales = daily_sales[daily_sales["sku_id"].isin(top_skus)].copy()
        df = df[df["sku_id"].isin(top_skus)].copy()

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

    return daily_sales.reset_index(drop=True), sku_catalog.reset_index(drop=True)


def inspect_uploaded_data(
    raw_df: pd.DataFrame,
    col_map: dict[str, str | None],
    min_active_days: int = 10,
) -> dict:
    """Run a fast pre-flight data health audit on an uploaded CSV/Excel file."""
    warnings: list[str] = []
    date_col = col_map.get("date")
    sku_col = col_map.get("sku_id")
    units_col = col_map.get("units_sold")

    parsed_dates = pd.to_datetime(raw_df[date_col], errors="coerce") if date_col in raw_df.columns else pd.Series(dtype="datetime64[ns]")
    valid_dates = parsed_dates.dropna()
    date_min = valid_dates.min().strftime("%Y-%m-%d") if not valid_dates.empty else "N/A"
    date_max = valid_dates.max().strftime("%Y-%m-%d") if not valid_dates.empty else "N/A"
    cal_days = int((valid_dates.max() - valid_dates.min()).days) + 1 if not valid_dates.empty else 0

    parsed_units = parse_numeric_series(raw_df[units_col]) if units_col in raw_df.columns else pd.Series(dtype=float)
    neg_returns = int((parsed_units < 0).sum()) if not parsed_units.empty else 0

    non_inv_count = 0
    if sku_col in raw_df.columns:
        tmp = pd.DataFrame({"sku_id": raw_df[sku_col].astype(str).str.strip()})
        name_col = col_map.get("sku_name")
        tmp["sku_name"] = raw_df[name_col].astype(str) if name_col and name_col in raw_df.columns else tmp["sku_id"]
        _, non_inv_count = filter_non_inventory_skus(tmp)
        total_skus = int(tmp["sku_id"].nunique())
    else:
        total_skus = 0

    eligible_skus = 0
    sparse_filtered = 0
    rec_order_cost = 150.0
    try:
        adapted_sales, adapted_cat = adapt_uploaded_csv(
            raw_df, col_map=col_map, min_active_days=min_active_days
        )
        eligible_skus = int(adapted_cat["sku_id"].nunique())
        sparse_filtered = max(0, total_skus - eligible_skus - (1 if non_inv_count > 0 else 0))
        rec_order_cost = estimate_scale_aware_order_cost(adapted_sales, adapted_cat)
    except Exception as exc:
        warnings.append(str(exc))

    if cal_days < 45:
        warnings.append(f"Date span is only {cal_days} days; at least 45 calendar days are required.")
    if neg_returns > 0:
        warnings.append(f"{neg_returns:,} negative return rows will be excluded automatically.")
    if non_inv_count > 0:
        warnings.append(f"{non_inv_count:,} non-inventory/service rows (e.g., postage/fees) will be filtered.")

    return {
        "raw_rows": int(len(raw_df)),
        "valid_date_rows": int(valid_dates.shape[0]),
        "date_min": date_min,
        "date_max": date_max,
        "calendar_days": cal_days,
        "total_skus": total_skus,
        "eligible_skus": eligible_skus,
        "sparse_skus_filtered": sparse_filtered,
        "negative_return_rows": neg_returns,
        "non_inventory_rows": non_inv_count,
        "recommended_fixed_order_cost": rec_order_cost,
        "warnings": warnings,
    }


def run_custom_pipeline(
    raw_sales: pd.DataFrame,
    sku_catalog: pd.DataFrame,
    test_days: int | None = None,
    n_simulations: int = 80,
    fixed_order_cost: float | None = None,
) -> dict:
    """Execute Phases 1–4 in memory on an adapted external dataset."""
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
    resolved_order_cost = (
        float(fixed_order_cost)
        if fixed_order_cost is not None
        else estimate_scale_aware_order_cost(raw_sales, sku_catalog)
    )

    # Phase 1: Clean & ABC-XYZ
    clean_sales, cleaning_report = clean_sales_data(raw_sales, sku_catalog)
    abc_xyz_df = compute_abc_xyz(clean_sales)

    # Phase 2: Complete Panel, Features, Baselines vs ML + Quantiles + Auto-Champion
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
        fixed_order_cost=resolved_order_cost,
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
        "fixed_order_cost": resolved_order_cost,
        "test_days": resolved_test_days,
        "n_skus": int(sku_catalog["sku_id"].nunique()),
        "n_days": total_days,
    }
