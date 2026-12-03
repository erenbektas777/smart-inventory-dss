"""Complete daily panel construction and leakage-free feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_complete_daily_panel(
    clean_sales: pd.DataFrame,
    sku_catalog: pd.DataFrame,
) -> pd.DataFrame:
    """Build a complete calendar-date x SKU daily panel with zero-filled missing days."""
    sales = clean_sales.copy()
    sales["date"] = pd.to_datetime(sales["date"])

    all_dates = pd.date_range(start=sales["date"].min(), end=sales["date"].max(), freq="D")
    all_skus = sorted(sku_catalog["sku_id"].astype(str).unique())

    grid = pd.MultiIndex.from_product([all_skus, all_dates], names=["sku_id", "date"]).to_frame(index=False)

    sales_subset = sales[["sku_id", "date", "units_sold", "promo_flag"]].copy()
    panel = grid.merge(sales_subset, on=["sku_id", "date"], how="left")
    panel["units_sold"] = panel["units_sold"].fillna(0.0).astype(float)
    panel["promo_flag"] = panel["promo_flag"].fillna(0).astype(int)

    catalog_cols = sku_catalog[["sku_id", "sku_name", "category", "unit_price", "unit_cost"]].drop_duplicates("sku_id")
    panel = panel.merge(catalog_cols, on="sku_id", how="left")
    panel = panel.sort_values(["sku_id", "date"]).reset_index(drop=True)
    return panel


def create_forecast_features(panel_df: pd.DataFrame) -> pd.DataFrame:
    """Create leakage-free calendar, lag, rolling, and categorical features."""
    df = panel_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["sku_id", "date"]).reset_index(drop=True)

    # Calendar features
    df["day_of_week"] = df["date"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 4).astype(int)
    df["month"] = df["date"].dt.month
    df["day_of_year"] = df["date"].dt.dayofyear
    df["sin_doy"] = np.sin(2.0 * np.pi * df["day_of_year"] / 365.0)
    df["cos_doy"] = np.cos(2.0 * np.pi * df["day_of_year"] / 365.0)

    # Per-SKU lag features (strictly past values)
    grouped_units = df.groupby("sku_id", sort=False)["units_sold"]
    for lag in (1, 7, 14, 28):
        df[f"lag_{lag}"] = grouped_units.shift(lag)

    # Per-SKU rolling statistics (shift(1) BEFORE rolling to prevent leakage)
    shifted_units = grouped_units.shift(1)
    df["rolling_mean_7"] = shifted_units.groupby(df["sku_id"]).transform(
        lambda s: s.rolling(window=7, min_periods=7).mean()
    )
    df["rolling_std_7"] = shifted_units.groupby(df["sku_id"]).transform(
        lambda s: s.rolling(window=7, min_periods=7).std()
    ).fillna(0.0)
    df["rolling_mean_28"] = shifted_units.groupby(df["sku_id"]).transform(
        lambda s: s.rolling(window=28, min_periods=28).mean()
    )
    df["rolling_std_28"] = shifted_units.groupby(df["sku_id"]).transform(
        lambda s: s.rolling(window=28, min_periods=28).std()
    ).fillna(0.0)

    # Deterministic categorical integer codes
    sku_map = {sku: i for i, sku in enumerate(sorted(df["sku_id"].unique()))}
    cat_map = {cat: i for i, cat in enumerate(sorted(df["category"].unique()))}
    df["sku_code"] = df["sku_id"].map(sku_map).astype(int)
    df["category_code"] = df["category"].map(cat_map).astype(int)

    # Drop initial 28-day warm-up period where lag_28 is NaN
    df = df.dropna(subset=["lag_28"]).reset_index(drop=True)
    return df


def temporal_train_test_split(
    featured_df: pd.DataFrame,
    test_days: int = 60,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split featured panel chronologically into train and test windows."""
    df = featured_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    max_date = df["date"].max()
    cutoff_date = max_date - pd.Timedelta(days=test_days - 1)

    train_df = df[df["date"] < cutoff_date].copy()
    test_df = df[df["date"] >= cutoff_date].copy()
    return train_df, test_df
