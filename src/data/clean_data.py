"""Data cleaning pipeline for raw retail sales data."""

from __future__ import annotations

import pandas as pd


def clean_sales_data(
    raw_sales: pd.DataFrame,
    sku_catalog: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean raw sales records and enrich with catalog attributes.

    Args:
        raw_sales: Raw daily sales DataFrame.
        sku_catalog: Reference SKU catalog DataFrame.

    Returns:
        Tuple of ``(clean_df, cleaning_report)`` where ``cleaning_report`` tracks
        each defect category resolved.
    """
    df = raw_sales.copy()
    raw_rows = int(len(df))

    # 1. Normalize date to ISO YYYY-MM-DD and sort deterministically
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df.sort_values(["date", "sku_id"]).reset_index(drop=True)

    # 2. Deduplicate (date, sku_id), keeping the latest record
    before_dups = len(df)
    df = df.drop_duplicates(subset=["date", "sku_id"], keep="last").reset_index(drop=True)
    duplicates_removed = int(before_dups - len(df))

    # 3. Filter invalid SKUs not present in the catalog
    valid_skus = set(sku_catalog["sku_id"].astype(str))
    before_sku = len(df)
    df = df[df["sku_id"].astype(str).isin(valid_skus)].reset_index(drop=True)
    invalid_sku_removed = int(before_sku - len(df))

    # 4. Separate and remove negative units_sold (customer returns)
    returns_mask = df["units_sold"].notna() & (df["units_sold"] < 0)
    returns_removed = int(returns_mask.sum())
    df = df[~returns_mask].reset_index(drop=True)

    # 5. Impute missing units_sold with 0.0
    missing_mask = df["units_sold"].isna()
    missing_units_filled = int(missing_mask.sum())
    df["units_sold"] = df["units_sold"].fillna(0.0).astype(float)

    # 6. Cap extreme per-SKU outliers above mean + 6 * std (when std > 0 and units_sold > 20)
    sku_stats = df.groupby("sku_id")["units_sold"].agg(["mean", "std"]).reset_index()
    df = df.merge(sku_stats, on="sku_id", how="left")
    upper_bound = (df["mean"] + 6.0 * df["std"]).round()
    outlier_mask = (df["std"] > 0) & (df["units_sold"] > 20) & (df["units_sold"] > upper_bound)
    outliers_capped = int(outlier_mask.sum())
    df.loc[outlier_mask, "units_sold"] = upper_bound.loc[outlier_mask]
    df = df.drop(columns=["mean", "std"])

    # 7. Enrich with catalog attributes and compute revenue & gross profit
    catalog_cols = sku_catalog[["sku_id", "sku_name", "category", "unit_cost"]].drop_duplicates("sku_id")
    df = df.merge(catalog_cols, on="sku_id", how="left")
    df["promo_flag"] = df["promo_flag"].fillna(0).astype(int)
    df["unit_price"] = df["unit_price"].astype(float)
    df["revenue"] = (df["units_sold"] * df["unit_price"]).round(2)
    df["gross_profit"] = (df["units_sold"] * (df["unit_price"] - df["unit_cost"])).round(2)

    df = df.sort_values(["date", "sku_id"]).reset_index(drop=True)

    cleaning_report: dict[str, int] = {
        "raw_rows": raw_rows,
        "duplicates_removed": duplicates_removed,
        "invalid_sku_removed": invalid_sku_removed,
        "returns_removed": returns_removed,
        "missing_units_filled": missing_units_filled,
        "outliers_capped": outliers_capped,
        "clean_rows": int(len(df)),
    }
    return df, cleaning_report
