"""Retail demand forecasting evaluation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def evaluate_forecasts(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Compute MAE, RMSE, WAPE (%), and Bias (%) with zero-demand guards."""
    actual = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)

    errors = pred - actual
    abs_errors = np.abs(errors)

    mae = float(np.mean(abs_errors))
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    total_actual = float(np.sum(actual))
    total_abs_error = float(np.sum(abs_errors))

    if total_actual == 0.0:
        wape_pct = 0.0 if total_abs_error == 0.0 else float("inf")
        bias_pct = 0.0
    else:
        wape_pct = 100.0 * total_abs_error / total_actual
        bias_pct = 100.0 * float(np.sum(errors)) / total_actual

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "wape_pct": wape_pct if wape_pct == float("inf") else round(wape_pct, 4),
        "bias_pct": round(bias_pct, 4),
    }


def evaluate_by_group(
    df: pd.DataFrame,
    pred_col: str,
    group_col: str,
    target_col: str = "units_sold",
) -> pd.DataFrame:
    """Evaluate forecast metrics grouped by a categorical column."""
    records: list[dict] = []
    for group_val, group_df in df.groupby(group_col, sort=True):
        metrics = evaluate_forecasts(group_df[target_col], group_df[pred_col])
        records.append(
            {
                group_col: group_val,
                "n_rows": int(len(group_df)),
                "total_actual": round(float(group_df[target_col].sum()), 2),
                **metrics,
            }
        )
    return pd.DataFrame(records)


def compute_quantile_coverage(
    y_true: np.ndarray | pd.Series,
    y_upper: np.ndarray | pd.Series,
) -> float:
    """Compute empirical percentage of actuals falling at or below an upper quantile bound."""
    actual = np.asarray(y_true, dtype=float)
    upper = np.asarray(y_upper, dtype=float)
    if len(actual) == 0:
        return 0.0
    covered = actual <= (upper + 1e-9)
    return round(float(100.0 * np.mean(covered)), 2)
