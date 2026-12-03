"""Statistical baseline models and ML demand forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

FEATURE_COLUMNS: list[str] = [
    "day_of_week",
    "is_weekend",
    "month",
    "sin_doy",
    "cos_doy",
    "promo_flag",
    "unit_price",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_std_7",
    "rolling_mean_28",
    "rolling_std_28",
    "sku_code",
    "category_code",
]


def predict_baselines(test_df: pd.DataFrame) -> pd.DataFrame:
    """Add non-negative statistical baseline forecasts to a copy of test_df."""
    df = test_df.copy()
    df["pred_seasonal_naive"] = df["lag_7"].clip(lower=0.0)
    df["pred_ma7"] = df["rolling_mean_7"].clip(lower=0.0)
    df["pred_ma28"] = df["rolling_mean_28"].clip(lower=0.0)
    return df


def train_and_predict_ml(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    random_state: int = 42,
) -> tuple[np.ndarray, HistGradientBoostingRegressor, pd.DataFrame]:
    """Train HistGradientBoostingRegressor and compute permutation feature importance."""
    model = HistGradientBoostingRegressor(
        max_iter=250,
        learning_rate=0.05,
        max_depth=8,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=random_state,
    )
    model.fit(train_df[FEATURE_COLUMNS], train_df["units_sold"])

    ml_preds = np.clip(model.predict(test_df[FEATURE_COLUMNS]), a_min=0.0, a_max=None)

    perm = permutation_importance(
        model,
        test_df[FEATURE_COLUMNS],
        test_df["units_sold"],
        n_repeats=5,
        random_state=random_state,
        scoring="neg_mean_absolute_error",
    )
    importance_df = (
        pd.DataFrame(
            {
                "feature": FEATURE_COLUMNS,
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    return ml_preds, model, importance_df
