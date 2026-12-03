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


def train_quantile_forecasts(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    quantiles: tuple[float, ...] = (0.50, 0.90, 0.95),
    random_state: int = 42,
) -> pd.DataFrame:
    """Train quantile HistGradientBoosting models with non-crossing monotonic bounds."""
    preds: dict[str, np.ndarray] = {}
    for q in quantiles:
        q_model = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q,
            max_iter=180,
            learning_rate=0.05,
            max_depth=7,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=random_state,
        )
        q_model.fit(train_df[FEATURE_COLUMNS], train_df["units_sold"])
        col_name = f"pred_q{int(round(q * 100))}"
        preds[col_name] = np.clip(q_model.predict(test_df[FEATURE_COLUMNS]), a_min=0.0, a_max=None)

    out_df = pd.DataFrame(preds, index=test_df.index)
    # Enforce monotonic non-crossing quantiles
    if {"pred_q50", "pred_q90"}.issubset(out_df.columns):
        out_df["pred_q90"] = np.maximum(out_df["pred_q90"], out_df["pred_q50"])
    if {"pred_q90", "pred_q95"}.issubset(out_df.columns):
        out_df["pred_q95"] = np.maximum(out_df["pred_q95"], out_df["pred_q90"])
    return out_df


def select_auto_champion_per_sku(
    train_df: pd.DataFrame,
    test_preds_df: pd.DataFrame,
    val_days: int = 30,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select the lowest-MAE model per SKU on a leakage-free internal validation split."""
    tr = train_df.copy()
    tr["date"] = pd.to_datetime(tr["date"])
    train_span_days = int((tr["date"].max() - tr["date"].min()).days) + 1
    effective_val_days = min(val_days, max(7, train_span_days // 4))
    val_cutoff = tr["date"].max() - pd.Timedelta(days=effective_val_days - 1)

    inner_train = tr[tr["date"] < val_cutoff].copy()
    val_df = tr[tr["date"] >= val_cutoff].copy()

    val_preds = predict_baselines(val_df)
    ml_model = HistGradientBoostingRegressor(
        max_iter=250,
        learning_rate=0.05,
        max_depth=8,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=random_state,
    )
    ml_model.fit(inner_train[FEATURE_COLUMNS], inner_train["units_sold"])
    val_preds["pred_ml"] = np.clip(ml_model.predict(val_df[FEATURE_COLUMNS]), a_min=0.0, a_max=None)

    candidate_cols = {
        "Seasonal Naive (Lag-7)": "pred_seasonal_naive",
        "Moving Average (7-Day)": "pred_ma7",
        "Moving Average (28-Day)": "pred_ma28",
        "ML (HistGradientBoosting)": "pred_ml",
    }

    champ_rows: list[dict] = []
    sku_to_col: dict[str, str] = {}
    sku_to_name: dict[str, str] = {}

    for sku_id, grp in val_preds.groupby("sku_id", sort=True):
        best_name = "ML (HistGradientBoosting)"
        best_col = "pred_ml"
        best_mae = float("inf")
        y_val = grp["units_sold"].to_numpy(dtype=float)

        for name, col in candidate_cols.items():
            mae = float(np.mean(np.abs(y_val - grp[col].to_numpy(dtype=float))))
            if mae < best_mae:
                best_mae = mae
                best_name = name
                best_col = col

        sku_to_col[str(sku_id)] = best_col
        sku_to_name[str(sku_id)] = best_name
        champ_rows.append(
            {
                "sku_id": str(sku_id),
                "champion_model": best_name,
                "val_mae": round(best_mae, 4),
            }
        )

    out_test = test_preds_df.copy()
    out_test["champion_model"] = out_test["sku_id"].astype(str).map(sku_to_name).fillna("ML (HistGradientBoosting)")
    out_test["pred_champion"] = [
        float(row[sku_to_col.get(str(row["sku_id"]), "pred_ml")])
        for _, row in out_test.iterrows()
    ]
    sku_champion_df = pd.DataFrame(champ_rows)
    return out_test, sku_champion_df
