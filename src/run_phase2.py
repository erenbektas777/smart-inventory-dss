"""End-to-end runner for SmartStock AI Phase 2 (Demand Forecasting)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.forecasting.features import (
    build_complete_daily_panel,
    create_forecast_features,
    temporal_train_test_split,
)
from src.forecasting.metrics import evaluate_by_group, evaluate_forecasts
from src.forecasting.models import (
    predict_baselines,
    select_auto_champion_per_sku,
    train_and_predict_ml,
    train_quantile_forecasts,
)
from src.forecasting.visualize_phase2 import (
    plot_actual_vs_forecast,
    plot_feature_importance,
    plot_model_comparison,
)


def _select_sample_skus(abc_xyz_df: pd.DataFrame) -> list[str]:
    """Pick 2 contrasting SKUs: top-revenue A SKU and top-revenue AZ/AY SKU."""
    sorted_df = abc_xyz_df.sort_values("total_revenue", ascending=False)
    top_a = str(sorted_df[sorted_df["abc_class"] == "A"]["sku_id"].iloc[0])

    volatile_candidates = sorted_df[
        (sorted_df["abc_xyz_class"].isin(["AZ", "AY"])) & (sorted_df["sku_id"] != top_a)
    ]
    if len(volatile_candidates) > 0:
        second_sku = str(volatile_candidates["sku_id"].iloc[0])
    else:
        second_sku = str(sorted_df[sorted_df["sku_id"] != top_a]["sku_id"].iloc[0])
    return [top_a, second_sku]


def run_phase2(base_dir: Path | None = None, test_days: int = 60) -> dict:
    """Execute Phase 2 forecasting pipeline and save evaluation artifacts."""
    root = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent.parent
    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed"
    figures_dir = root / "reports" / "figures"

    processed_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Phase 1 outputs
    clean_sales = pd.read_csv(processed_dir / "clean_sales.csv")
    sku_catalog = pd.read_csv(raw_dir / "sku_catalog.csv")
    abc_xyz_df = pd.read_csv(processed_dir / "abc_xyz_results.csv")

    # 2. Build complete daily panel, leakage-free features, and temporal split
    panel_df = build_complete_daily_panel(clean_sales, sku_catalog)
    featured_df = create_forecast_features(panel_df)
    train_df, test_df = temporal_train_test_split(featured_df, test_days=test_days)

    # 3. Baselines, ML, Quantiles, and Auto-Champion
    test_preds = predict_baselines(test_df)
    ml_preds, _, importance_df = train_and_predict_ml(train_df, test_df, random_state=42)
    test_preds["pred_ml"] = ml_preds

    quantile_df = train_quantile_forecasts(train_df, test_df, random_state=42)
    for col in quantile_df.columns:
        test_preds[col] = quantile_df[col].to_numpy()

    test_preds, sku_champions_df = select_auto_champion_per_sku(train_df, test_preds, val_days=30, random_state=42)

    # 4. Merge ABC-XYZ segments
    seg_cols = abc_xyz_df[["sku_id", "abc_class", "xyz_class", "abc_xyz_class"]].drop_duplicates("sku_id")
    test_preds = test_preds.merge(seg_cols, on="sku_id", how="left")

    # 5. Evaluate all models overall and by ABC class
    model_cols = {
        "Seasonal Naive (Lag-7)": "pred_seasonal_naive",
        "Moving Average (7-Day)": "pred_ma7",
        "Moving Average (28-Day)": "pred_ma28",
        "ML (HistGradientBoosting)": "pred_ml",
        "Auto-Champion (Per-SKU)": "pred_champion",
    }
    comp_rows = [
        {"model": name, **evaluate_forecasts(test_preds["units_sold"], test_preds[col])}
        for name, col in model_cols.items()
    ]
    model_comparison_df = pd.DataFrame(comp_rows).sort_values("wape_pct").reset_index(drop=True)

    abc_metrics_frames: list[pd.DataFrame] = []
    for name, col in model_cols.items():
        grp = evaluate_by_group(test_preds, pred_col=col, group_col="abc_class")
        grp.insert(0, "model", name)
        abc_metrics_frames.append(grp)
    metrics_by_abc_df = pd.concat(abc_metrics_frames, ignore_index=True)

    # 6. Per-SKU forecast summary (with residual std for Phase 3 Safety Stock)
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
    sku_summary_df = pd.DataFrame(sku_rows)

    # 7. Persist Phase 2 CSV outputs
    model_comparison_df.to_csv(processed_dir / "phase2_model_comparison.csv", index=False)
    metrics_by_abc_df.to_csv(processed_dir / "phase2_metrics_by_abc.csv", index=False)
    sku_summary_df.to_csv(processed_dir / "sku_forecast_summary.csv", index=False)
    test_preds.to_csv(processed_dir / "phase2_test_predictions.csv", index=False)
    importance_df.to_csv(processed_dir / "phase2_feature_importance.csv", index=False)
    sku_champions_df.to_csv(processed_dir / "phase2_sku_champions.csv", index=False)

    # 8. Generate Phase 2 charts
    sample_skus = _select_sample_skus(abc_xyz_df)
    comp_chart = figures_dir / "03_model_comparison_wape.png"
    sample_chart = figures_dir / "04_actual_vs_forecast_sample.png"
    imp_chart = figures_dir / "05_feature_importance.png"

    plot_model_comparison(model_comparison_df, comp_chart)
    plot_actual_vs_forecast(test_preds, sample_skus, sample_chart)
    plot_feature_importance(importance_df, imp_chart, top_n=10)

    return {
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "model_comparison_df": model_comparison_df,
        "metrics_by_abc_df": metrics_by_abc_df,
        "sku_summary_df": sku_summary_df,
        "importance_df": importance_df,
        "sample_skus": sample_skus,
        "comp_chart": comp_chart,
        "sample_chart": sample_chart,
        "imp_chart": imp_chart,
    }


def main() -> None:
    """CLI entry point for Phase 2."""
    res = run_phase2()
    print("=== SmartStock AI — Phase 2 Summary ===")
    print(f"Train rows: {res['train_rows']:,} | Test rows (60 days): {res['test_rows']:,}")

    print("\n1. Overall Model Comparison (60-Day Temporal Test):")
    print(res["model_comparison_df"].to_string(index=False))

    print("\n2. ML Model Breakdown by ABC Class:")
    ml_abc = res["metrics_by_abc_df"][res["metrics_by_abc_df"]["model"] == "ML (HistGradientBoosting)"]
    print(ml_abc.to_string(index=False))

    print("\n3. Top 5 Forecast Drivers (Permutation Importance):")
    print(res["importance_df"].head(5).to_string(index=False))


if __name__ == "__main__":
    main()
