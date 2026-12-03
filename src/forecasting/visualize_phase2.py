"""Publication-ready Phase 2 visualizations for demand forecasting."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.forecasting.metrics import evaluate_forecasts


def plot_model_comparison(model_summary_df: pd.DataFrame, output_path: Path) -> None:
    """Plot WAPE (%) comparison across baseline and ML models."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = model_summary_df.sort_values("wape_pct", ascending=True).reset_index(drop=True)
    colors = ["#2ca02c" if "ML" in m else "#7f7f7f" for m in df["model"]]

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(df["model"], df["wape_pct"], color=colors, alpha=0.9)

    for bar, val in zip(bars, df["wape_pct"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.5,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_title("Demand Forecasting Model Comparison — Overall WAPE (%)", fontsize=13, fontweight="bold")
    ax.set_ylabel("WAPE (%) — Lower is Better", fontsize=11)
    ax.set_ylim(0, max(df["wape_pct"]) * 1.18)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_actual_vs_forecast(
    test_preds_df: pd.DataFrame,
    sku_ids: list[str],
    output_path: Path,
) -> None:
    """Plot 60-day Actual vs MA-7 Baseline vs ML Forecast for selected SKUs."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(len(sku_ids), 1, figsize=(11.5, 4.2 * len(sku_ids)), sharex=False)
    if len(sku_ids) == 1:
        axes = [axes]

    for ax, sku_id in zip(axes, sku_ids):
        sub = test_preds_df[test_preds_df["sku_id"] == sku_id].sort_values("date")
        dates = pd.to_datetime(sub["date"])
        sku_name = sub["sku_name"].iloc[0]
        abc_xyz = sub["abc_xyz_class"].iloc[0] if "abc_xyz_class" in sub.columns else ""
        ml_wape = evaluate_forecasts(sub["units_sold"], sub["pred_ml"])["wape_pct"]

        ax.plot(dates, sub["units_sold"], label="Actual Demand", color="#1f77b4", linewidth=2.0)
        ax.plot(dates, sub["pred_ma7"], label="MA-7 Baseline", color="#ff7f0e", linestyle="--", linewidth=1.6)
        ax.plot(dates, sub["pred_ml"], label="ML (HistGBM)", color="#2ca02c", linewidth=2.0)

        ax.set_title(
            f"{sku_id} — {sku_name} [{abc_xyz}] | ML WAPE: {ml_wape:.1f}%",
            fontsize=11.5,
            fontweight="bold",
        )
        ax.set_ylabel("Daily Units Sold", fontsize=10)
        ax.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_feature_importance(
    importance_df: pd.DataFrame,
    output_path: Path,
    top_n: int = 10,
) -> None:
    """Plot horizontal bar chart of top-N permutation feature importances."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    top_df = importance_df.head(top_n).sort_values("importance_mean", ascending=True)

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.barh(top_df["feature"], top_df["importance_mean"], color="#1f77b4", alpha=0.88)
    ax.set_title(f"Top {len(top_df)} Forecast Drivers (Permutation Importance on Test MAE)", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Mean MAE Increase When Feature Permuted", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
