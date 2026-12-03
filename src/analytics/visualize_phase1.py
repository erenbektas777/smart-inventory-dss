"""Publication-ready Phase 1 visualizations for ABC-XYZ inventory analysis."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_abc_pareto(abc_xyz_df: pd.DataFrame, output_path: Path) -> None:
    """Plot ABC Pareto bar and cumulative revenue curve."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = abc_xyz_df.sort_values("total_revenue", ascending=False).reset_index(drop=True)
    x = np.arange(1, len(df) + 1)
    color_map = {"A": "#1f77b4", "B": "#ff7f0e", "C": "#7f7f7f"}
    bar_colors = [color_map.get(c, "#7f7f7f") for c in df["abc_class"]]

    sns.set_theme(style="whitegrid")
    fig, ax1 = plt.subplots(figsize=(11, 5.5))

    ax1.bar(x, df["total_revenue"] / 1000.0, color=bar_colors, alpha=0.85, label="SKU Revenue (k)")
    ax1.set_xlabel("SKU Rank (Sorted by Revenue Descending)", fontsize=11)
    ax1.set_ylabel("Total Revenue (Thousands)", fontsize=11, color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")

    ax2 = ax1.twinx()
    cum_pct = df["cumulative_revenue_share"] * 100.0
    ax2.plot(x, cum_pct, color="#d62728", linewidth=2.2, marker="o", markersize=3, label="Cumulative Revenue %")
    ax2.axhline(80, color="#1f77b4", linestyle="--", linewidth=1.2, alpha=0.8, label="80% Threshold (Class A)")
    ax2.axhline(95, color="#ff7f0e", linestyle="--", linewidth=1.2, alpha=0.8, label="95% Threshold (Class B)")
    ax2.set_ylabel("Cumulative Revenue Share (%)", fontsize=11, color="#d62728")
    ax2.set_ylim(0, 105)
    ax2.tick_params(axis="y", labelcolor="#d62728")

    plt.title("ABC Inventory Analysis — Pareto Revenue Concentration (50 SKUs)", fontsize=13, fontweight="bold")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="center right", frameon=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_abc_xyz_heatmap(abc_xyz_df: pd.DataFrame, output_path: Path) -> None:
    """Plot a 3x3 ABC-XYZ heatmap showing SKU counts and revenue shares."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = ["A", "B", "C"]
    cols = ["X", "Y", "Z"]

    count_matrix = np.zeros((3, 3), dtype=int)
    rev_matrix = np.zeros((3, 3), dtype=float)
    annot_matrix = np.empty((3, 3), dtype=object)

    for i, abc in enumerate(rows):
        for j, xyz in enumerate(cols):
            subset = abc_xyz_df[(abc_xyz_df["abc_class"] == abc) & (abc_xyz_df["xyz_class"] == xyz)]
            cnt = int(len(subset))
            rev_pct = float(subset["revenue_share"].sum() * 100.0)
            count_matrix[i, j] = cnt
            rev_matrix[i, j] = rev_pct
            annot_matrix[i, j] = f"{abc}{xyz}\n{cnt} SKUs\n({rev_pct:.1f}% rev)"

    sns.set_theme(style="white")
    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    sns.heatmap(
        rev_matrix,
        annot=annot_matrix,
        fmt="",
        cmap="YlGnBu",
        linewidths=1.5,
        linecolor="white",
        xticklabels=["X (Stable, CV ≤ 0.5)", "Y (Moderate, 0.5 < CV ≤ 1.0)", "Z (Erratic, CV > 1.0)"],
        yticklabels=["A (Top ~80% Rev)", "B (Next ~15% Rev)", "C (Bottom ~5% Rev)"],
        cbar_kws={"label": "Share of Total Revenue (%)"},
        ax=ax,
    )
    ax.set_title("ABC-XYZ Inventory Segmentation Matrix", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Demand Volatility Class (XYZ)", fontsize=11)
    ax.set_ylabel("Revenue Importance Class (ABC)", fontsize=11)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
