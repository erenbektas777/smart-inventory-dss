"""Publication-ready Phase 3 visualizations for inventory optimization."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_policy_cost_comparison(portfolio_summary_df: pd.DataFrame, output_path: Path) -> None:
    """Plot stacked cost breakdown comparing Static Baseline vs SmartStock AI."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = portfolio_summary_df.copy()
    policies = df["policy"].tolist()
    holding = df["holding_cost"].to_numpy() / 1000.0
    stockout = df["stockout_cost"].to_numpy() / 1000.0
    ordering = df["ordering_cost"].to_numpy() / 1000.0
    totals = df["total_cost"].to_numpy() / 1000.0

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    x = np.arange(len(policies))
    width = 0.45

    ax.bar(x, holding, width, label="Holding Cost", color="#1f77b4")
    ax.bar(x, stockout, width, bottom=holding, label="Stockout Penalty Cost", color="#d62728")
    ax.bar(x, ordering, width, bottom=holding + stockout, label="Ordering Cost", color="#ff7f0e")

    for i, total in enumerate(totals):
        ax.text(i, total + max(totals) * 0.02, f"{total:,.1f}k", ha="center", va="bottom", fontweight="bold", fontsize=11)

    smart_row = df[df["policy"] == "SmartStock AI"].iloc[0]
    reduction_pct = float(smart_row["cost_reduction_pct"])
    ax.set_title(
        f"60-Day Portfolio Cost Comparison (SmartStock AI: {reduction_pct:+.1f}% Cost Change)",
        fontsize=12.5,
        fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(policies, fontsize=11)
    ax.set_ylabel("Total Cost (Thousands)", fontsize=11)
    ax.set_ylim(0, max(totals) * 1.18)
    ax.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_inventory_trajectory(
    sku_meta: dict,
    static_traj: dict,
    smart_traj: dict,
    static_rop: float,
    smart_rop: float,
    output_path: Path,
) -> None:
    """Plot 60-day on-hand inventory trajectory for Static Baseline vs SmartStock AI."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.5), sharex=True, sharey=True)

    panels = [
        ("Static Baseline", static_traj, static_rop, "#ff7f0e"),
        ("SmartStock AI (Dynamic SS + ROP)", smart_traj, smart_rop, "#2ca02c"),
    ]

    for ax, (title, traj, rop, color) in zip(axes, panels):
        days = np.array(traj["day"])
        on_hand = np.array(traj["on_hand"])
        unmet = np.array(traj["unmet"])

        ax.plot(days, on_hand, color=color, linewidth=2.0, label="On-Hand Inventory")
        ax.axhline(rop, color="#1f77b4", linestyle="--", linewidth=1.4, label=f"Reorder Point (ROP={rop:.0f})")

        stockout_mask = unmet > 0
        if stockout_mask.any():
            ax.scatter(
                days[stockout_mask],
                on_hand[stockout_mask],
                color="#d62728",
                zorder=5,
                s=45,
                label="Stockout Day",
            )

        ax.set_title(
            f"{sku_meta['sku_id']} — {sku_meta['sku_name']} [{sku_meta['abc_xyz_class']}] | {title}",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_ylabel("Units on Hand", fontsize=10)
        ax.legend(loc="upper right", frameon=True)

    axes[-1].set_xlabel("Simulation Day (60-Day Test Horizon)", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
