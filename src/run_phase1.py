"""End-to-end runner for SmartStock AI Phase 1."""

from __future__ import annotations

import json
from pathlib import Path

from src.analytics.abc_xyz import build_abc_xyz_matrix, compute_abc_xyz
from src.analytics.visualize_phase1 import plot_abc_pareto, plot_abc_xyz_heatmap
from src.data.clean_data import clean_sales_data
from src.data.generate_dataset import generate_retail_dataset
from src.data.warehouse import get_category_kpis, load_to_sqlite


def run_phase1(base_dir: Path | None = None) -> dict:
    """Execute the full Phase 1 pipeline and return summary artifacts."""
    root = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent.parent
    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed"
    figures_dir = root / "reports" / "figures"

    processed_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate raw dataset
    raw_sales, sku_catalog = generate_retail_dataset(raw_dir, n_skus=50, n_days=730, seed=42)

    # 2. Clean sales data
    clean_sales, cleaning_report = clean_sales_data(raw_sales, sku_catalog)
    clean_sales.to_csv(processed_dir / "clean_sales.csv", index=False)
    with open(processed_dir / "cleaning_report.json", "w", encoding="utf-8") as f:
        json.dump(cleaning_report, f, indent=2)

    # 3. Load into SQLite warehouse & compute SQL KPIs
    db_path = processed_dir / "smartstock.db"
    load_to_sqlite(clean_sales, sku_catalog, db_path)
    category_kpis = get_category_kpis(db_path)

    # 4. ABC-XYZ segmentation
    abc_xyz_df = compute_abc_xyz(clean_sales)
    abc_xyz_df.to_csv(processed_dir / "abc_xyz_results.csv", index=False)
    matrix_df = build_abc_xyz_matrix(abc_xyz_df)

    # 5. Visualizations
    pareto_path = figures_dir / "01_abc_pareto_curve.png"
    heatmap_path = figures_dir / "02_abc_xyz_heatmap.png"
    plot_abc_pareto(abc_xyz_df, pareto_path)
    plot_abc_xyz_heatmap(abc_xyz_df, heatmap_path)

    return {
        "cleaning_report": cleaning_report,
        "category_kpis": category_kpis,
        "abc_xyz_df": abc_xyz_df,
        "matrix_df": matrix_df,
        "pareto_path": pareto_path,
        "heatmap_path": heatmap_path,
        "db_path": db_path,
    }


def main() -> None:
    """CLI entry point for Phase 1."""
    results = run_phase1()

    print("=== SmartStock AI — Phase 1 Summary ===")
    print("\n1. Data Cleaning Report:")
    for key, val in results["cleaning_report"].items():
        print(f"   - {key}: {val:,}")

    print("\n2. Category KPIs (via SQLite SQL):")
    print(results["category_kpis"].to_string(index=False))

    print("\n3. ABC-XYZ Segmentation Matrix:")
    print(results["matrix_df"].to_string(index=False))

    abc_counts = results["abc_xyz_df"]["abc_class"].value_counts().to_dict()
    print(f"\n4. ABC SKU Counts: {abc_counts}")
    print(f"   Charts saved to: {results['pareto_path']} & {results['heatmap_path']}")


if __name__ == "__main__":
    main()
