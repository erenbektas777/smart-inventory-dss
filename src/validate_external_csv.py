"""Automated 5-point engineering sanity-check validator for external retail CSVs."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from src.assistant.ops_assistant import answer_operations_question
from src.data.custom_upload import (
    adapt_uploaded_csv,
    auto_detect_columns,
    read_csv_resilient,
    run_custom_pipeline,
)
from src.inventory.policy import calculate_safety_stock


def validate_external_dataset(
    csv_path: Path,
    max_skus: int = 30,
    n_simulations: int = 80,
    export_sample_path: Path | None = None,
) -> dict:
    """Run full pipeline + 5 engineering sanity checks on an external sales CSV."""
    csv_path = Path(csv_path)
    raw_df = read_csv_resilient(csv_path)
    col_map = auto_detect_columns(raw_df)

    daily_sales, sku_catalog = adapt_uploaded_csv(
        raw_df,
        col_map=col_map,
        max_skus=max_skus,
    )

    if export_sample_path is not None:
        export_sample_path = Path(export_sample_path)
        export_sample_path.parent.mkdir(parents=True, exist_ok=True)
        sku_col = col_map["sku_id"]
        keep_skus = set(sku_catalog["sku_id"].astype(str))
        sample_raw = raw_df[raw_df[sku_col].astype(str).str.strip().isin(keep_skus)].copy()
        sample_raw.to_csv(export_sample_path, index=False)

    res = run_custom_pipeline(daily_sales, sku_catalog, n_simulations=n_simulations)

    checks: list[dict] = []

    # Check 1: Data & Span Audit
    c1_pass = (
        res["n_skus"] > 0
        and res["n_days"] >= 45
        and res["cleaning_report"]["clean_rows"] > 0
    )
    checks.append(
        {
            "check": "1. Data & Span Audit",
            "passed": bool(c1_pass),
            "detail": f"{res['n_skus']} SKUs, {res['n_days']} days, {res['cleaning_report']['clean_rows']:,} clean daily rows",
        }
    )

    # Check 2: ABC Pareto Cross-Check (against cleaned sales)
    abc_df = res["abc_xyz"]
    clean_df = res["clean_sales"]
    rev_share_sum = float(abc_df["revenue_share"].sum() * 100.0)
    top3_abc = abc_df.sort_values("total_revenue", ascending=False)["sku_id"].head(3).tolist()
    direct_rev = (
        clean_df.groupby("sku_id", as_index=False)["revenue"]
        .sum()
        .sort_values("revenue", ascending=False)
    )
    top3_direct = direct_rev["sku_id"].head(3).tolist()
    c2_pass = abs(rev_share_sum - 100.0) < 0.1 and top3_abc == top3_direct
    checks.append(
        {
            "check": "2. ABC Pareto Cross-Check",
            "passed": bool(c2_pass),
            "detail": f"Revenue sum={rev_share_sum:.2f}%, Top 3 match={top3_abc}",
        }
    )

    # Check 3: Forecast Realism & Anti-Leakage
    comp = res["model_comp"].set_index("model")
    ml_wape = float(comp.loc["ML (HistGradientBoosting)", "wape_pct"])
    naive_wape = float(comp.loc["Seasonal Naive (Lag-7)", "wape_pct"])
    c3_pass = (ml_wape < naive_wape) and (ml_wape > 2.0)
    checks.append(
        {
            "check": "3. Forecast Realism & Anti-Leakage",
            "passed": bool(c3_pass),
            "detail": f"ML WAPE={ml_wape:.2f}% < Naive WAPE={naive_wape:.2f}% (no 0% leakage)",
        }
    )

    # Check 4: Safety Stock Monotonicity / Sensitivity
    top_sku_id = top3_abc[0]
    p_row = res["policies"][res["policies"]["sku_id"] == top_sku_id].iloc[0]
    ss_85 = calculate_safety_stock(
        float(p_row["train_mean_demand"]),
        float(p_row["train_std_demand"]),
        float(p_row["lead_time_mean_days"]),
        float(p_row["lead_time_std_days"]),
        0.85,
    )
    ss_98 = calculate_safety_stock(
        float(p_row["train_mean_demand"]),
        float(p_row["train_std_demand"]),
        float(p_row["lead_time_mean_days"]),
        float(p_row["lead_time_std_days"]),
        0.98,
    )
    ss_lt_shock = calculate_safety_stock(
        float(p_row["train_mean_demand"]),
        float(p_row["train_std_demand"]),
        float(p_row["lead_time_mean_days"]) + 3.0,
        float(p_row["lead_time_std_days"]),
        0.95,
    )
    ss_lt_base = calculate_safety_stock(
        float(p_row["train_mean_demand"]),
        float(p_row["train_std_demand"]),
        float(p_row["lead_time_mean_days"]),
        float(p_row["lead_time_std_days"]),
        0.95,
    )
    c4_pass = (ss_98 > ss_85) and (ss_lt_shock > ss_lt_base)
    checks.append(
        {
            "check": "4. Safety Stock Monotonicity",
            "passed": bool(c4_pass),
            "detail": f"{top_sku_id}: SS(98%)={ss_98:.1f} > SS(85%)={ss_85:.1f}; SS(+3d LT)={ss_lt_shock:.1f} > {ss_lt_base:.1f}",
        }
    )

    # Check 5: Dashboard <-> AI Assistant Consistency
    smart_row = res["portfolio_summary"][res["portfolio_summary"]["policy"] == "SmartStock AI"].iloc[0]
    expected_savings_str = f"{smart_row['cost_savings']:,.2f}"
    ai_resp = answer_operations_question(
        question="How much cost savings did we achieve?",
        policies_df=res["policies"],
        sim_df=res["sim_results"],
        portfolio_summary_df=res["portfolio_summary"],
        forecast_summary_df=res["forecast_summary"],
        use_llm=False,
    )
    c5_pass = expected_savings_str in ai_resp["answer"]
    checks.append(
        {
            "check": "5. Dashboard <-> AI Consistency",
            "passed": bool(c5_pass),
            "detail": f"Savings '{expected_savings_str}' verified in AI Assistant response",
        }
    )

    return {
        "raw_rows": int(len(raw_df)),
        "col_map": col_map,
        "pipeline_results": res,
        "checks": checks,
        "all_passed": all(c["passed"] for c in checks),
    }


def main() -> None:
    """CLI entry point for external CSV validation."""
    if len(sys.argv) < 2:
        print("Usage: python3 -m src.validate_external_csv <path_to_csv> [export_sample_csv]")
        sys.exit(1)

    csv_path = Path(sys.argv[1])
    export_path = Path(sys.argv[2]) if len(sys.argv) >= 3 else None

    report = validate_external_dataset(csv_path, max_skus=30, n_simulations=80, export_sample_path=export_path)
    res = report["pipeline_results"]

    print("=== SmartStock AI — External CSV 5-Point Validation ===")
    print(f"File: {csv_path} ({report['raw_rows']:,} raw rows)")
    print(f"Auto-detected columns: {report['col_map']}")
    print("\nSanity Checks:")
    for chk in report["checks"]:
        status = "PASS" if chk["passed"] else "FAIL"
        print(f"  [{status}] {chk['check']}: {chk['detail']}")

    print("\nForecast Model Comparison:")
    print(res["model_comp"].to_string(index=False))

    print("\nPortfolio Simulation Summary:")
    print(res["portfolio_summary"].to_string(index=False))

    if not report["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
