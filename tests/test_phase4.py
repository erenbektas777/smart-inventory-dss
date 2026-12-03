"""Unit and integration tests for SmartStock AI Phase 4."""

from __future__ import annotations

import py_compile
from pathlib import Path

import pandas as pd

from src.assistant.ops_assistant import answer_operations_question

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def _load_real_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return (
        pd.read_csv(PROCESSED_DIR / "phase3_inventory_policies.csv"),
        pd.read_csv(PROCESSED_DIR / "phase3_simulation_results.csv"),
        pd.read_csv(PROCESSED_DIR / "phase3_portfolio_summary.csv"),
        pd.read_csv(PROCESSED_DIR / "sku_forecast_summary.csv"),
    )


def test_assistant_handles_all_intents_and_bilingual_queries() -> None:
    policies_df, sim_df, portfolio_df, forecast_df = _load_real_tables()

    queries = [
        ("Which 5 SKUs are most at risk if lead time increases?", "lead_time_risk"),
        ("Tedarik süresi gecikirse en riskli ürünler hangileri?", "lead_time_risk"),
        ("How much cost savings did we achieve?", "cost_savings"),
        ("Ne kadar maliyet tasarrufu sağladık?", "cost_savings"),
        ("Which SKUs need urgent reorder due to stockout?", "stockout_urgent"),
        ("Summarize forecast accuracy and WAPE.", "forecast_accuracy"),
        ("Give me an executive summary.", "executive_summary"),
    ]

    for query, expected_intent in queries:
        resp = answer_operations_question(
            question=query,
            policies_df=policies_df,
            sim_df=sim_df,
            portfolio_summary_df=portfolio_df,
            forecast_summary_df=forecast_df,
            use_llm=False,
        )
        assert resp["intent"] == expected_intent
        assert isinstance(resp["answer"], str) and len(resp["answer"]) > 20
        assert isinstance(resp["table"], pd.DataFrame) and len(resp["table"]) > 0


def test_assistant_lead_time_shock_increases_safety_stock() -> None:
    policies_df, sim_df, portfolio_df, forecast_df = _load_real_tables()
    resp = answer_operations_question(
        question="lead time delay risk",
        policies_df=policies_df,
        sim_df=sim_df,
        portfolio_summary_df=portfolio_df,
        forecast_summary_df=forecast_df,
        use_llm=False,
    )
    assert (resp["table"]["extra_safety_stock"] > 0).all()


def test_app_py_compiles_cleanly() -> None:
    app_path = BASE_DIR / "app.py"
    py_compile.compile(str(app_path), doraise=True)
