"""Dual-mode AI Operations Assistant: Gemini Text-to-SQL + Expanded Local Engine."""

from __future__ import annotations

import os
import re
import sqlite3

import pandas as pd

from src.inventory.budget_optimizer import optimize_budget_constrained_orders
from src.inventory.policy import calculate_safety_stock

FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(DROP|DELETE|INSERT|UPDATE|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM)\b",
    re.IGNORECASE,
)

CATEGORY_ALIASES: dict[str, str] = {
    "içecek": "beverages",
    "icecek": "beverages",
    "taze": "fresh",
    "süt": "fresh",
    "sut": "fresh",
    "atıştırmalık": "snacks",
    "atistirmalik": "snacks",
    "kişisel bakım": "personal care",
    "kisisel bakim": "personal care",
    "temel gıda": "pantry",
    "temel gida": "pantry",
}


def validate_readonly_sql(sql: str) -> str:
    """Validate that a SQL string is a single read-only SELECT or WITH query."""
    cleaned = sql.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    cleaned = cleaned.rstrip(";").strip()

    if not cleaned:
        raise ValueError("SQL query is empty.")
    if ";" in cleaned:
        raise ValueError("Multiple SQL statements are not allowed.")
    upper = cleaned.upper()
    if not (upper.startswith("SELECT") or upper.startswith("WITH")):
        raise ValueError("Only SELECT or WITH read-only queries are allowed.")
    if FORBIDDEN_SQL_PATTERN.search(cleaned):
        raise ValueError("Mutating or administrative SQL keywords are forbidden.")
    return cleaned


def execute_readonly_sql_on_dfs(
    sql: str,
    policies_df: pd.DataFrame,
    sim_df: pd.DataFrame,
    portfolio_summary_df: pd.DataFrame,
    forecast_summary_df: pd.DataFrame,
) -> tuple[str, pd.DataFrame]:
    """Execute a validated read-only SQL query against in-memory portfolio tables."""
    clean_sql = validate_readonly_sql(sql)
    with sqlite3.connect(":memory:") as conn:
        policies_df.to_sql("policies", conn, index=False, if_exists="replace")
        sim_df.to_sql("sim_results", conn, index=False, if_exists="replace")
        portfolio_summary_df.to_sql("portfolio_summary", conn, index=False, if_exists="replace")
        forecast_summary_df.to_sql("forecast_summary", conn, index=False, if_exists="replace")
        result_df = pd.read_sql_query(clean_sql, conn)
    return clean_sql, result_df


def _run_gemini_text_to_sql(
    question: str,
    policies_df: pd.DataFrame,
    sim_df: pd.DataFrame,
    portfolio_summary_df: pd.DataFrame,
    forecast_summary_df: pd.DataFrame,
) -> dict | None:
    """Generate and execute a read-only SQLite query using Gemini if GEMINI_API_KEY is set."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None
    try:
        from google import genai  # type: ignore

        client = genai.Client(api_key=api_key)
        schema_desc = (
            "Tables in SQLite:\n"
            f"1. policies({', '.join(policies_df.columns)})\n"
            f"2. sim_results({', '.join(sim_df.columns)})\n"
            f"3. portfolio_summary({', '.join(portfolio_summary_df.columns)})\n"
            f"4. forecast_summary({', '.join(forecast_summary_df.columns)})\n"
        )
        sql_prompt = (
            "Write a single valid SQLite SELECT query (no markdown, no explanation, no semicolon) "
            "to answer the user's question using the schema below. Limit results to at most 20 rows.\n\n"
            f"{schema_desc}\nUser Question: {question}"
        )
        sql_resp = client.models.generate_content(model="gemini-2.5-flash", contents=sql_prompt)
        raw_sql = getattr(sql_resp, "text", "") or ""
        clean_sql, result_df = execute_readonly_sql_on_dfs(
            raw_sql, policies_df, sim_df, portfolio_summary_df, forecast_summary_df
        )
        display_df = result_df.head(50)

        summary_prompt = (
            "You are an Industrial Engineering Operations Assistant. Answer the user's question in the same "
            "language they used (Turkish or English), strictly grounded in the SQL result table below.\n\n"
            f"Question: {question}\n\nSQL Result:\n{display_df.to_string(index=False)}"
        )
        ans_resp = client.models.generate_content(model="gemini-2.5-flash", contents=summary_prompt)
        answer_text = (getattr(ans_resp, "text", "") or "").strip()
        if not answer_text:
            return None

        return {
            "intent": "text_to_sql",
            "mode": "gemini_text_to_sql",
            "answer": answer_text,
            "table": display_df,
            "sql": clean_sql,
        }
    except Exception:
        return None


def _match_sku_id(question: str, policies_df: pd.DataFrame) -> str | None:
    q_upper = question.upper()
    for sku_id in sorted(policies_df["sku_id"].astype(str).unique(), key=len, reverse=True):
        if len(sku_id) >= 2 and re.search(rf"\b{re.escape(sku_id.upper())}\b", q_upper):
            return sku_id
    return None


def _match_category(question: str, policies_df: pd.DataFrame) -> str | None:
    q_lower = question.lower()
    for alias, eng in CATEGORY_ALIASES.items():
        if alias in q_lower:
            q_lower = f"{q_lower} {eng}"
    for cat in policies_df["category"].astype(str).unique():
        cat_lower = cat.lower()
        tokens = [t for t in re.split(r"[\s&]+", cat_lower) if len(t) >= 4]
        if cat_lower in q_lower or any(t in q_lower for t in tokens):
            return cat
    return None


def _detect_local_intent(question: str, policies_df: pd.DataFrame) -> str:
    q = question.lower()
    if _match_sku_id(question, policies_df) is not None:
        return "sku_lookup"
    if any(k in q for k in ("budget", "moq", "bütçe", "butce", "kısıt", "kisit", "milp", "sermaye")):
        return "budget_moq"
    if _match_category(question, policies_df) is not None:
        return "category_analysis"
    if re.search(r"\b(AX|AY|AZ|BX|BY|BZ|CX|CY|CZ)\b", question, re.IGNORECASE):
        return "segment_analysis"
    if any(k in q for k in ("lead", "delay", "risk", "shock", "tedarik", "gecik", "riskli")):
        return "lead_time_risk"
    if any(k in q for k in ("saving", "cost", "roi", "tasarruf", "maliyet", "kar", "kâr")):
        return "cost_savings"
    if any(k in q for k in ("stockout", "fill", "urgent", "order", "yok sat", "acil", "sipariş", "siparis")):
        return "stockout_urgent"
    if any(k in q for k in ("forecast", "wape", "bias", "accuracy", "tahmin", "hata")):
        return "forecast_accuracy"
    return "executive_summary"


def answer_operations_question(
    question: str,
    policies_df: pd.DataFrame,
    sim_df: pd.DataFrame,
    portfolio_summary_df: pd.DataFrame,
    forecast_summary_df: pd.DataFrame,
    use_llm: bool = False,
) -> dict:
    """Answer an inventory/operations question via Gemini Text-to-SQL or expanded local analytics."""
    if use_llm:
        sql_result = _run_gemini_text_to_sql(
            question, policies_df, sim_df, portfolio_summary_df, forecast_summary_df
        )
        if sql_result is not None:
            return sql_result

    intent = _detect_local_intent(question, policies_df)

    if intent == "sku_lookup":
        sku_id = _match_sku_id(question, policies_df)
        p_row = policies_df[policies_df["sku_id"].astype(str) == sku_id].iloc[0]
        s_row = sim_df[sim_df["sku_id"].astype(str) == sku_id].iloc[0]
        f_sub = forecast_summary_df[forecast_summary_df["sku_id"].astype(str) == sku_id]
        wape_str = f"{float(f_sub['wape_ml_pct'].iloc[0]):.1f}%" if not f_sub.empty else "N/A"
        bias_str = f"{float(f_sub['bias_ml_pct'].iloc[0]):+.1f}%" if not f_sub.empty else "N/A"

        table = pd.DataFrame(
            [
                {
                    "sku_id": sku_id,
                    "sku_name": p_row["sku_name"],
                    "abc_xyz_class": p_row["abc_xyz_class"],
                    "smart_safety_stock": p_row["smart_safety_stock"],
                    "smart_rop": p_row["smart_rop"],
                    "smart_order_up_to": p_row["smart_order_up_to"],
                    "smart_fill_rate_pct": s_row["smart_fill_rate_pct"],
                    "cost_savings": s_row["cost_savings"],
                }
            ]
        )
        answer = (
            f"**{sku_id} — {p_row['sku_name']}** (`{p_row['abc_xyz_class']}`, {p_row['category']}): "
            f"Safety Stock = **{p_row['smart_safety_stock']:.1f}**, ROP = **{p_row['smart_rop']:.1f}**, "
            f"Order-Up-To = **{p_row['smart_order_up_to']:.1f}**. Simulated Fill Rate is "
            f"**{s_row['smart_fill_rate_pct']:.2f}%** with 60-day cost savings of **{s_row['cost_savings']:,.2f}** "
            f"(ML WAPE: {wape_str}, Bias: {bias_str})."
        )

    elif intent == "budget_moq":
        pct_match = re.search(r"(\d{2,3})\s*%|\B%\s*(\d{2,3})", question)
        budget_pct = int(pct_match.group(1) or pct_match.group(2)) if pct_match else 75
        budget_pct = min(100, max(30, budget_pct))
        opt_res = optimize_budget_constrained_orders(
            policies_df=policies_df,
            budget_ratio=budget_pct / 100.0,
            default_moq=12,
        )
        table = opt_res["allocation_df"].head(5)
        answer = (
            f"**MILP Budget & MOQ Plan ({budget_pct}% Budget Cap, MOQ=12):** Out of "
            f"**{opt_res['unconstrained_budget']:,.2f}** ideal spend, the optimizer allocated "
            f"**{opt_res['allocated_budget']:,.2f}** ({opt_res['budget_utilization_pct']:.1f}% utilization), "
            f"ordering **{opt_res['skus_ordered']} SKUs** and deferring **{opt_res['skus_deferred']}** lower-priority SKUs."
        )

    elif intent == "category_analysis":
        cat = _match_category(question, policies_df)
        cat_sim = sim_df[sim_df["category"] == cat].sort_values("cost_savings", ascending=False)
        table = cat_sim[
            ["sku_id", "sku_name", "abc_xyz_class", "cost_savings", "smart_fill_rate_pct", "smart_total_cost"]
        ].head(5)
        answer = (
            f"**Category Analysis — {cat}:** Contains **{len(cat_sim)} SKUs** with total 60-day cost savings of "
            f"**{cat_sim['cost_savings'].sum():,.2f}** and average Fill Rate of "
            f"**{cat_sim['smart_fill_rate_pct'].mean():.2f}%**."
        )

    elif intent == "segment_analysis":
        seg = re.search(r"\b(AX|AY|AZ|BX|BY|BZ|CX|CY|CZ)\b", question, re.IGNORECASE).group(1).upper()
        seg_sim = sim_df[sim_df["abc_xyz_class"] == seg].sort_values("cost_savings", ascending=False)
        table = seg_sim[
            ["sku_id", "sku_name", "category", "cost_savings", "smart_fill_rate_pct", "smart_total_cost"]
        ].head(10)
        if seg_sim.empty:
            answer = f"There are **0 SKUs** in segment **{seg}** in the active dataset."
        else:
            answer = (
                f"**Segment Analysis — {seg}:** Includes **{len(seg_sim)} SKUs** generating "
                f"**{seg_sim['cost_savings'].sum():,.2f}** in 60-day cost savings with an average Fill Rate of "
                f"**{seg_sim['smart_fill_rate_pct'].mean():.2f}%**."
            )

    elif intent == "lead_time_risk":
        rows: list[dict] = []
        for _, row in policies_df.iterrows():
            shocked_ss = calculate_safety_stock(
                mean_demand=float(row["train_mean_demand"]),
                std_demand=float(row["train_std_demand"]),
                lead_time_mean=float(row["lead_time_mean_days"]) + 2.0,
                lead_time_std=float(row["lead_time_std_days"]),
                service_level=float(row["target_service_level"]),
            )
            base_ss = float(row["smart_safety_stock"])
            rows.append(
                {
                    "sku_id": row["sku_id"],
                    "sku_name": row["sku_name"],
                    "abc_xyz_class": row["abc_xyz_class"],
                    "smart_safety_stock": round(base_ss, 2),
                    "shocked_safety_stock": round(shocked_ss, 2),
                    "extra_safety_stock": round(shocked_ss - base_ss, 2),
                }
            )
        table = (
            pd.DataFrame(rows)
            .sort_values("extra_safety_stock", ascending=False)
            .head(5)
            .reset_index(drop=True)
        )
        top_sku = table.iloc[0]
        answer = (
            "Under a **+2 day supplier lead-time shock**, Safety Stock requirements increase across the portfolio. "
            f"The most exposed item is **{top_sku['sku_id']} ({top_sku['sku_name']}, {top_sku['abc_xyz_class']})**, "
            f"requiring **+{top_sku['extra_safety_stock']:.1f} extra units** "
            f"(from {top_sku['smart_safety_stock']:.1f} to {top_sku['shocked_safety_stock']:.1f})."
        )

    elif intent == "cost_savings":
        smart_row = portfolio_summary_df[portfolio_summary_df["policy"] == "SmartStock AI"].iloc[0]
        static_row = portfolio_summary_df[portfolio_summary_df["policy"] == "Static Baseline"].iloc[0]
        table = (
            sim_df.sort_values("cost_savings", ascending=False)[
                ["sku_id", "sku_name", "abc_xyz_class", "static_total_cost", "smart_total_cost", "cost_savings", "smart_fill_rate_pct"]
            ]
            .head(5)
            .reset_index(drop=True)
        )
        answer = (
            f"Over the 60-day simulation horizon, **SmartStock AI** reduced total portfolio cost from "
            f"**{static_row['total_cost']:,.2f}** to **{smart_row['total_cost']:,.2f}** — saving "
            f"**{smart_row['cost_savings']:,.2f} ({smart_row['cost_reduction_pct']:.2f}%)** while improving "
            f"fill rate from **{static_row['avg_fill_rate_pct']:.2f}%** to **{smart_row['avg_fill_rate_pct']:.2f}%**."
        )

    elif intent == "stockout_urgent":
        merged = sim_df.merge(
            policies_df[["sku_id", "smart_rop", "smart_order_up_to"]],
            on="sku_id",
            how="left",
        )
        table = (
            merged.sort_values("smart_stockout_cost", ascending=False)[
                ["sku_id", "sku_name", "abc_xyz_class", "smart_stockout_cost", "smart_fill_rate_pct", "smart_rop", "smart_order_up_to"]
            ]
            .head(5)
            .reset_index(drop=True)
        )
        top_sku = table.iloc[0]
        answer = (
            "The highest residual stockout exposure is concentrated in high-revenue volatile (`AY`/`AZ`) SKUs. "
            f"**{top_sku['sku_id']} ({top_sku['sku_name']})** carries the largest stockout cost "
            f"(**{top_sku['smart_stockout_cost']:,.2f}**, Fill Rate **{top_sku['smart_fill_rate_pct']:.2f}%**). "
            f"Enforce automated reordering whenever inventory position drops to **ROP = {top_sku['smart_rop']:.0f}**."
        )

    elif intent == "forecast_accuracy":
        table = (
            forecast_summary_df.sort_values("wape_ml_pct", ascending=False)[
                ["sku_id", "sku_name", "abc_xyz_class", "test_mean_actual", "test_mean_pred_ml", "wape_ml_pct", "bias_ml_pct", "residual_std_ml"]
            ]
            .head(5)
            .reset_index(drop=True)
        )
        neg_bias_count = int((forecast_summary_df["bias_ml_pct"] < 0).sum())
        answer = (
            f"Across {len(forecast_summary_df)} SKUs, **{neg_bias_count} SKUs** show negative ML forecast bias "
            "(under-forecasting risk). Higher WAPE is concentrated in intermittent `Z`-class items, which "
            "SmartStock AI absorbs via dynamic Safety Stock."
        )

    else:
        smart_row = portfolio_summary_df[portfolio_summary_df["policy"] == "SmartStock AI"].iloc[0]
        static_row = portfolio_summary_df[portfolio_summary_df["policy"] == "Static Baseline"].iloc[0]
        table = (
            sim_df.sort_values("cost_savings", ascending=False)[
                ["sku_id", "sku_name", "abc_xyz_class", "cost_savings", "smart_fill_rate_pct", "smart_total_cost"]
            ]
            .head(3)
            .reset_index(drop=True)
        )
        answer = (
            f"**Executive Briefing:** SmartStock AI achieved **{smart_row['cost_reduction_pct']:.2f}% cost reduction** "
            f"(**{smart_row['cost_savings']:,.2f}** saved in 60 days), boosted average fill rate from "
            f"**{static_row['avg_fill_rate_pct']:.2f}%** to **{smart_row['avg_fill_rate_pct']:.2f}%**, and cut "
            f"stockout day rate from **{static_row['avg_stockout_day_rate_pct']:.2f}%** to "
            f"**{smart_row['avg_stockout_day_rate_pct']:.2f}%**."
        )

    return {
        "intent": intent,
        "mode": "local_analytics",
        "answer": answer,
        "table": table,
        "sql": None,
    }
