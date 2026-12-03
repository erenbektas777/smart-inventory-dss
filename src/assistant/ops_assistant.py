"""Grounded AI Operations Assistant with bilingual intent routing and optional LLM polish."""

from __future__ import annotations

import os

import pandas as pd

from src.inventory.policy import calculate_safety_stock


def _detect_intent(question: str) -> str:
    """Classify an operations question into one of 5 grounded analytical intents."""
    q = question.lower()
    if any(k in q for k in ("lead", "delay", "risk", "shock", "tedarik", "gecik", "riskli")):
        return "lead_time_risk"
    if any(k in q for k in ("saving", "cost", "roi", "tasarruf", "maliyet", "kar", "kâr")):
        return "cost_savings"
    if any(k in q for k in ("stockout", "fill", "urgent", "order", "yok sat", "acil", "sipariş", "siparis")):
        return "stockout_urgent"
    if any(k in q for k in ("forecast", "wape", "bias", "accuracy", "tahmin", "hata")):
        return "forecast_accuracy"
    return "executive_summary"


def _polish_with_gemini(question: str, grounded_answer: str) -> str | None:
    """Optionally polish grounded answer using Gemini API if GEMINI_API_KEY is set."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None
    try:
        from google import genai  # type: ignore

        client = genai.Client(api_key=api_key)
        prompt = (
            "You are an Industrial Engineering Operations Assistant. "
            "Rewrite the following grounded analytical summary clearly and concisely, "
            "preserving EVERY number and SKU ID exactly as given.\n\n"
            f"User Question: {question}\n\n"
            f"Grounded Analysis:\n{grounded_answer}"
        )
        resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        return resp.text.strip() if getattr(resp, "text", None) else None
    except Exception:
        return None


def answer_operations_question(
    question: str,
    policies_df: pd.DataFrame,
    sim_df: pd.DataFrame,
    portfolio_summary_df: pd.DataFrame,
    forecast_summary_df: pd.DataFrame,
    use_llm: bool = False,
) -> dict:
    """Answer an inventory/operations question using real simulation and forecast data."""
    intent = _detect_intent(question)

    if intent == "lead_time_risk":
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
            f"(from {top_sku['smart_safety_stock']:.1f} to {top_sku['shocked_safety_stock']:.1f}). "
            "Prioritize buffer increases on the top 5 SKUs below."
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
            f"Enforce automated reordering whenever inventory position drops to **ROP = {top_sku['smart_rop']:.0f}** "
            f"(replenish up to **{top_sku['smart_order_up_to']:.0f}**)."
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
            f"Across 50 SKUs, **{neg_bias_count} SKUs** show negative ML forecast bias (under-forecasting risk). "
            "Higher WAPE is concentrated in intermittent `Z`-class items. In Phase 3, SmartStock AI absorbs this "
            "forecast uncertainty via dynamic Safety Stock scaled by demand and lead-time variance."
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

    mode = "local_analytics"
    if use_llm:
        polished = _polish_with_gemini(question, answer)
        if polished:
            answer = polished
            mode = "gemini_llm"

    return {
        "intent": intent,
        "mode": mode,
        "answer": answer,
        "table": table,
    }
