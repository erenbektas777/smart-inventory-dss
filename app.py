"""SmartStock AI — Interactive Streamlit Decision Support Dashboard."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.assistant.ops_assistant import answer_operations_question
from src.inventory.policy import calculate_safety_stock
from src.inventory.simulator import simulate_sku_policy

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

st.set_page_config(
    page_title="SmartStock AI — Inventory Decision Support",
    page_icon="📦",
    layout="wide",
)


@st.cache_data
def load_dashboard_data() -> dict[str, pd.DataFrame]:
    """Load precomputed Phase 1–3 outputs from data/processed."""
    return {
        "abc_xyz": pd.read_csv(PROCESSED_DIR / "abc_xyz_results.csv"),
        "model_comp": pd.read_csv(PROCESSED_DIR / "phase2_model_comparison.csv"),
        "test_preds": pd.read_csv(PROCESSED_DIR / "phase2_test_predictions.csv"),
        "feat_imp": pd.read_csv(PROCESSED_DIR / "phase2_feature_importance.csv"),
        "forecast_summary": pd.read_csv(PROCESSED_DIR / "sku_forecast_summary.csv"),
        "policies": pd.read_csv(PROCESSED_DIR / "phase3_inventory_policies.csv"),
        "sim_results": pd.read_csv(PROCESSED_DIR / "phase3_simulation_results.csv"),
        "portfolio_summary": pd.read_csv(PROCESSED_DIR / "phase3_portfolio_summary.csv"),
    }


def main() -> None:
    """Render the 4-tab SmartStock AI Streamlit application."""
    st.title("SmartStock AI — Demand Forecasting & Inventory Decision Support")
    st.caption("ITU Industrial Engineering Portfolio Project | ML Forecasting + Stochastic (s, S) Optimization + Monte Carlo")

    data = load_dashboard_data()
    policies_df = data["policies"]
    sim_df = data["sim_results"]
    portfolio_df = data["portfolio_summary"]
    abc_xyz_df = data["abc_xyz"]

    # Sidebar filters & SKU selector
    st.sidebar.header("Portfolio Filters")
    categories = ["All"] + sorted(policies_df["category"].unique().tolist())
    selected_cat = st.sidebar.selectbox("Category", categories)

    seg_classes = ["All"] + sorted(policies_df["abc_xyz_class"].unique().tolist())
    selected_seg = st.sidebar.selectbox("ABC-XYZ Segment", seg_classes)

    filtered_policies = policies_df.copy()
    if selected_cat != "All":
        filtered_policies = filtered_policies[filtered_policies["category"] == selected_cat]
    if selected_seg != "All":
        filtered_policies = filtered_policies[filtered_policies["abc_xyz_class"] == selected_seg]

    if filtered_policies.empty:
        st.warning("No SKUs match the selected filters. Showing full portfolio instead.")
        filtered_policies = policies_df.copy()

    sku_options = [
        f"{row['sku_id']} — {row['sku_name']} [{row['abc_xyz_class']}]"
        for _, row in filtered_policies.iterrows()
    ]
    selected_label = st.sidebar.selectbox("Inspect SKU", sku_options)
    selected_sku_id = selected_label.split(" — ")[0]

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Executive Overview",
            "Demand Forecasting",
            "What-If Scenario Simulator",
            "AI Operations Assistant",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: EXECUTIVE OVERVIEW
    # ------------------------------------------------------------------
    with tab1:
        static_row = portfolio_df[portfolio_df["policy"] == "Static Baseline"].iloc[0]
        smart_row = portfolio_df[portfolio_df["policy"] == "SmartStock AI"].iloc[0]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("60-Day Cost Savings", f"{smart_row['cost_savings']:,.0f}")
        c2.metric("Portfolio Cost Reduction", f"{smart_row['cost_reduction_pct']:.2f}%")
        c3.metric(
            "Avg Fill Rate",
            f"{smart_row['avg_fill_rate_pct']:.2f}%",
            delta=f"{smart_row['avg_fill_rate_pct'] - static_row['avg_fill_rate_pct']:+.2f}%",
        )
        c4.metric(
            "Stockout Day Rate",
            f"{smart_row['avg_stockout_day_rate_pct']:.2f}%",
            delta=f"{smart_row['avg_stockout_day_rate_pct'] - static_row['avg_stockout_day_rate_pct']:+.2f}%",
            delta_color="inverse",
        )

        st.subheader("Portfolio Cost Breakdown: Static Baseline vs. SmartStock AI")
        cost_melted = portfolio_df.melt(
            id_vars="policy",
            value_vars=["holding_cost", "stockout_cost", "ordering_cost"],
            var_name="Cost Component",
            value_name="Cost",
        )
        fig_cost = px.bar(
            cost_melted,
            x="policy",
            y="Cost",
            color="Cost Component",
            barmode="stack",
            text_auto=".2s",
            title="60-Day Simulated Cost Components",
        )
        st.plotly_chart(fig_cost, use_container_width=True)

        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("ABC-XYZ Segmentation Summary")
            seg_summary = (
                abc_xyz_df.groupby("abc_xyz_class", as_index=False)
                .agg(
                    sku_count=("sku_id", "count"),
                    revenue_share_pct=("revenue_share", lambda s: round(s.sum() * 100.0, 2)),
                )
                .sort_values("revenue_share_pct", ascending=False)
            )
            st.dataframe(seg_summary, use_container_width=True, hide_index=True)

        with col_right:
            st.subheader("Top 10 SKUs by Cost Savings")
            top10 = sim_df.sort_values("cost_savings", ascending=False).head(10)[
                ["sku_id", "sku_name", "abc_xyz_class", "cost_savings", "smart_fill_rate_pct"]
            ]
            st.dataframe(top10, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # TAB 2: DEMAND FORECASTING
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("60-Day Temporal Holdout: Baseline vs. ML Comparison")
        st.dataframe(data["model_comp"], use_container_width=True, hide_index=True)

        sku_preds = data["test_preds"][data["test_preds"]["sku_id"] == selected_sku_id].sort_values("date")
        fig_fc = go.Figure()
        fig_fc.add_trace(go.Scatter(x=sku_preds["date"], y=sku_preds["units_sold"], mode="lines", name="Actual Demand"))
        fig_fc.add_trace(
            go.Scatter(
                x=sku_preds["date"],
                y=sku_preds["pred_ma7"],
                mode="lines",
                name="MA-7 Baseline",
                line=dict(dash="dash"),
            )
        )
        fig_fc.add_trace(go.Scatter(x=sku_preds["date"], y=sku_preds["pred_ml"], mode="lines", name="ML (HistGBM)"))
        fig_fc.update_layout(
            title=f"60-Day Forecast vs. Actuals — {selected_label}",
            xaxis_title="Date",
            yaxis_title="Daily Units Sold",
        )
        st.plotly_chart(fig_fc, use_container_width=True)

        st.subheader("Top 10 Permutation Feature Importances")
        top_imp = data["feat_imp"].head(10).sort_values("importance_mean", ascending=True)
        fig_imp = px.bar(
            top_imp,
            x="importance_mean",
            y="feature",
            orientation="h",
            title="Drivers of ML Demand Forecast Accuracy",
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 3: WHAT-IF SCENARIO SIMULATOR
    # ------------------------------------------------------------------
    with tab3:
        sku_policy = policies_df[policies_df["sku_id"] == selected_sku_id].iloc[0]
        sku_demand = (
            data["test_preds"][data["test_preds"]["sku_id"] == selected_sku_id]
            .sort_values("date")["units_sold"]
            .to_numpy(dtype=float)
        )

        st.subheader(f"Live What-If Simulator — {selected_label}")
        s1, s2, s3, s4 = st.columns(4)
        sl_pct = s1.slider("Target Service Level (%)", 80, 99, int(round(sku_policy["target_service_level"] * 100)))
        lt_shock = s2.slider("Lead Time Shock (+days)", 0.0, 5.0, 0.0, step=0.5)
        demand_mult = s3.slider("Demand Shock Multiplier", 0.70, 1.50, 1.00, step=0.05)
        fixed_order_cost = s4.slider("Fixed Order Cost", 50, 500, 150, step=25)

        adj_mean = float(sku_policy["train_mean_demand"]) * demand_mult
        adj_std = float(sku_policy["train_std_demand"]) * demand_mult
        adj_lt = float(sku_policy["lead_time_mean_days"]) + lt_shock
        adj_lt_std = float(sku_policy["lead_time_std_days"])
        adj_sl = sl_pct / 100.0

        new_ss = calculate_safety_stock(adj_mean, adj_std, adj_lt, adj_lt_std, adj_sl)
        new_rop = adj_mean * adj_lt + new_ss
        new_s = new_rop + float(sku_policy["smart_cycle_days"]) * adj_mean

        base_sim = simulate_sku_policy(
            demand_series=sku_demand * demand_mult,
            lead_time_mean=adj_lt,
            lead_time_std=adj_lt_std,
            rop=float(sku_policy["static_rop"]),
            order_up_to=float(sku_policy["static_order_up_to"]),
            unit_price=float(sku_policy["unit_price"]),
            unit_cost=float(sku_policy["unit_cost"]),
            holding_cost_rate=float(sku_policy["holding_cost_rate"]),
            stockout_penalty_rate=float(sku_policy["stockout_penalty_rate"]),
            fixed_order_cost=float(fixed_order_cost),
            n_simulations=50,
            seed=42,
        )
        custom_sim = simulate_sku_policy(
            demand_series=sku_demand * demand_mult,
            lead_time_mean=adj_lt,
            lead_time_std=adj_lt_std,
            rop=new_rop,
            order_up_to=new_s,
            unit_price=float(sku_policy["unit_price"]),
            unit_cost=float(sku_policy["unit_cost"]),
            holding_cost_rate=float(sku_policy["holding_cost_rate"]),
            stockout_penalty_rate=float(sku_policy["stockout_penalty_rate"]),
            fixed_order_cost=float(fixed_order_cost),
            n_simulations=50,
            seed=42,
            return_sample_trajectory=True,
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("New Safety Stock", f"{new_ss:.1f} units", delta=f"{new_ss - sku_policy['smart_safety_stock']:+.1f}")
        m2.metric("New Reorder Point (ROP)", f"{new_rop:.1f} units", delta=f"{new_rop - sku_policy['smart_rop']:+.1f}")
        m3.metric(
            "Custom Total Cost (60d)",
            f"{custom_sim['total_cost']:,.0f}",
            delta=f"{custom_sim['total_cost'] - base_sim['total_cost']:+,.0f} vs Static",
            delta_color="inverse",
        )
        m4.metric(
            "Custom Fill Rate",
            f"{custom_sim['fill_rate_pct']:.2f}%",
            delta=f"{custom_sim['fill_rate_pct'] - base_sim['fill_rate_pct']:+.2f}% vs Static",
        )

        traj = custom_sim["sample_trajectory"]
        fig_traj = go.Figure()
        fig_traj.add_trace(go.Scatter(x=traj["day"], y=traj["on_hand"], mode="lines", name="On-Hand Inventory"))
        fig_traj.add_hline(y=new_rop, line_dash="dash", line_color="orange", annotation_text=f"ROP ({new_rop:.0f})")

        stockout_days = [d for d, u in zip(traj["day"], traj["unmet"]) if u > 0]
        stockout_vals = [oh for oh, u in zip(traj["on_hand"], traj["unmet"]) if u > 0]
        if stockout_days:
            fig_traj.add_trace(
                go.Scatter(
                    x=stockout_days,
                    y=stockout_vals,
                    mode="markers",
                    name="Stockout Day",
                    marker=dict(color="red", size=9),
                )
            )
        fig_traj.update_layout(
            title="Simulated 60-Day Inventory Trajectory (Custom Scenario)",
            xaxis_title="Simulation Day",
            yaxis_title="Units on Hand",
        )
        st.plotly_chart(fig_traj, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 4: AI OPERATIONS ASSISTANT
    # ------------------------------------------------------------------
    with tab4:
        st.subheader("AI Operations Assistant (Grounded in Live Portfolio Data)")
        q_cols = st.columns(4)
        quick_prompts = [
            "Which 5 SKUs are most at risk if lead time increases by 2 days?",
            "How much cost savings did SmartStock AI achieve?",
            "Which SKUs have the highest stockout risk and urgent reorder points?",
            "Summarize forecast accuracy and bias across the portfolio.",
        ]
        selected_quick = None
        for col, qp in zip(q_cols, quick_prompts):
            if col.button(qp, use_container_width=True):
                selected_quick = qp

        user_query = st.text_input(
            "Ask an operations question (English or Turkish):",
            value=selected_quick or "Give me an executive summary of the portfolio.",
        )

        if user_query:
            resp = answer_operations_question(
                question=user_query,
                policies_df=policies_df,
                sim_df=sim_df,
                portfolio_summary_df=portfolio_df,
                forecast_summary_df=data["forecast_summary"],
                use_llm=True,
            )
            st.markdown(resp["answer"])
            st.caption(f"Intent: `{resp['intent']}` | Mode: `{resp['mode']}`")
            st.dataframe(resp["table"], use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
