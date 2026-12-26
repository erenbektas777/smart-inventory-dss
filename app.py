"""SmartStock AI — Interactive Streamlit Decision Support Dashboard."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.assistant.ops_assistant import answer_operations_question
from src.data.custom_upload import (
    adapt_uploaded_csv,
    auto_detect_columns,
    inspect_uploaded_data,
    read_tabular_resilient,
    run_custom_pipeline,
)
from src.forecasting.features import build_complete_daily_panel
from src.forecasting.future import forecast_future_horizon
from src.forecasting.metrics import compute_quantile_coverage
from src.inventory.budget_optimizer import optimize_budget_constrained_orders
from src.inventory.policy import calculate_safety_stock
from src.inventory.simulator import simulate_sku_policy

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RAW_DIR = BASE_DIR / "data" / "raw"

st.set_page_config(
    page_title="SmartStock AI",
    page_icon="📦",
    layout="wide",
)


def _apply_minimal_dark_theme() -> None:
    """Inject restrained, Linear/Vercel-inspired dark mode CSS."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        [data-testid="stSidebar"] {
            border-right: 1px solid rgba(255, 255, 255, 0.06);
        }
        [data-testid="stMetric"] {
            background-color: #111827;
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 12px;
            padding: 14px 18px;
        }
        [data-testid="stMetricLabel"] {
            color: #9CA3AF;
            font-size: 0.84rem;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 1.5rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        }
        .stTabs [data-baseweb="tab"] {
            color: #9CA3AF;
            padding-top: 0.5rem;
            padding-bottom: 0.6rem;
        }
        .stTabs [aria-selected="true"] {
            color: #F9FAFB !important;
        }
        .stButton > button {
            border-radius: 8px;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _style_plotly(fig: go.Figure, height: int = 390) -> go.Figure:
    """Apply a cohesive, transparent minimalist dark layout to Plotly figures."""
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#D1D5DB", size=12),
        title_font=dict(color="#F9FAFB", size=15),
        margin=dict(l=12, r=12, t=52, b=16),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.08)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.08)"),
    )
    return fig


@st.cache_data
def load_dashboard_data() -> dict[str, pd.DataFrame]:
    """Load precomputed Phase 1–4 outputs from data/processed."""
    return {
        "abc_xyz": pd.read_csv(PROCESSED_DIR / "abc_xyz_results.csv"),
        "model_comp": pd.read_csv(PROCESSED_DIR / "phase2_model_comparison.csv"),
        "test_preds": pd.read_csv(PROCESSED_DIR / "phase2_test_predictions.csv"),
        "feat_imp": pd.read_csv(PROCESSED_DIR / "phase2_feature_importance.csv"),
        "forecast_summary": pd.read_csv(PROCESSED_DIR / "sku_forecast_summary.csv"),
        "policies": pd.read_csv(PROCESSED_DIR / "phase3_inventory_policies.csv"),
        "sim_results": pd.read_csv(PROCESSED_DIR / "phase3_simulation_results.csv"),
        "portfolio_summary": pd.read_csv(PROCESSED_DIR / "phase3_portfolio_summary.csv"),
        "future_daily": pd.read_csv(PROCESSED_DIR / "phase4_future_forecast_daily.csv"),
        "future_action_plan": pd.read_csv(PROCESSED_DIR / "phase4_future_action_plan.csv"),
    }


@st.cache_data
def load_demo_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lazy-load full 36.5k-row panel only when user changes forward forecast horizon/promo."""
    clean_sales = pd.read_csv(PROCESSED_DIR / "clean_sales.csv")
    sku_catalog = pd.read_csv(RAW_DIR / "sku_catalog.csv")
    return build_complete_daily_panel(clean_sales, sku_catalog), sku_catalog


@st.cache_data
def _cached_future_forecast(
    data_key: str,
    horizon_days: int,
    _panel_df: pd.DataFrame,
    _sku_catalog: pd.DataFrame,
    _policies_df: pd.DataFrame,
    _forecast_summary_df: pd.DataFrame,
    _test_preds_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    return forecast_future_horizon(
        panel_df=_panel_df,
        sku_catalog=_sku_catalog,
        policies_df=_policies_df,
        horizon_days=horizon_days,
        promo_plan_flag=0,
        forecast_summary_df=_forecast_summary_df,
        test_preds_df=_test_preds_df,
    )


@st.cache_data
def _cached_whatif_sim(
    data_key: str,
    sku_id: str,
    sl_pct: int,
    lt_shock: float,
    demand_mult: float,
    fixed_order_cost: int,
    _sku_policy: dict,
    _sku_demand: tuple[float, ...],
) -> tuple[float, float, dict, dict]:
    demand_arr = pd.Series(_sku_demand, dtype=float).to_numpy() * demand_mult
    adj_mean = float(_sku_policy["train_mean_demand"]) * demand_mult
    adj_std = float(_sku_policy["train_std_demand"]) * demand_mult
    adj_lt = float(_sku_policy["lead_time_mean_days"]) + lt_shock
    adj_lt_std = float(_sku_policy["lead_time_std_days"])
    adj_sl = sl_pct / 100.0

    new_ss = calculate_safety_stock(adj_mean, adj_std, adj_lt, adj_lt_std, adj_sl)
    new_rop = adj_mean * adj_lt + new_ss
    new_s = new_rop + float(_sku_policy["smart_cycle_days"]) * adj_mean

    base_sim = simulate_sku_policy(
        demand_series=demand_arr,
        lead_time_mean=adj_lt,
        lead_time_std=adj_lt_std,
        rop=float(_sku_policy["static_rop"]),
        order_up_to=float(_sku_policy["static_order_up_to"]),
        unit_price=float(_sku_policy["unit_price"]),
        unit_cost=float(_sku_policy["unit_cost"]),
        holding_cost_rate=float(_sku_policy["holding_cost_rate"]),
        stockout_penalty_rate=float(_sku_policy["stockout_penalty_rate"]),
        fixed_order_cost=float(fixed_order_cost),
        n_simulations=50,
        seed=42,
    )
    custom_sim = simulate_sku_policy(
        demand_series=demand_arr,
        lead_time_mean=adj_lt,
        lead_time_std=adj_lt_std,
        rop=new_rop,
        order_up_to=new_s,
        unit_price=float(_sku_policy["unit_price"]),
        unit_cost=float(_sku_policy["unit_cost"]),
        holding_cost_rate=float(_sku_policy["holding_cost_rate"]),
        stockout_penalty_rate=float(_sku_policy["stockout_penalty_rate"]),
        fixed_order_cost=float(fixed_order_cost),
        n_simulations=50,
        seed=42,
        return_sample_trajectory=True,
    )
    return new_ss, new_rop, base_sim, custom_sim


@st.cache_data
def _cached_milp_opt(
    data_key: str,
    budget_pct: int,
    moq_val: int,
    _policies_df: pd.DataFrame,
) -> dict:
    return optimize_budget_constrained_orders(
        policies_df=_policies_df,
        budget_ratio=budget_pct / 100.0,
        default_moq=moq_val,
    )


@st.cache_data
def _cached_assistant_answer(
    data_key: str,
    query: str,
    _policies_df: pd.DataFrame,
    _sim_df: pd.DataFrame,
    _portfolio_df: pd.DataFrame,
    _forecast_df: pd.DataFrame,
) -> dict:
    return answer_operations_question(
        question=query,
        policies_df=_policies_df,
        sim_df=_sim_df,
        portfolio_summary_df=_portfolio_df,
        forecast_summary_df=_forecast_df,
        use_llm=True,
    )


@st.cache_data
def get_sample_template_csv() -> bytes:
    """Build a lightweight 5-SKU sample CSV template for users to test custom uploads."""
    raw_df = pd.read_csv(RAW_DIR / "raw_sales.csv")
    sample_skus = sorted(raw_df["sku_id"].unique())[:5]
    sample_df = raw_df[raw_df["sku_id"].isin(sample_skus)].tail(450).copy()
    return sample_df.to_csv(index=False).encode("utf-8")


def _render_custom_upload_sidebar() -> tuple[dict[str, pd.DataFrame] | None, pd.DataFrame | None, dict | None]:
    """Render CSV/Excel uploader, column mapper, pre-flight inspector, and live runner."""
    st.sidebar.download_button(
        label="Download Sample Template CSV",
        data=get_sample_template_csv(),
        file_name="smartstock_sample_template.csv",
        mime="text/csv",
        use_container_width=True,
    )

    uploaded_file = st.sidebar.file_uploader("Upload your sales file (CSV or Excel)", type=["csv", "xlsx"])
    raw_uploaded: pd.DataFrame | None = None
    preview: dict | None = None

    if uploaded_file is not None:
        try:
            raw_uploaded = read_tabular_resilient(uploaded_file, filename=uploaded_file.name)
        except Exception as exc:
            st.sidebar.error(f"Could not read file: {exc}")
            return st.session_state.get("custom_data"), None, None

        st.sidebar.caption(f"Loaded {len(raw_uploaded):,} rows × {len(raw_uploaded.columns)} columns")
        guessed = auto_detect_columns(raw_uploaded)
        cols = list(raw_uploaded.columns)
        opt_cols = ["(None)"] + cols
        price_cols = ["(Derive from Total Sales)"] + cols

        def _idx(col_list: list[str], target: str | None) -> int:
            return col_list.index(target) if target in col_list else 0

        date_col = st.sidebar.selectbox("Date Column *", cols, index=_idx(cols, guessed["date"]))
        sku_col = st.sidebar.selectbox("SKU ID Column *", cols, index=_idx(cols, guessed["sku_id"]))
        units_col = st.sidebar.selectbox("Units Sold Column *", cols, index=_idx(cols, guessed["units_sold"]))
        price_col = st.sidebar.selectbox("Unit Price Column *", price_cols, index=_idx(price_cols, guessed["unit_price"]))

        with st.sidebar.expander("Optional Columns & IE Defaults", expanded=False):
            sales_col = st.selectbox("Total Sales / Revenue", opt_cols, index=_idx(opt_cols, guessed["total_sales"]))
            name_col = st.selectbox("SKU Name", opt_cols, index=_idx(opt_cols, guessed["sku_name"]))
            cat_col = st.selectbox("Category", opt_cols, index=_idx(opt_cols, guessed["category"]))
            promo_col = st.selectbox("Promo Flag (0/1)", opt_cols, index=_idx(opt_cols, guessed["promo_flag"]))
            cost_col = st.selectbox("Unit Cost", opt_cols, index=_idx(opt_cols, guessed["unit_cost"]))
            stock_col = st.selectbox("Current Stock (On-Hand)", opt_cols, index=_idx(opt_cols, guessed["current_stock"]))
            min_active_days = st.slider("Min Active Days per SKU", 2, 30, 10)
            default_margin = st.slider("Default Gross Margin (%)", 10, 60, 30) / 100.0
            default_lt = st.slider("Default Lead Time (days)", 1.0, 10.0, 3.0, step=0.5)

        col_map = {
            "date": date_col,
            "sku_id": sku_col,
            "units_sold": units_col,
            "unit_price": None if price_col == "(Derive from Total Sales)" else price_col,
            "total_sales": None if sales_col == "(None)" else sales_col,
            "sku_name": None if name_col == "(None)" else name_col,
            "category": None if cat_col == "(None)" else cat_col,
            "promo_flag": None if promo_col == "(None)" else promo_col,
            "unit_cost": None if cost_col == "(None)" else cost_col,
            "current_stock": None if stock_col == "(None)" else stock_col,
        }

        preview = inspect_uploaded_data(raw_uploaded, col_map=col_map, min_active_days=min_active_days)
        custom_order_cost = st.sidebar.number_input(
            "Fixed Order Cost (Scale-Suggested)",
            min_value=1.0,
            value=float(preview["recommended_fixed_order_cost"]),
            step=10.0,
        )

        if st.sidebar.button("Run Live Analysis", type="primary", use_container_width=True):
            try:
                with st.spinner("Running ABC-XYZ, ML Forecasting & Monte Carlo Simulation..."):
                    adapted_sales, adapted_catalog = adapt_uploaded_csv(
                        raw_uploaded,
                        col_map=col_map,
                        default_margin=default_margin,
                        default_lead_time_mean=default_lt,
                        min_active_days=min_active_days,
                    )
                    st.session_state["custom_data"] = run_custom_pipeline(
                        adapted_sales,
                        adapted_catalog,
                        n_simulations=80,
                        fixed_order_cost=float(custom_order_cost),
                    )
                st.sidebar.success("Live analysis complete!")
            except ValueError as exc:
                st.sidebar.error(str(exc))
            except Exception as exc:
                st.sidebar.error(f"Pipeline error: {exc}")

    return st.session_state.get("custom_data"), raw_uploaded, preview


def main() -> None:
    """Render the 5-tab SmartStock AI Streamlit application."""
    _apply_minimal_dark_theme()
    st.title("SmartStock AI")

    st.sidebar.header("Data Source")
    data_source = st.sidebar.radio(
        "Select dataset",
        ["Built-in Demo Dataset (50 SKUs)", "Upload Custom CSV / Excel"],
        label_visibility="collapsed",
    )

    if data_source == "Upload Custom CSV / Excel":
        custom_data, raw_uploaded, preview = _render_custom_upload_sidebar()
        if raw_uploaded is not None and preview is not None:
            with st.expander("Pre-Flight Data Health Preview", expanded=(custom_data is None)):
                p1, p2, p3, p4 = st.columns(4)
                p1.metric("Raw Rows", f"{preview['raw_rows']:,}")
                p2.metric("Date Span", f"{preview['calendar_days']} days")
                p3.metric("Eligible SKUs", f"{preview['eligible_skus']} / {preview['total_skus']}")
                p4.metric("Suggested Order Cost", f"{preview['recommended_fixed_order_cost']:,.0f}")
                if preview["warnings"]:
                    st.warning(" | ".join(preview["warnings"]))
                st.dataframe(raw_uploaded.head(5), use_container_width=True, hide_index=True)

        if custom_data is None:
            st.info(
                "Upload any retail CSV or Excel (.xlsx) file in the sidebar (or download the sample template), "
                "map your columns, and click **Run Live Analysis**."
            )
            data = load_dashboard_data()
            data_key = "demo"
        else:
            data = custom_data
            data_key = f"custom_{data['n_skus']}_{data['n_days']}_{data['cleaning_report']['clean_rows']}_{data.get('fixed_order_cost', 150)}"
            st.info(
                f"**Active Custom Dataset:** {data['n_skus']} SKUs | {data['n_days']} calendar days | "
                f"{data['test_days']}-day temporal holdout | "
                f"{data['cleaning_report']['clean_rows']:,} cleaned daily records"
            )
    else:
        data = load_dashboard_data()
        data_key = "demo"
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

    tab1, tab_future, tab2, tab3, tab5, tab4 = st.tabs(
        [
            "Executive Overview",
            "Future Forecast & Orders",
            "Backtest & Accuracy",
            "What-If Simulator",
            "Budget & MOQ (OR)",
            "AI Assistant",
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
            color_discrete_map={
                "holding_cost": "#38BDF8",
                "stockout_cost": "#F87171",
                "ordering_cost": "#FBBF24",
            },
        )
        st.plotly_chart(_style_plotly(fig_cost), use_container_width=True)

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
            st.dataframe(
                top10,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "smart_fill_rate_pct": st.column_config.ProgressColumn(
                        "Fill Rate (%)",
                        format="%.1f%%",
                        min_value=0,
                        max_value=100,
                    )
                },
            )

    # ------------------------------------------------------------------
    # TAB 2: FUTURE FORECAST & PRODUCTION ORDERS
    # ------------------------------------------------------------------
    with tab_future:
        st.subheader("Production Forward Forecast & Purchase Order Plan")
        fc1, fc2, fc3 = st.columns([1, 1, 1.2])
        horizon_days = fc1.selectbox("Forecast Horizon (Days)", [14, 30, 60], index=1)
        conf_filter = fc2.selectbox("Confidence Filter", ["All", "High", "Medium", "Low"], index=0)

        if horizon_days == 30 and "future_daily" in data and "future_action_plan" in data:
            future_daily = data["future_daily"].copy()
            action_plan = data["future_action_plan"].copy()
        else:
            with st.spinner(f"Forecasting next {horizon_days} days across all SKUs..."):
                if "panel_df" in data and "sku_catalog" in data:
                    p_df, cat_df = data["panel_df"], data["sku_catalog"]
                else:
                    p_df, cat_df = load_demo_panel()
                future_daily, action_plan = _cached_future_forecast(
                    data_key=data_key,
                    horizon_days=int(horizon_days),
                    _panel_df=p_df,
                    _sku_catalog=cat_df,
                    _policies_df=policies_df,
                    _forecast_summary_df=data["forecast_summary"],
                    _test_preds_df=data["test_preds"],
                )
                action_plan = action_plan.copy()

        sel_plan_row = action_plan[action_plan["sku_id"] == selected_sku_id].iloc[0]
        override_stock = fc3.number_input(
            f"Override {selected_sku_id} Current Stock",
            min_value=0.0,
            value=float(sel_plan_row["current_stock"]),
            step=5.0,
        )
        if abs(override_stock - float(sel_plan_row["current_stock"])) > 1e-6:
            idx_sel = action_plan.index[action_plan["sku_id"] == selected_sku_id][0]
            rop_v = float(action_plan.loc[idx_sel, "smart_rop"])
            s_v = float(action_plan.loc[idx_sel, "smart_order_up_to"])
            avg_d_v = float(action_plan.loc[idx_sel, "avg_future_daily_demand"])
            u_cost_v = float(action_plan.loc[idx_sel, "unit_cost"])
            new_qty = int(max(0, round(s_v - override_stock))) if override_stock <= rop_v else 0
            action_plan.loc[idx_sel, "current_stock"] = round(override_stock, 1)
            action_plan.loc[idx_sel, "days_of_supply"] = round(override_stock / avg_d_v, 1) if avg_d_v > 0 else 999.0
            action_plan.loc[idx_sel, "recommended_order_qty"] = new_qty
            action_plan.loc[idx_sel, "estimated_order_cost"] = round(new_qty * u_cost_v, 2)
            action_plan.loc[idx_sel, "order_priority"] = (
                "URGENT" if override_stock <= rop_v else ("Order Soon" if override_stock <= rop_v * 1.25 else "Healthy")
            )

        fk1, fk2, fk3, fk4 = st.columns(4)
        fk1.metric(f"Forecasted Demand ({horizon_days}d)", f"{action_plan['horizon_forecast_units'].sum():,.0f} units")
        fk2.metric("Urgent SKUs to Order", f"{int((action_plan['order_priority'] == 'URGENT').sum())} SKUs")
        low_conf_cnt = int((action_plan["forecast_confidence"] == "Low").sum()) if "forecast_confidence" in action_plan.columns else 0
        fk3.metric("Low-Confidence Alerts", f"{low_conf_cnt} SKUs")
        fk4.metric("Estimated Order Spend", f"{action_plan['estimated_order_cost'].sum():,.0f}")

        if "forecast_confidence" in sel_plan_row.index:
            wape_txt = f"{sel_plan_row['backtest_wape_pct']:.1f}%" if pd.notna(sel_plan_row.get("backtest_wape_pct")) else "N/A"
            bias_f_txt = f"{sel_plan_row.get('bias_calibration_factor', 1.0):.2f}x"
            st.info(
                f"**{selected_sku_id} Reliability:** `{sel_plan_row['forecast_confidence']} Confidence` | "
                f"Backtest WAPE: `{wape_txt}` | Bias Calibration: `{bias_f_txt}` — {sel_plan_row.get('confidence_reason', '')}"
            )

        # Seamless History (Last 30d) -> Future Forecast Plot
        hist_sku = data["test_preds"][data["test_preds"]["sku_id"] == selected_sku_id].sort_values("date").tail(30).copy()
        hist_sku["date_str"] = pd.to_datetime(hist_sku["date"]).dt.strftime("%Y-%m-%d")
        fut_sku = future_daily[future_daily["sku_id"] == selected_sku_id].sort_values("date").copy()

        fig_fut = go.Figure()
        fig_fut.add_trace(
            go.Scatter(
                x=fut_sku["date"],
                y=fut_sku["pred_q95"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig_fut.add_trace(
            go.Scatter(
                x=fut_sku["date"],
                y=fut_sku["pred_q50"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(52, 211, 153, 0.14)",
                name="Future P50–P95 Band",
            )
        )
        fig_fut.add_trace(
            go.Scatter(
                x=hist_sku["date_str"],
                y=hist_sku["units_sold"],
                mode="lines",
                name="Recent Actuals (Last 30d)",
                line=dict(color="#38BDF8", width=2),
            )
        )
        fig_fut.add_trace(
            go.Scatter(
                x=fut_sku["date"],
                y=fut_sku["forecast_units"],
                mode="lines",
                name=f"Forward Forecast (Next {horizon_days}d)",
                line=dict(color="#34D399", width=2.3),
            )
        )
        if not fut_sku.empty:
            fig_fut.add_vline(x=fut_sku["date"].iloc[0], line_dash="dash", line_color="#94A3B8")

        fig_fut.update_layout(
            title=f"History -> Forward Forecast — {selected_label}",
            xaxis_title="Date",
            yaxis_title="Daily Units",
        )
        st.plotly_chart(_style_plotly(fig_fut, height=400), use_container_width=True)

        st.subheader("Actionable Purchase Order Plan")
        filtered_ap = (
            action_plan[action_plan["forecast_confidence"] == conf_filter]
            if conf_filter != "All" and "forecast_confidence" in action_plan.columns
            else action_plan
        )
        display_cols = [
            c
            for c in [
                "sku_id",
                "sku_name",
                "abc_xyz_class",
                "forecast_confidence",
                "bias_calibration_factor",
                "order_priority",
                "current_stock",
                "smart_rop",
                "horizon_forecast_units",
                "days_of_supply",
                "recommended_order_qty",
                "estimated_order_cost",
            ]
            if c in filtered_ap.columns
        ]
        st.dataframe(filtered_ap[display_cols], use_container_width=True, hide_index=True)
        st.download_button(
            label="Download ERP Purchase Order Plan (CSV)",
            data=action_plan.to_csv(index=False).encode("utf-8"),
            file_name="smartstock_erp_purchase_orders.csv",
            mime="text/csv",
        )

    # ------------------------------------------------------------------
    # TAB 3: BACKTEST & ACCURACY
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("60-Day Temporal Holdout: Baseline vs. ML vs. Auto-Champion")
        st.dataframe(data["model_comp"], use_container_width=True, hide_index=True)
        if "pred_q95" in data["test_preds"].columns:
            emp_cov = compute_quantile_coverage(data["test_preds"]["units_sold"], data["test_preds"]["pred_q95"])
            st.caption(f"Empirical P95 Quantile Coverage on 60-Day Holdout: **{emp_cov:.2f}%** (target ~95%)")

        sku_preds = data["test_preds"][data["test_preds"]["sku_id"] == selected_sku_id].sort_values("date")
        if "champion_model" in sku_preds.columns and not sku_preds.empty:
            st.info(f"**Auto-Champion Model for {selected_sku_id}:** `{sku_preds['champion_model'].iloc[0]}` (selected via leakage-free validation MAE)")

        fig_fc = go.Figure()
        if {"pred_q50", "pred_q95"}.issubset(sku_preds.columns):
            fig_fc.add_trace(
                go.Scatter(
                    x=sku_preds["date"],
                    y=sku_preds["pred_q95"],
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            fig_fc.add_trace(
                go.Scatter(
                    x=sku_preds["date"],
                    y=sku_preds["pred_q50"],
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor="rgba(52, 211, 153, 0.14)",
                    name="P50–P95 Uncertainty Band",
                )
            )

        fig_fc.add_trace(
            go.Scatter(x=sku_preds["date"], y=sku_preds["units_sold"], mode="lines", name="Actual Demand", line=dict(color="#38BDF8", width=2))
        )
        fig_fc.add_trace(
            go.Scatter(
                x=sku_preds["date"],
                y=sku_preds["pred_ma7"],
                mode="lines",
                name="MA-7 Baseline",
                line=dict(color="#94A3B8", dash="dash", width=1.6),
            )
        )
        fig_fc.add_trace(
            go.Scatter(x=sku_preds["date"], y=sku_preds["pred_ml"], mode="lines", name="ML (HistGBM)", line=dict(color="#34D399", width=2))
        )
        if "pred_champion" in sku_preds.columns:
            fig_fc.add_trace(
                go.Scatter(
                    x=sku_preds["date"],
                    y=sku_preds["pred_champion"],
                    mode="lines",
                    name="Auto-Champion",
                    line=dict(color="#FBBF24", dash="dot", width=2.2),
                )
            )

        fig_fc.update_layout(
            title=f"Forecast vs. Actuals & Probabilistic Band — {selected_label}",
            xaxis_title="Date",
            yaxis_title="Daily Units Sold",
        )
        st.plotly_chart(_style_plotly(fig_fc, height=410), use_container_width=True)

        st.subheader("Top 10 Permutation Feature Importances")
        top_imp = data["feat_imp"].head(10).sort_values("importance_mean", ascending=True)
        fig_imp = px.bar(
            top_imp,
            x="importance_mean",
            y="feature",
            orientation="h",
            title="Drivers of ML Demand Forecast Accuracy",
            color_discrete_sequence=["#38BDF8"],
        )
        st.plotly_chart(_style_plotly(fig_imp, height=360), use_container_width=True)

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

        new_ss, new_rop, base_sim, custom_sim = _cached_whatif_sim(
            data_key=data_key,
            sku_id=selected_sku_id,
            sl_pct=int(sl_pct),
            lt_shock=float(lt_shock),
            demand_mult=float(demand_mult),
            fixed_order_cost=int(fixed_order_cost),
            _sku_policy=sku_policy.to_dict(),
            _sku_demand=tuple(float(x) for x in sku_demand),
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
        fig_traj.add_trace(
            go.Scatter(x=traj["day"], y=traj["on_hand"], mode="lines", name="On-Hand Inventory", line=dict(color="#38BDF8", width=2))
        )
        fig_traj.add_hline(y=new_rop, line_dash="dash", line_color="#FBBF24", annotation_text=f"ROP ({new_rop:.0f})")

        stockout_days = [d for d, u in zip(traj["day"], traj["unmet"]) if u > 0]
        stockout_vals = [oh for oh, u in zip(traj["on_hand"], traj["unmet"]) if u > 0]
        if stockout_days:
            fig_traj.add_trace(
                go.Scatter(
                    x=stockout_days,
                    y=stockout_vals,
                    mode="markers",
                    name="Stockout Day",
                    marker=dict(color="#F87171", size=9),
                )
            )
        fig_traj.update_layout(
            title="Simulated 60-Day Inventory Trajectory (Custom Scenario)",
            xaxis_title="Simulation Day",
            yaxis_title="Units on Hand",
        )
        st.plotly_chart(_style_plotly(fig_traj, height=390), use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 4: AI OPERATIONS ASSISTANT
    # ------------------------------------------------------------------
    with tab4:
        st.subheader("AI Operations Assistant (Dual-Mode: Gemini Text-to-SQL + Local Analytics)")
        st.caption(
            "Works 100% offline for SKU, Category, ABC-XYZ Segment, MILP Budget, Risk & Forecast queries. "
            "Set `GEMINI_API_KEY` to unlock free-form Text-to-SQL across all portfolio tables."
        )
        q_cols = st.columns(4)
        quick_prompts = [
            "Which 5 SKUs are most at risk if lead time increases by 2 days?",
            "If budget is 70%, which SKUs should we order?",
            "Analyze AZ segment SKUs",
            "How much cost savings did SmartStock AI achieve?",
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
            resp = _cached_assistant_answer(
                data_key=data_key,
                query=user_query,
                _policies_df=policies_df,
                _sim_df=sim_df,
                _portfolio_df=portfolio_df,
                _forecast_df=data["forecast_summary"],
            )
            st.markdown(resp["answer"])
            st.caption(f"Intent: `{resp['intent']}` | Mode: `{resp['mode']}`")
            if resp.get("sql"):
                with st.expander("View Generated SQL Query"):
                    st.code(resp["sql"], language="sql")
            st.dataframe(resp["table"], use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # TAB 5: BUDGET & MOQ OPTIMIZER (OPERATIONS RESEARCH / MILP)
    # ------------------------------------------------------------------
    with tab5:
        st.subheader("Budget-Constrained & MOQ Replenishment Optimizer (MILP)")
        st.caption(
            "Solves a Mixed-Integer Linear Program (`scipy.optimize.milp`) to maximize protected stockout value "
            "subject to purchasing budget and supplier Minimum Order Quantity (MOQ) constraints."
        )

        b_col1, b_col2 = st.columns(2)
        budget_pct = b_col1.slider("Available Purchasing Budget (% of Unconstrained Need)", 40, 100, 75, step=5)
        moq_val = b_col2.slider("Supplier MOQ (Minimum Order Qty)", 1, 48, 12, step=1)

        opt_res = _cached_milp_opt(
            data_key=data_key,
            budget_pct=int(budget_pct),
            moq_val=int(moq_val),
            _policies_df=policies_df,
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Budget Cap", f"{opt_res['budget_limit']:,.0f}", delta=f"of {opt_res['unconstrained_budget']:,.0f} ideal")
        k2.metric("Allocated Spend", f"{opt_res['allocated_budget']:,.0f}", delta=f"{opt_res['budget_utilization_pct']:.1f}% utilized")
        k3.metric("SKUs Ordered vs. Deferred", f"{opt_res['skus_ordered']} / {opt_res['skus_deferred']}")
        k4.metric("Protected Stockout Value", f"{opt_res['total_protected_value']:,.0f}")

        alloc_df = opt_res["allocation_df"].copy()
        alloc_df["abc_class"] = alloc_df["abc_xyz_class"].astype(str).str[0]
        abc_spend = (
            alloc_df.groupby("abc_class", as_index=False)[["unconstrained_spend", "optimized_spend"]]
            .sum()
            .melt(id_vars="abc_class", var_name="Plan", value_name="Spend")
        )
        fig_or = px.bar(
            abc_spend,
            x="abc_class",
            y="Spend",
            color="Plan",
            barmode="group",
            title="Purchasing Capital Allocation by ABC Class",
            color_discrete_map={
                "unconstrained_spend": "#475569",
                "optimized_spend": "#34D399",
            },
        )
        st.plotly_chart(_style_plotly(fig_or, height=380), use_container_width=True)

        st.dataframe(
            alloc_df.drop(columns=["abc_class"]),
            use_container_width=True,
            hide_index=True,
            column_config={
                "fill_pct": st.column_config.ProgressColumn(
                    "Order Fill (%)",
                    format="%.1f%%",
                    min_value=0,
                    max_value=100,
                )
            },
        )
        st.download_button(
            label="Download Optimized Purchase Order Plan (CSV)",
            data=alloc_df.drop(columns=["abc_class"]).to_csv(index=False).encode("utf-8"),
            file_name="smartstock_optimized_orders.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
