from __future__ import annotations

import html
from datetime import datetime, timezone
from typing import Callable

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.analytics import asset_links
from app.charts import compare_scenarios_chart, scenario_fan_chart
from src.evaluation.prediction_ledger import LivePredictionLedger
from src.models.timesfm_2p5 import TimesFM2p5Forecaster
from src.trading.alerts import (
    _trim_embed_text,
    fmt_signed_usd,
    format_column_guide,
    format_discord_table,
    send_alert_message,
)
from src.trading.derivatives_paper import DerivativesPaperJournal
from src.trading.experiments_log import ExperimentsLog
from src.trading.derivatives_planner import (
    FUTURES_TIMELINE_MAP,
    OPTIONS_TIMELINE_MAP,
    FuturesPlannerInputs,
    OptionsPlannerInputs,
    RecommendedFuturesPlan,
    RecommendedOptionsPlan,
    generate_three_futures_plans,
    generate_three_options_plans,
)
from src.trading.paper_broker import LocalPaperBroker
from src.trading.plain_english import (
    explain_futures_plan_eli5,
    explain_options_plan_eli5,
    explain_stock_plan_eli5,
)
from src.trading.planner import (
    TIMELINE_MAP,
    PlannerInputs,
    RecommendedPlan,
    generate_three_recommended_plans,
)
from src.trading.session_store import (
    delete_persisted_keys,
    load_persisted_state,
    save_persisted_values,
)


def _is_plan_logged_in_ledger(tickers: list[str], horizon_days: int) -> tuple[bool, str]:
    """Check if all tickers in this plan are already locked into SQLite LivePredictionLedger for today."""
    clean = sorted({t.strip().upper() for t in tickers if t and t.strip()})
    if not clean:
        return False, ""
    today_s = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    df = LivePredictionLedger().get_all(limit=500)
    if df.empty:
        return False, ""
    sub = df[(df["origin_date"] == today_s) & (df["horizon_days"] == int(horizon_days))]
    logged_set = set(sub["ticker"].astype(str).str.upper().tolist())
    if all(t in logged_set for t in clean):
        target_d = str(sub.iloc[0]["target_date"]) if not sub.empty else ""
        return True, target_d
    return False, ""


def _is_deriv_plan_adopted(asset_type: str, plan_title: str, tickers: list[str]) -> bool:
    """Check if this exact Options/Futures plan is already open in DerivativesPaperJournal."""
    df = DerivativesPaperJournal().list_positions(asset_type=asset_type, status="OPEN")
    if df.empty:
        return False
    sub = df[df["plan_title"] == plan_title]
    if sub.empty:
        return False
    open_syms = set(sub["ticker"].astype(str).str.upper().tolist())
    return all(t.strip().upper() in open_syms for t in tickers if t and t.strip())


def _render_eli5_card(title: str, eli5: dict[str, object], broker_label: str = "Exact Words / Order Ticket") -> None:
    """Render an ultra-clear, zero-jargon Explain-Like-I'm-5 action box."""
    def _bold_md(text: str) -> str:
        safe = html.escape(text)
        parts = safe.split("**")
        return "".join(f"<b>{p}</b>" if i % 2 == 1 else p for i, p in enumerate(parts))

    steps_html = "".join(f"<li>{_bold_md(str(s))}</li>" for s in eli5.get("steps", []))  # type: ignore[union-attr]
    out_html = "".join(f"<li>{_bold_md(str(o))}</li>" for o in eli5.get("outcomes", []))  # type: ignore[union-attr]

    broker_section = ""
    if eli5.get("broker_lines"):
        b_items = "".join(f"<li>{_bold_md(str(b))}</li>" for b in eli5["broker_lines"])  # type: ignore[index]
        broker_section = f'<div style="background:#09141C; border:1px solid #1E3A5F; border-radius:8px; padding:10px 12px; margin-top:8px;"><b>{html.escape(broker_label)} (What to Click / Say):</b><ul style="margin:4px 0 0 18px;">{b_items}</ul></div>'
    elif eli5.get("exact_words"):
        broker_section = f'<div style="background:#09141C; border:1px solid #1E3A5F; border-radius:8px; padding:10px 12px; margin-top:8px;"><b>{html.escape(broker_label)} (What to Click / Say):</b> {_bold_md(str(eli5["exact_words"]))}</div>'

    st.markdown(
        f"""
        <div class="exec-card" style="border-left-color:#10B981; background:#0D1724; margin: 10px 0 14px 0;">
          <h4 style="margin-bottom:6px; color:#34D399;">Simple Plain-English Guide (Explain Like I'm 5) — {html.escape(title)}</h4>
          <p style="font-size:0.93rem; color:#F1F5F9; margin-bottom:8px;"><b>In 1 Sentence:</b> {_bold_md(str(eli5['one_liner']))}</p>
          <div style="display:grid; grid-template-columns: 1.25fr 1fr; gap:14px; font-size:0.87rem;">
            <div>
              <b>What You Actually Do (Step by Step):</b>
              <ul style="margin:4px 0 0 18px;">{steps_html}</ul>
            </div>
            <div>
              <b>What Could Happen (Real Dollars):</b>
              <ul style="margin:4px 0 0 18px;">{out_html}</ul>
            </div>
          </div>
          {broker_section}
          <div style="margin-top:8px; font-size:0.84rem; color:#94A3B8;"><b>Golden Rule:</b> {_bold_md(str(eli5['simple_rule']))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _hydrate_planner_session() -> None:
    """Restore persisted plans & scenarios into Streamlit session_state after a browser refresh."""
    if st.session_state.get("_planner_hydrated"):
        return
    saved = load_persisted_state()
    for key in (
        "pl_plans",
        "pl_last_inputs",
        "pl_updated_at",
        "opt_pl_plans",
        "opt_pl_last_inputs",
        "opt_pl_updated_at",
        "fut_pl_plans",
        "fut_pl_last_inputs",
        "fut_pl_updated_at",
        "saved_scenarios",
        "last_scenario_result",
    ):
        if key in saved and key not in st.session_state:
            st.session_state[key] = saved[key]
    st.session_state["_planner_hydrated"] = True


# =============================================================================
# DISCORD PAYLOAD BUILDERS
# =============================================================================
def _plan_discord_payload(plan: RecommendedPlan, inputs: PlannerInputs) -> dict[str, object]:
    sc = plan.scenario
    med_diff = sc.expected_final - inputs.amount
    med_pct = (med_diff / inputs.amount * 100.0) if inputs.amount > 0 else 0.0
    dn_diff = sc.downside_10_final - inputs.amount
    up_diff = sc.upside_90_final - inputs.amount
    sum_tbl = format_discord_table(
        ["Metric", "Value", "Plain English"],
        [
            ["Starting Cash", f"${inputs.amount:,.0f}", f"+${inputs.monthly_contribution:,.0f}/mo · {sc.horizon_days} trading days"],
            ["Median Goal", f"${sc.expected_final:,.0f}", f"Expected {fmt_signed_usd(med_diff, 0)} ({med_pct:+.1f}%)"],
            ["Bad Case (10%)", f"${sc.downside_10_final:,.0f}", f"Could be {fmt_signed_usd(dn_diff, 0)} if market dips"],
            ["Good Case (90%)", f"${sc.upside_90_final:,.0f}", f"Could be {fmt_signed_usd(up_diff, 0)} in strong market"],
            ["Profit Chance", f"{sc.prob_profit:.0f}%", f"1-in-10 worst dip: {sc.worst_10_drawdown_pct:.1f}%"],
        ],
        alignments=["l", "r", "l"],
        max_col_width=40,
        max_width=92,
    )
    h_rows = []
    link_bits = []
    for h in plan.holdings[:10]:
        links = asset_links(h.ticker)
        goal_pct = ((h.target_price / h.current_price) - 1.0) * 100.0 if h.current_price > 0 else 0.0
        stop_pct = ((h.stop_loss / h.current_price) - 1.0) * 100.0 if h.current_price > 0 else 0.0
        h_rows.append(
            [
                h.ticker,
                f"{h.weight_pct:.0f}%",
                f"${h.dollars:,.0f}",
                f"${h.current_price:,.2f}",
                f"${h.stop_loss:,.2f} ({stop_pct:+.1f}%)",
                f"${h.target_price:,.2f} ({goal_pct:+.1f}%)",
            ]
        )
        link_bits.append(f"[{h.ticker}](<{links['yahoo']}>)")
    h_tbl = format_discord_table(
        ["Ticker", "Weight", "Amount", "Price", "Safety Stop", "Profit Goal"],
        h_rows,
        alignments=["l", "r", "r", "r", "r", "r"],
        max_col_width=20,
        max_width=92,
    )
    h_guide = format_column_guide(
        [
            ("Weight", "% of budget"),
            ("Amount", "dollars to invest"),
            ("Safety Stop", "auto-sell price & % risk cap"),
            ("Profit Goal", "target price & % upside"),
        ]
    )
    return {
        "username": "Sentinel AI · Planner",
        "content": (
            f"### 🧭 Stock/ETF Plan: {plan.title} (${inputs.amount:,.0f})\n"
            f"{plan.why_this_plan}\n"
            f"{sum_tbl}\n"
            f"**📋 Holdings Breakdown ({len(plan.holdings)}):**\n"
            f"{h_tbl}\n{h_guide}\n"
            f"🔗 " + " · ".join(link_bits)
        ),
    }


def _options_discord_payload(plan: RecommendedOptionsPlan) -> dict[str, object]:
    mp_str = "Unlimited" if plan.total_max_profit is None else f"+${plan.total_max_profit:,.0f}"
    mp_pct = (
        f" (+{plan.total_max_profit / plan.budget * 100.0:.1f}%)"
        if (plan.total_max_profit is not None and plan.budget > 0)
        else ""
    )
    ml_pct = f" (-{plan.total_max_loss / plan.budget * 100.0:.1f}%)" if plan.budget > 0 else ""
    sum_tbl = format_discord_table(
        ["Metric", "Value", "Plain English"],
        [
            ["Budget", f"${plan.budget:,.0f}", f"Used ${plan.capital_deployed:,.0f} · Safe cash ${plan.cash_reserve:,.0f}"],
            ["Max Profit", f"{mp_str}{mp_pct}", "Most this plan can make at expiration"],
            ["Max Loss", f"-${plan.total_max_loss:,.0f}{ml_pct}", "Hard cap on worst-case loss"],
            ["Win Chance", f"{plan.avg_prob_profit:.0f}%", "Average probability of finishing in profit"],
        ],
        alignments=["l", "r", "l"],
        max_col_width=42,
        max_width=92,
    )
    t_rows = []
    link_bits = []
    for t in plan.trades[:8]:
        links = asset_links(t.ticker)
        t_mp = "Unlimited" if t.max_profit is None else f"+${t.max_profit:,.0f}"
        t_rows.append(
            [
                t.ticker,
                t.strategy[:22],
                t.expiration,
                f"${t.capital_required:,.0f}",
                t_mp,
                f"-${t.max_loss:,.0f}",
                f"{t.prob_profit_pct:.0f}%",
            ]
        )
        link_bits.append(f"[{t.ticker}](<{links['yahoo']}>)")
    t_tbl = format_discord_table(
        ["Ticker", "Strategy", "Expires", "Cost", "Max Gain", "Max Loss", "Win%"],
        t_rows,
        alignments=["l", "l", "l", "r", "r", "r", "r"],
        max_col_width=22,
        max_width=92,
    )
    t_guide = format_column_guide(
        [
            ("Cost", "capital locked up"),
            ("Max Gain", "best-case profit $"),
            ("Max Loss", "worst-case loss $"),
            ("Win%", "chance of profit"),
        ]
    )
    return {
        "username": "Sentinel AI · Options",
        "content": (
            f"### 📈 Options Plan: {plan.title} (${plan.budget:,.0f})\n"
            f"{plan.why_this_plan}\n"
            f"{sum_tbl}\n"
            f"**📋 Defined-Risk Trades ({len(plan.trades)}):**\n"
            f"{t_tbl}\n{t_guide}\n"
            f"🔗 " + " · ".join(link_bits)
        ),
    }


def _futures_discord_payload(plan: RecommendedFuturesPlan) -> dict[str, object]:
    gain_pct = (plan.total_target_gain / plan.budget * 100.0) if plan.budget > 0 else 0.0
    risk_pct = (plan.total_risk_to_stops / plan.budget * 100.0) if plan.budget > 0 else 0.0
    sum_tbl = format_discord_table(
        ["Metric", "Value", "Plain English"],
        [
            ["Budget", f"${plan.budget:,.0f}", f"Margin ${plan.total_margin_used:,.0f} · Free cash ${plan.free_cash_buffer:,.0f}"],
            ["Notional Size", f"${plan.total_notional:,.0f}", f"Effective leverage {plan.effective_leverage:.2f}x"],
            ["Target Gain", f"+${plan.total_target_gain:,.0f} (+{gain_pct:.1f}%)", "If all profit targets hit"],
            ["Risk to Stops", f"-${plan.total_risk_to_stops:,.0f} (-{risk_pct:.1f}%)", "Max planned loss if stops hit"],
        ],
        alignments=["l", "r", "l"],
        max_col_width=42,
        max_width=92,
    )
    p_rows = []
    link_bits = []
    for p in plan.positions[:8]:
        links = asset_links(p.root_symbol)
        qty_lbl = f"{p.contracts:.2f} sh" if "Proxy" in p.mode else f"{int(p.contracts)}x"
        p_rows.append(
            [
                p.side,
                p.trade_symbol,
                qty_lbl,
                f"${p.entry_price:,.2f}",
                f"${p.stop_price:,.2f} (-${p.dollar_risk_to_stop:,.0f})",
                f"${p.target_price:,.2f} (+${p.dollar_gain_to_target:,.0f})",
            ]
        )
        link_bits.append(f"[{p.trade_symbol}](<{links['yahoo']}>)")
    p_tbl = format_discord_table(
        ["Side", "Symbol", "Qty", "Entry", "Safety Stop", "Profit Goal"],
        p_rows,
        alignments=["l", "l", "r", "r", "r", "r"],
        max_col_width=22,
        max_width=92,
    )
    p_guide = format_column_guide(
        [
            ("Side", "LONG (bet up) / SHORT (bet down)"),
            ("Qty", "contracts or proxy shares"),
            ("Safety Stop", "stop price & loss if triggered"),
            ("Profit Goal", "target price & profit if hit"),
        ]
    )
    return {
        "username": "Sentinel AI · Futures",
        "content": (
            f"### 🛢️ Futures Plan: {plan.title} (${plan.budget:,.0f})\n"
            f"{plan.margin_safety_note}\n"
            f"{sum_tbl}\n"
            f"**📋 Futures Positions ({len(plan.positions)}):**\n"
            f"{p_tbl}\n{p_guide}\n"
            f"🔗 " + " · ".join(link_bits)
        ),
    }


# =============================================================================
# COMPACT PLOTLY CHARTS FOR OPTIONS & FUTURES COMPARISON
# =============================================================================
def _options_compare_chart(plans: list[RecommendedOptionsPlan]) -> go.Figure:
    names = [p.title for p in plans]
    deployed = [p.capital_deployed for p in plans]
    cash_res = [p.cash_reserve for p in plans]
    max_gains = [p.total_max_profit if p.total_max_profit is not None else p.total_max_loss * 2.0 for p in plans]
    max_losses = [-p.total_max_loss for p in plans]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Max Profit ($)", x=names, y=max_gains, marker_color="#10B981"))
    fig.add_trace(go.Bar(name="Max Loss ($)", x=names, y=max_losses, marker_color="#EF4444"))
    fig.add_trace(go.Bar(name="Capital Deployed ($)", x=names, y=deployed, marker_color="#38BDF8"))
    fig.add_trace(go.Bar(name="Cash Kept Safe ($)", x=names, y=cash_res, marker_color="#64748B"))
    fig.update_layout(
        barmode="group",
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117",
        height=350,
        margin=dict(l=30, r=20, t=35, b=30),
        yaxis_title="USD ($)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def _option_trade_payoff_chart(plan: RecommendedOptionsPlan) -> go.Figure:
    fig = go.Figure()
    colors = ["#10B981", "#38BDF8", "#F59E0B", "#A78BFA"]
    for idx, t in enumerate(plan.trades):
        pf = t.payoff
        pct_grid = ((pf.price_grid / pf.spot_price) - 1.0) * 100.0
        fig.add_trace(
            go.Scatter(
                x=pct_grid,
                y=pf.pnl_grid,
                mode="lines",
                name=f"{t.ticker} {t.strategy} ({t.contracts}×)",
                line=dict(width=2.6, color=colors[idx % len(colors)]),
            )
        )
    fig.add_hline(y=0, line_dash="dash", line_color="#94A3B8", line_width=1)
    fig.add_vline(x=0, line_dash="dot", line_color="#64748B", line_width=1)
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117",
        height=340,
        margin=dict(l=30, r=20, t=35, b=30),
        xaxis_title="Underlying Move at Expiration (%)",
        yaxis_title="Expiration Profit / Loss ($)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def _futures_compare_chart(plans: list[RecommendedFuturesPlan]) -> go.Figure:
    names = [p.title for p in plans]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Target Gain ($)", x=names, y=[p.total_target_gain for p in plans], marker_color="#10B981"))
    fig.add_trace(go.Bar(name="Risk to Stops ($)", x=names, y=[-p.total_risk_to_stops for p in plans], marker_color="#EF4444"))
    fig.add_trace(go.Bar(name="Margin / Capital Used ($)", x=names, y=[p.total_margin_used for p in plans], marker_color="#F59E0B"))
    fig.add_trace(go.Bar(name="Free Cash Buffer ($)", x=names, y=[p.free_cash_buffer for p in plans], marker_color="#38BDF8"))
    fig.update_layout(
        barmode="group",
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117",
        height=350,
        margin=dict(l=30, r=20, t=35, b=30),
        yaxis_title="USD ($)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


# =============================================================================
# SHARED IN-APP DERIVATIVES PAPER BOOK PANEL
# =============================================================================
def _render_derivatives_paper_book(
    asset_type: str,
    section_title_fn: Callable[[str, str], None],
) -> None:
    journal = DerivativesPaperJournal()
    df = journal.list_positions(asset_type=asset_type)
    with st.expander(f"My In-App {asset_type} Paper Book ({len(df)} recorded positions)", expanded=not df.empty):
        if df.empty:
            st.caption(
                f"No {asset_type.lower()} paper positions yet. Click **Adopt in {asset_type} Paper Book** above to manage and track any recommended plan right here."
            )
            return

        open_df = df[df["status"] == "OPEN"]
        closed_df = df[df["status"] == "CLOSED"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Open Positions", f"{len(open_df)}")
        m2.metric("Capital / Margin Reserved", f"${open_df['capital_reserved'].sum():,.0f}" if not open_df.empty else "$0")
        m3.metric("Closed Positions", f"{len(closed_df)}")
        realized = float(closed_df["realized_pnl"].fillna(0).sum()) if not closed_df.empty else 0.0
        m4.metric("Realized Paper P&L", f"${realized:+,.2f}")

        show_cols = [
            "id",
            "status",
            "plan_title",
            "ticker",
            "strategy",
            "direction",
            "legs_summary",
            "expiration",
            "contracts",
            "capital_reserved",
            "max_loss",
            "realized_pnl",
            "management_rule",
        ]
        st.dataframe(
            df[show_cols],
            use_container_width=True,
            hide_index=True,
            column_config={
                "id": st.column_config.NumberColumn("ID", format="%d"),
                "contracts": st.column_config.NumberColumn("Qty", format="%.2f"),
                "capital_reserved": st.column_config.NumberColumn("Capital ($)", format="$%.2f"),
                "max_loss": st.column_config.NumberColumn("Max Loss ($)", format="$%.2f"),
                "realized_pnl": st.column_config.NumberColumn("Realized P&L ($)", format="$%.2f"),
            },
        )

        if not open_df.empty:
            c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.2, 1.2])
            pos_ids = [int(x) for x in open_df["id"].tolist()]
            close_id = c1.selectbox("Select Position ID to Close", pos_ids, key=f"close_id_{asset_type}")
            exit_spot = c2.number_input("Exit Underlying Price ($)", min_value=0.0, value=0.0, step=1.0, key=f"exit_spot_{asset_type}")
            realized_in = c3.number_input("Realized P&L ($)", value=0.0, step=10.0, key=f"exit_pnl_{asset_type}")
            c4.write("")
            c4.write("")
            if c4.button("Mark Position Closed", key=f"close_btn_{asset_type}", use_container_width=True):
                journal.close_position(close_id, exit_spot, realized_in)
                st.success(f"Closed position #{close_id} with P&L ${realized_in:+,.2f}.")
                st.rerun()

        if st.button(f"Clear {asset_type} Paper Book", key=f"clear_book_{asset_type}"):
            journal.clear_all(asset_type=asset_type)
            st.info(f"Cleared {asset_type} Paper Book.")
            st.rerun()


# =============================================================================
# MODE 1: STOCKS & ETFS 3-PLANNER
# =============================================================================
def _render_stocks_planner(
    get_forecaster_fn: Callable[[], TimesFM2p5Forecaster],
    section_title_fn: Callable[[str, str], None],
    info_icon_fn: Callable[[str, bool], str],
    column_help_fn: Callable[[list[str]], dict[str, st.column_config.Column]],
) -> None:
    section_title_fn(
        "1. Tell Us Your Goal, Budget & Risk Appetite (Stocks & ETFs)",
        "All 3 plans automatically adapt their asset mix, cash buffer, and projected dollar ranges based on these inputs.",
    )
    i1, i2, i3, i4 = st.columns([1.2, 1.3, 1.5, 1.4])
    with i1:
        amount = st.number_input(
            "Amount to Invest ($)",
            min_value=100,
            max_value=5_000_000,
            value=1_000,
            step=100,
            key="pl_amount",
            help="Total starting dollars you want to allocate across the recommended plan (fractional shares are calculated automatically).",
        )
        monthly_add = st.number_input(
            "Monthly Addition ($ optional)",
            min_value=0,
            max_value=100_000,
            value=0,
            step=50,
            key="pl_monthly",
            help="Optional recurring monthly dollar-cost averaging contribution added every ~21 trading days.",
        )
    with i2:
        risk_appetite = st.selectbox(
            "Your Risk Appetite",
            ["Conservative", "Balanced", "Growth", "Aggressive"],
            index=1,
            key="pl_risk",
            help="Conservative = protect capital & small dips; Balanced = steady growth with safety cushion; Growth/Aggressive = maximize upside while tolerating bigger swings.",
        )
        goal = st.selectbox(
            "Primary Goal",
            ["Protect Capital", "Grow Wealth Steadily", "Maximize Upside", "Income & Dividends"],
            index=1,
            key="pl_goal",
            help="Shapes which asset types are prioritized (e.g., Income & Dividends tilts toward dividend ETFs & T-bills).",
        )
    with i3:
        timeline_key = st.selectbox(
            "Investment Timeline",
            list(TIMELINE_MAP.keys()),
            index=1,
            key="pl_timeline",
            help="Shorter timelines automatically add more cash/defensive stability because short-term stock moves are noisier.",
        )
    with i4:
        etfs_only = st.checkbox(
            "ETFs Only (No Single Stocks)",
            value=False,
            key="pl_etfs_only",
            help="When checked, plans use only diversified ETFs (like SPY, QQQ, GLD, SGOV) with zero individual company risk.",
        )
        include_defensive = st.checkbox(
            "Include Bonds & Gold Safety Cushion",
            value=True,
            key="pl_defensive",
            help="Allows plans to include US Treasuries (IEF/TLT/BND) and Gold (GLD) to cushion equity drops.",
        )
        include_crypto = st.checkbox(
            "Allow Small Crypto Sleeve (BTC/ETH)",
            value=False,
            key="pl_crypto",
            help="Optionally allows up to 5–12% Bitcoin/Ethereum in the higher-growth plans (high volatility).",
        )

    inputs = PlannerInputs(
        amount=float(amount),
        monthly_contribution=float(monthly_add),
        risk_appetite=risk_appetite,
        timeline_key=timeline_key,
        goal=goal,
        etfs_only=etfs_only,
        include_crypto=include_crypto,
        include_defensive=include_defensive,
    )

    if st.button(
        f"Generate 3 Stock/ETF Plans for ${amount:,.0f} on GPU",
        type="primary",
        use_container_width=True,
        key="pl_generate_btn",
        help="Fetches live Yahoo Finance prices, runs TimesFM 2.5 on your RTX 5080 across all candidate assets, and simulates 1,500 correlated paths for each of the 3 plans.",
    ):
        forecaster = get_forecaster_fn()
        with st.spinner("Analyzing live markets with TimesFM 2.5 on GPU & building your 3 tailored plans..."):
            try:
                plans = generate_three_recommended_plans(inputs, forecaster)
                ts_now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                st.session_state["pl_plans"] = plans
                st.session_state["pl_last_inputs"] = inputs
                st.session_state["pl_updated_at"] = ts_now
                save_persisted_values(
                    {"pl_plans": plans, "pl_last_inputs": inputs, "pl_updated_at": ts_now}
                )
                best = next((p for p in plans if p.is_best_match), plans[1] if len(plans) > 1 else plans[0])
                sc = best.scenario
                ExperimentsLog().log_experiment(
                    exp_type="Stock/ETF Plan",
                    title=f"Stock/ETF 3-Plan (${inputs.amount:,.0f} · {inputs.risk_appetite})",
                    budget=inputs.amount,
                    risk_profile=inputs.risk_appetite,
                    horizon=str(TIMELINE_MAP[inputs.timeline_key]["label"]),
                    tickers=[h.ticker for h in best.holdings],
                    headline=f"Best Match: {best.title} — Expected ${sc.expected_final:,.0f} (80% range ${sc.downside_10_final:,.0f}–${sc.upside_90_final:,.0f}, {sc.prob_profit:.0f}% prob.)",
                    key_metric=f"Expected ${sc.expected_final:,.0f} · Prob {sc.prob_profit:.0f}%",
                    inputs={
                        "amount": inputs.amount,
                        "monthly_contribution": inputs.monthly_contribution,
                        "risk_appetite": inputs.risk_appetite,
                        "timeline": inputs.timeline_key,
                        "goal": inputs.goal,
                        "etfs_only": inputs.etfs_only,
                        "include_defensive": inputs.include_defensive,
                        "include_crypto": inputs.include_crypto,
                    },
                    details=[
                        {
                            "plan": p.title,
                            "best_match": p.is_best_match,
                            "expected_final": round(p.scenario.expected_final, 2),
                            "downside_10": round(p.scenario.downside_10_final, 2),
                            "upside_90": round(p.scenario.upside_90_final, 2),
                            "prob_profit": round(p.scenario.prob_profit, 1),
                            "holdings": [
                                {
                                    "ticker": h.ticker,
                                    "weight_pct": h.weight_pct,
                                    "dollars": h.dollars,
                                    "entry_price": h.current_price,
                                    "shares": h.shares,
                                    "role": h.role,
                                }
                                for h in p.holdings
                            ],
                        }
                        for p in plans
                    ],
                )
            except Exception as exc:
                st.error(f"Could not generate plans: {exc}")
                return

    plans: list[RecommendedPlan] = st.session_state.get("pl_plans", [])
    last_inputs: PlannerInputs = st.session_state.get("pl_last_inputs", inputs)

    if not plans:
        st.info(
            "Enter your investment amount (e.g. **$1,000**), pick your risk appetite & timeline above, and click **Generate 3 Stock/ETF Plans** to get 3 complete, ready-to-manage portfolios."
        )
        return

    st.divider()
    hdr_l, hdr_r = st.columns([4.2, 1.0])
    with hdr_l:
        ts_lbl = st.session_state.get("pl_updated_at", "")
        ts_suffix = f" · Saved {ts_lbl}" if ts_lbl else ""
        section_title_fn(
            f"2. Your 3 Tailored Stock/ETF Plans (${last_inputs.amount:,.0f} · {TIMELINE_MAP[last_inputs.timeline_key]['label']}{ts_suffix})",
            "Every plan is auto-saved to disk so refreshing your browser never loses your results. The highlighted card best matches your stated risk appetite & goal.",
        )
    with hdr_r:
        if st.button("Clear Saved Plans", key="pl_clear_stocks", use_container_width=True):
            for k in ("pl_plans", "pl_last_inputs", "pl_updated_at"):
                st.session_state.pop(k, None)
            delete_persisted_keys(["pl_plans", "pl_last_inputs", "pl_updated_at"])
            st.rerun()

    card_cols = st.columns(3)
    for idx, plan in enumerate(plans):
        sc = plan.scenario
        net_med = sc.expected_final - sc.total_contributed
        net_lo = sc.downside_10_final - sc.total_contributed
        net_hi = sc.upside_90_final - sc.total_contributed
        badge_html = (
            '<span style="background:#10B981; color:#0B0F17; padding:2px 9px; border-radius:999px; font-size:0.74rem; font-weight:800; margin-left:8px;">★ BEST MATCH</span>'
            if plan.is_best_match
            else ""
        )
        mix_lines = "".join(
            f"<li><b>{h.ticker}</b> ({html.escape(h.role)}) — <b>{h.weight_pct:.0f}%</b> (<b>${h.dollars:,.0f}</b>)</li>"
            for h in plan.holdings
        )
        card_tip = f"Modeled over 1,500 correlated TimesFM paths for {sc.horizon_days} trading days. Downside = 10th percentile; Upside = 90th percentile."
        with card_cols[idx]:
            st.markdown(
                f"""
                <div class="exec-card" style="border-left-color:{plan.accent_color}; min-height: 410px;">
                  <h4>{html.escape(plan.title)}{badge_html}{info_icon_fn(card_tip, False)}</h4>
                  <div style="color:#94A3B8; font-size:0.84rem; margin-bottom:10px;">{html.escape(plan.subtitle)}</div>
                  <div style="background:#0B1220; border:1px solid #1E293B; border-radius:8px; padding:10px 12px; margin-bottom:10px; font-size:0.88rem;">
                    <div><b>Expected Value:</b> <span style="color:{plan.accent_color}; font-weight:700;">${sc.expected_final:,.0f}</span> ({net_med:+,.0f})</div>
                    <div><b>80% Range:</b> ${sc.downside_10_final:,.0f} ({net_lo:+,.0f}) to ${sc.upside_90_final:,.0f} ({net_hi:+,.0f})</div>
                    <div><b>Prob. of Profit:</b> <b>{sc.prob_profit:.0f}%</b> · <b>1-in-10 Worst Dip:</b> <b>{sc.worst_10_drawdown_pct:.1f}%</b></div>
                  </div>
                  <p style="font-size:0.86rem; margin-bottom:8px;">{html.escape(plan.why_this_plan)}</p>
                  <ul style="font-size:0.85rem; margin-top:4px;">{mix_lines}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

    section_title_fn(
        "Visual Comparison: All 3 Plans Side-by-Side",
        "Left: projected median dollar paths over your timeline. Right: ending dollar value with 10th-to-90th percentile downside/upside bars.",
    )
    st.plotly_chart(compare_scenarios_chart([p.scenario for p in plans]), use_container_width=True)

    st.divider()
    section_title_fn(
        "3. Choose a Plan to Inspect & Manage Directly in the App",
        "Select any of the 3 plans below to see exact dollar/share orders, TimesFM stop-losses, clickable research links, historical crisis stress tests, and 1-click actions.",
    )

    default_pick = next((i for i, p in enumerate(plans) if p.is_best_match), 1)
    selected_title = st.radio(
        "Select Active Plan",
        [p.title for p in plans],
        index=default_pick,
        horizontal=True,
        key="pl_active_choice",
        help="Switch between Plan A, Plan B, and Plan C to view exact orders and manage the plan.",
    )
    chosen = next(p for p in plans if p.title == selected_title)

    a1, a2, a3, a4 = st.columns(4)
    if a1.button(
        f"Adopt in Paper Portfolio (${last_inputs.amount:,.0f})",
        type="primary",
        use_container_width=True,
        key="pl_adopt_stock",
        help="Resets your built-in SQLite Local Paper Portfolio to this exact dollar amount and automatically executes all holdings with TimesFM stop-losses & targets.",
    ):
        broker = LocalPaperBroker()
        broker.reset_portfolio(last_inputs.amount)
        price_map: dict[str, float] = {}
        filled = 0
        for h in chosen.holdings:
            price_map[h.ticker] = h.current_price
            if h.dollars < 1.0:
                continue
            try:
                broker.execute_order(
                    ticker=h.ticker,
                    side="BUY",
                    notional_dollars=h.dollars,
                    price=h.current_price,
                    fee_bps=5.0,
                    stop_loss=h.stop_loss if h.ticker != "SGOV" else None,
                    take_profit=h.target_price if h.ticker != "SGOV" else None,
                    source="investment_planner",
                    rationale=f"Adopted {chosen.title} ({h.weight_pct:.1f}% allocation, {h.role}).",
                )
                filled += 1
            except Exception as exc:
                st.warning(f"Skipped {h.ticker}: {exc}")
        broker.get_snapshot(price_map, record_history=True)
        st.success(
            f"Adopted **{chosen.title}** into your Local Paper Portfolio ({filled} holdings filled)! Open **Trade Desk & Paper** to monitor live P&L and stop-losses."
        )

    if a2.button(
        "Send All 3 to Scenario Studio",
        use_container_width=True,
        key="pl_send_sc",
        help="Saves all 3 generated plans into Scenario Studio so you can apply custom crash or bull stress tests to them.",
    ):
        sc_list = [p.scenario for p in plans]
        st.session_state["saved_scenarios"] = sc_list
        st.session_state["last_scenario_result"] = chosen.scenario
        save_persisted_values({"saved_scenarios": sc_list, "last_scenario_result": chosen.scenario})
        st.success("All 3 plans loaded & saved into **Scenario Studio**! Switch to that tab to run custom stress shocks.")

    stock_logged, stock_target_d = _is_plan_logged_in_ledger(
        [h.ticker for h in chosen.holdings], chosen.scenario.horizon_days
    )
    if a3.button(
        f"✓ Logged to Ledger ({len(chosen.holdings)})" if stock_logged else "Log Plan to Prediction Ledger",
        use_container_width=True,
        disabled=stock_logged,
        key=f"pl_log_ledger_{chosen.plan_id}",
        help=(
            f"Already locked into your SQLite Prediction Ledger — will auto-grade on {stock_target_d} under Model Track Record."
            if stock_logged
            else "Locks today's TimesFM price forecast (median + 80% range) for every asset in this plan into SQLite so Model Track Record can grade real accuracy when your timeline ends."
        ),
    ):
        ledger = LivePredictionLedger()
        today_s = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        for h in chosen.holdings:
            pred_mid = h.current_price * (1.0 + h.projected_move_pct / 100.0)
            ledger.log_prediction(
                ticker=h.ticker,
                origin_date=today_s,
                horizon_days=chosen.scenario.horizon_days,
                spot_price=h.current_price,
                pred_mid=pred_mid,
                pred_lo10=h.stop_loss,
                pred_hi90=h.target_price,
                source=f"planner_{chosen.plan_id}",
            )
        st.rerun()
    if stock_logged:
        st.caption(
            f"✓ **{chosen.title}** forecasts are locked in your **Live Prediction Ledger** (auto-grades on **{stock_target_d}** in **Model Track Record**)."
        )

    if a4.button(
        "Post Plan to Discord",
        use_container_width=True,
        key="pl_post_discord",
        help="Posts this exact recommended plan (dollar allocations, shares, stop-losses, and clickable links) to your saved Discord Webhook.",
    ):
        payload = _plan_discord_payload(chosen, last_inputs)
        plain_txt = f"{chosen.title} (${last_inputs.amount:,.0f}): " + ", ".join(
            f"{h.ticker} {h.weight_pct:.0f}% (${h.dollars:,.0f})" for h in chosen.holdings
        )
        try:
            statuses = send_alert_message(plain_txt, discord_payload=payload, channel="stock_plans")
            st.info(" · ".join(statuses))
        except Exception as exc:
            st.error(f"Discord post failed: {exc}")

    _render_eli5_card(chosen.title, explain_stock_plan_eli5(chosen, last_inputs), broker_label="How to Buy This")

    st.markdown(f"**Execution Plan & Rules for {chosen.title}:**")
    st.markdown(f"- **Entry Guidance:** {chosen.entry_advice}")
    st.markdown(f"- **Ongoing Management:** {chosen.rebalance_advice}")

    h_rows = [
        {
            "Ticker": h.ticker,
            "Name": h.name,
            "Role": h.role,
            "What Is It?": h.what_it_is,
            "Research": h.yahoo_url,
            "Weight (%)": h.weight_pct,
            "Allocate ($)": h.dollars,
            "Live Price ($)": h.current_price,
            "Est. Shares": h.shares,
            "Trend": h.trend,
            "Projected Move (%)": h.projected_move_pct,
            "Stop Alert ($)": h.stop_loss,
            "Upside Target ($)": h.target_price,
        }
        for h in chosen.holdings
    ]
    h_df = pd.DataFrame(h_rows)
    h_cfg = column_help_fn(list(h_df.columns))
    h_cfg.update(
        {
            "Role": st.column_config.Column("Role", help="Job this holding plays inside your portfolio."),
            "Weight (%)": st.column_config.NumberColumn("Weight (%)", format="%.1f%%", help="Percentage of your investment allocated here."),
            "Allocate ($)": st.column_config.NumberColumn("Allocate ($)", format="$%.2f", help="Exact dollar amount to put into this asset."),
            "Live Price ($)": st.column_config.NumberColumn("Live Price ($)", format="$%.2f", help="Latest live market price from Yahoo Finance."),
            "Est. Shares": st.column_config.NumberColumn("Est. Shares", format="%.4f", help="Fractional shares purchased with the allocated dollar amount."),
            "Stop Alert ($)": st.column_config.NumberColumn("Stop Alert ($)", format="$%.2f", help="TimesFM 10% downside protective alert level."),
            "Upside Target ($)": st.column_config.NumberColumn("Upside Target ($)", format="$%.2f", help="TimesFM 90% upside target level over your chosen horizon."),
        }
    )
    st.dataframe(h_df, use_container_width=True, hide_index=True, column_config=h_cfg)

    c_left, c_right = st.columns([1.45, 1.0])
    with c_left:
        section_title_fn(
            f"{chosen.title} — Probabilistic Dollar Cone",
            "Green line = median path; blue inner band = 50% of outcomes; outer band = 80% of outcomes; gray dashed line = total dollars contributed.",
        )
        st.plotly_chart(scenario_fan_chart(chosen.scenario), use_container_width=True)
    with c_right:
        section_title_fn(
            "Historical Stress Replay (Real Past Markets)",
            "How this exact portfolio allocation actually behaved during the 2022 bear market, 2023–2024 bull market, last 12 months, and 5-year history.",
        )
        if not chosen.crisis_replay.empty:
            st.dataframe(
                chosen.crisis_replay,
                use_container_width=True,
                hide_index=True,
                column_config=column_help_fn(list(chosen.crisis_replay.columns)),
            )


# =============================================================================
# MODE 2: OPTIONS 3-PLANNER
# =============================================================================
def _render_options_planner(
    get_forecaster_fn: Callable[[], TimesFM2p5Forecaster],
    section_title_fn: Callable[[str, str], None],
    info_icon_fn: Callable[[str, bool], str],
    column_help_fn: Callable[[list[str]], dict[str, st.column_config.Column]],
) -> None:
    section_title_fn(
        "1. Configure Your Options Budget, Risk & Expiration Sweet Spot",
        "TimesFM 2.5 scans live Yahoo Finance options chains and enforces strict defined-risk OptionsANIMAL sizing (zero naked shorts, cash kept in reserve, earnings & liquidity checks).",
    )
    o1, o2, o3, o4 = st.columns([1.2, 1.3, 1.5, 1.4])
    with o1:
        budget = st.number_input(
            "Options Capital ($)",
            min_value=250,
            max_value=5_000_000,
            value=1_000,
            step=250,
            key="opt_pl_budget",
            help="Total account budget for options. Even $1,000 works cleanly using defined-risk $1–$5 vertical spreads while keeping cash in reserve.",
        )
        custom_str = st.text_input(
            "Focus Tickers (optional)",
            value="",
            placeholder="e.g. SPY, AAPL, NVDA",
            key="opt_pl_custom",
            help="Leave blank to scan the top liquid ETFs & blue-chip stocks automatically, or enter comma-separated optionable tickers.",
        )
    with o2:
        risk_appetite = st.selectbox(
            "Your Risk Appetite",
            ["Conservative", "Balanced", "Growth", "Aggressive"],
            index=1,
            key="opt_pl_risk",
            help="Conservative highlights high-probability credit spreads with large cash reserves; Balanced highlights vertical spreads; Growth/Aggressive highlights directional upside.",
        )
        market_bias = st.selectbox(
            "Market View",
            ["Auto (Follow TimesFM)", "Bullish", "Neutral / Income", "Bearish"],
            index=0,
            key="opt_pl_bias",
            help="Auto follows each asset's live TimesFM 2.5 forecast direction, or override with your own Bullish / Neutral / Bearish view.",
        )
    with o3:
        timeline_key = st.selectbox(
            "Target Expiration Window (DTE)",
            list(OPTIONS_TIMELINE_MAP.keys()),
            index=1,
            key="opt_pl_timeline",
            help="30–45 DTE is the OptionsANIMAL sweet spot for credit spreads and balanced verticals.",
        )
    with o4:
        etfs_only = st.checkbox(
            "Liquid ETFs Only (SPY/QQQ/IWM/GLD/TLT)",
            value=False,
            key="opt_pl_etfs",
            help="Restricts options plans to diversified index/commodity/bond ETFs with zero single-company earnings risk.",
        )
        avoid_earnings = st.checkbox(
            "Avoid Earnings Traps (OptionsANIMAL Rule)",
            value=True,
            key="opt_pl_no_earn",
            help="Automatically skips individual stocks reporting earnings before expiration to prevent overnight binary gaps & IV crush.",
        )

    custom_list = [x.strip().upper() for x in custom_str.split(",") if x.strip()] if custom_str.strip() else None
    o_inputs = OptionsPlannerInputs(
        budget=float(budget),
        risk_appetite=risk_appetite,
        timeline_key=timeline_key,
        market_bias=market_bias,
        etfs_only=etfs_only,
        avoid_earnings=avoid_earnings,
        custom_tickers=custom_list,
    )

    if st.button(
        f"Generate 3 Defined-Risk Options Plans for ${budget:,.0f} on GPU",
        type="primary",
        use_container_width=True,
        key="opt_pl_gen_btn",
        help="Runs batched TimesFM 2.5 GPU forecasts + fetches live Yahoo Finance options chains to select exact affordable strikes and spread widths.",
    ):
        forecaster = get_forecaster_fn()
        with st.spinner("Scanning live options chains + running TimesFM 2.5 on GPU to build 3 defined-risk plans..."):
            try:
                opt_plans = generate_three_options_plans(o_inputs, forecaster)
                ts_now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                st.session_state["opt_pl_plans"] = opt_plans
                st.session_state["opt_pl_last_inputs"] = o_inputs
                st.session_state["opt_pl_updated_at"] = ts_now
                save_persisted_values(
                    {"opt_pl_plans": opt_plans, "opt_pl_last_inputs": o_inputs, "opt_pl_updated_at": ts_now}
                )
                best_o = next((p for p in opt_plans if p.is_best_match), opt_plans[1] if len(opt_plans) > 1 else opt_plans[0])
                mp_lbl = "Unlimited" if best_o.total_max_profit is None else f"${best_o.total_max_profit:,.0f}"
                ExperimentsLog().log_experiment(
                    exp_type="Options Plan",
                    title=f"Options 3-Plan (${o_inputs.budget:,.0f} · {o_inputs.risk_appetite})",
                    budget=o_inputs.budget,
                    risk_profile=o_inputs.risk_appetite,
                    horizon=str(OPTIONS_TIMELINE_MAP[o_inputs.timeline_key]["label"]),
                    tickers=[t.ticker for p in opt_plans for t in p.trades],
                    headline=f"Best Match: {best_o.title} — Deployed ${best_o.capital_deployed:,.0f}, Max Gain {mp_lbl}, Max Loss -${best_o.total_max_loss:,.0f} ({best_o.avg_prob_profit:.0f}% prob.)",
                    key_metric=f"Max Gain {mp_lbl} / Loss -${best_o.total_max_loss:,.0f}",
                    inputs={
                        "budget": o_inputs.budget,
                        "risk_appetite": o_inputs.risk_appetite,
                        "timeline": o_inputs.timeline_key,
                        "market_bias": o_inputs.market_bias,
                        "etfs_only": o_inputs.etfs_only,
                        "avoid_earnings": o_inputs.avoid_earnings,
                    },
                    details=[
                        {
                            "plan": p.title,
                            "best_match": p.is_best_match,
                            "capital_deployed": p.capital_deployed,
                            "cash_reserve": p.cash_reserve,
                            "max_profit": p.total_max_profit,
                            "max_loss": p.total_max_loss,
                            "prob_profit": p.avg_prob_profit,
                            "trades": [
                                {
                                    "ticker": t.ticker,
                                    "strategy": t.strategy,
                                    "expiration": t.expiration,
                                    "contracts": t.contracts,
                                    "legs": t.legs_summary,
                                    "capital": t.capital_required,
                                }
                                for t in p.trades
                            ],
                        }
                        for p in opt_plans
                    ],
                )
            except Exception as exc:
                st.error(f"Could not generate options plans: {exc}")
                return

    opt_plans: list[RecommendedOptionsPlan] = st.session_state.get("opt_pl_plans", [])
    if not opt_plans:
        st.info(
            "Enter your options capital (e.g. **$1,000**), choose your risk comfort & DTE window, and click **Generate 3 Defined-Risk Options Plans**."
        )
        _render_derivatives_paper_book("Options", section_title_fn)
        return

    st.divider()
    oh_l, oh_r = st.columns([4.2, 1.0])
    with oh_l:
        ts_lbl = st.session_state.get("opt_pl_updated_at", "")
        ts_suffix = f" · Saved {ts_lbl}" if ts_lbl else ""
        section_title_fn(
            f"2. Your 3 Tailored Options Plans (${opt_plans[0].budget:,.0f}{ts_suffix})",
            "Auto-saved to disk so refreshing your browser never loses these plans. Every trade uses real strikes from Yahoo Finance chains and strict defined risk (zero naked shorts).",
        )
    with oh_r:
        if st.button("Clear Saved Plans", key="opt_pl_clear", use_container_width=True):
            for k in ("opt_pl_plans", "opt_pl_last_inputs", "opt_pl_updated_at"):
                st.session_state.pop(k, None)
            delete_persisted_keys(["opt_pl_plans", "opt_pl_last_inputs", "opt_pl_updated_at"])
            st.rerun()

    cols = st.columns(3)
    for idx, plan in enumerate(opt_plans):
        badge_html = (
            '<span style="background:#10B981; color:#0B0F17; padding:2px 9px; border-radius:999px; font-size:0.74rem; font-weight:800; margin-left:8px;">★ BEST MATCH</span>'
            if plan.is_best_match
            else ""
        )
        mp_txt = "Unlimited" if plan.total_max_profit is None else f"${plan.total_max_profit:,.0f}"
        legs_html = "".join(
            f"<li><b>{t.ticker}</b> {html.escape(t.strategy)} ({t.contracts}× · {t.dte_calendar}d) — <b>${t.capital_required:,.0f}</b></li>"
            for t in plan.trades
        )
        tip = "Capital Deployed = exact debit paid or spread collateral required. Cash Kept Safe stays untouched in your account."
        with cols[idx]:
            st.markdown(
                f"""
                <div class="exec-card" style="border-left-color:{plan.accent_color}; min-height: 410px;">
                  <h4>{html.escape(plan.title)}{badge_html}{info_icon_fn(tip, False)}</h4>
                  <div style="color:#94A3B8; font-size:0.84rem; margin-bottom:10px;">{html.escape(plan.subtitle)}</div>
                  <div style="background:#0B1220; border:1px solid #1E293B; border-radius:8px; padding:10px 12px; margin-bottom:10px; font-size:0.88rem;">
                    <div><b>Deployed / Cash Safe:</b> <span style="color:{plan.accent_color}; font-weight:700;">${plan.capital_deployed:,.0f}</span> / ${plan.cash_reserve:,.0f}</div>
                    <div><b>Max Profit / Max Loss:</b> <span style="color:#10B981;">{mp_txt}</span> / <span style="color:#EF4444;">-${plan.total_max_loss:,.0f}</span></div>
                    <div><b>TimesFM Prob. of Profit:</b> <b>{plan.avg_prob_profit:.0f}%</b></div>
                  </div>
                  <p style="font-size:0.86rem; margin-bottom:8px;">{html.escape(plan.why_this_plan)}</p>
                  <ul style="font-size:0.85rem; margin-top:4px;">{legs_html}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

    section_title_fn(
        "Visual Comparison: Risk, Reward & Cash Cushion Across All 3 Options Plans",
        "Green = Max Profit, Red = Defined Max Loss, Blue = Capital/Collateral Required, Gray = Untouched Cash Reserve.",
    )
    st.plotly_chart(_options_compare_chart(opt_plans), use_container_width=True)

    st.divider()
    section_title_fn(
        "3. Inspect & Manage Your Selected Options Plan 100% Inside the App",
        "Review exact strikes, expiration, liquidity grade, earnings check, expiration payoff curve, and 1-click paper execution.",
    )
    def_idx = next((i for i, p in enumerate(opt_plans) if p.is_best_match), 1)
    pick_title = st.radio(
        "Select Active Options Plan",
        [p.title for p in opt_plans],
        index=def_idx,
        horizontal=True,
        key="opt_pl_pick",
    )
    chosen = next(p for p in opt_plans if p.title == pick_title)

    opt_adopted = _is_deriv_plan_adopted("Options", chosen.title, [t.ticker for t in chosen.trades])
    opt_h_days = max(int(round(chosen.trades[0].dte_calendar * 252 / 365)), 5) if chosen.trades else 20
    opt_logged, opt_target_d = _is_plan_logged_in_ledger([t.ticker for t in chosen.trades], opt_h_days)

    b1, b2, b3 = st.columns(3)
    if b1.button(
        f"✓ Adopted in Options Paper Book" if opt_adopted else f"Adopt in Options Paper Book (${chosen.capital_deployed:,.0f})",
        type="secondary" if opt_adopted else "primary",
        use_container_width=True,
        disabled=opt_adopted,
        key=f"opt_pl_adopt_{chosen.plan_id}",
        help=(
            "Already open in your Options Paper Book (track live P&L in My Experiments or below)."
            if opt_adopted
            else "Records every leg of this Options plan into your built-in SQLite Options Paper Book so you can track live P&L in My Experiments."
        ),
    ):
        journal = DerivativesPaperJournal()
        for t in chosen.trades:
            journal.open_position(
                asset_type="Options",
                plan_title=chosen.title,
                ticker=t.ticker,
                strategy=t.strategy,
                direction=t.direction,
                legs_summary=t.legs_summary,
                expiration=t.expiration,
                contracts=t.contracts,
                entry_spot=t.spot_price,
                capital_reserved=t.capital_required,
                max_profit=t.max_profit,
                max_loss=t.max_loss,
                stop_level=t.tfm_lo10_price if t.direction == "Bullish" else t.tfm_hi90_price,
                target_level=t.tfm_hi90_price if t.direction == "Bullish" else t.tfm_lo10_price,
                management_rule=t.management_rule,
            )
        st.rerun()

    if b2.button(
        f"✓ Logged to Prediction Ledger ({len(chosen.trades)})" if opt_logged else "Log Underlyings to Prediction Ledger",
        use_container_width=True,
        disabled=opt_logged,
        key=f"opt_pl_ledger_{chosen.plan_id}",
        help=(
            f"Already locked into your SQLite Prediction Ledger — will auto-grade on {opt_target_d} under Model Track Record."
            if opt_logged
            else "Locks today's TimesFM price forecast (median + 80% cone) for each underlying stock/ETF into SQLite so Model Track Record grades whether TimesFM was right at expiration."
        ),
    ):
        ledger = LivePredictionLedger()
        today_s = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        for t in chosen.trades:
            ledger.log_prediction(
                ticker=t.ticker,
                origin_date=today_s,
                horizon_days=max(int(round(t.dte_calendar * 252 / 365)), 5),
                spot_price=t.spot_price,
                pred_mid=t.tfm_mid_price,
                pred_lo10=t.tfm_lo10_price,
                pred_hi90=t.tfm_hi90_price,
                source=f"options_planner_{chosen.plan_id}",
            )
        st.rerun()

    if b3.button(
        "Post Options Plan to Discord",
        use_container_width=True,
        key="opt_pl_discord",
        help="Sends the exact strikes, expiration, max profit/loss, and OptionsANIMAL exit rules to your Discord webhook.",
    ):
        payload = _options_discord_payload(chosen)
        plain = f"{chosen.title}: " + "; ".join(f"{t.ticker} {t.strategy} {t.legs_summary}" for t in chosen.trades)
        try:
            statuses = send_alert_message(plain, discord_payload=payload, channel="options")
            st.info(" · ".join(statuses))
        except Exception as exc:
            st.error(f"Discord post failed: {exc}")

    if opt_logged:
        st.caption(
            f"✓ Underlying forecasts for **{chosen.title}** are locked in your **Live Prediction Ledger** (auto-grades on **{opt_target_d}** in **Model Track Record**)."
        )

    _render_eli5_card(chosen.title, explain_options_plan_eli5(chosen), broker_label="Exact Broker Order Ticket")

    st.markdown(f"**Execution & OptionsANIMAL Management Rules for {chosen.title}:**")
    st.markdown(f"- **Entry:** {chosen.entry_advice}")
    st.markdown(f"- **Exit / Adjustment:** {chosen.exit_advice}")

    rows = [
        {
            "Ticker": t.ticker,
            "Strategy": t.strategy,
            "Direction": t.direction,
            "Research": t.yahoo_url,
            "Expiration": f"{t.expiration} ({t.dte_calendar}d)",
            "Contracts": t.contracts,
            "Exact Strikes / Legs": t.legs_summary,
            "Capital ($)": t.capital_required,
            "Max Profit ($)": t.max_profit if t.max_profit is not None else float("nan"),
            "Max Loss ($)": t.max_loss,
            "Breakeven": t.breakeven_text,
            "Prob. Profit (%)": t.prob_profit_pct,
            "ATM IV (%)": t.atm_iv_pct,
            "Liquidity": t.liquidity_grade,
            "Earnings Check": t.earnings_warning,
        }
        for t in chosen.trades
    ]
    o_df = pd.DataFrame(rows)
    o_cfg = column_help_fn(list(o_df.columns))
    o_cfg.update(
        {
            "Contracts": st.column_config.NumberColumn("Contracts", format="%d"),
            "Capital ($)": st.column_config.NumberColumn("Capital ($)", format="$%.2f", help="Exact debit paid or collateral required for this spread."),
            "Max Profit ($)": st.column_config.NumberColumn("Max Profit ($)", format="$%.2f", help="Maximum gain at expiration (blank = uncapped on Long Call)."),
            "Max Loss ($)": st.column_config.NumberColumn("Max Loss ($)", format="$%.2f", help="Hard defined worst-case loss."),
            "Prob. Profit (%)": st.column_config.NumberColumn("Prob. Profit (%)", format="%.1f%%", help="Probability of finishing profitable under TimesFM's calibrated distribution."),
            "ATM IV (%)": st.column_config.NumberColumn("ATM IV (%)", format="%.1f%%", help="Annualized at-the-money implied volatility."),
        }
    )
    st.dataframe(o_df, use_container_width=True, hide_index=True, column_config=o_cfg)

    section_title_fn(
        f"{chosen.title} — Expiration P&L Payoff Profile",
        "Shows exact profit or loss in USD at expiration across underlying percentage moves from -28% to +28%.",
    )
    st.plotly_chart(_option_trade_payoff_chart(chosen), use_container_width=True)
    _render_derivatives_paper_book("Options", section_title_fn)


# =============================================================================
# MODE 3: FUTURES 3-PLANNER
# =============================================================================
def _render_futures_planner(
    get_forecaster_fn: Callable[[], TimesFM2p5Forecaster],
    section_title_fn: Callable[[str, str], None],
    info_icon_fn: Callable[[str, bool], str],
    column_help_fn: Callable[[list[str]], dict[str, st.column_config.Column]],
) -> None:
    section_title_fn(
        "1. Configure Your Futures Capital, Leverage Guardrails & Horizon",
        "TimesFM 2.5 scans global futures (Equity Indexes, Gold, Oil, Treasuries, CME Bitcoin) and automatically checks CME Micro/E-mini overnight margin rules. For accounts under $2,000, it safely maps to unlevered Futures ETF Proxies so you cannot be margin-called.",
    )
    f1, f2, f3, f4 = st.columns([1.2, 1.3, 1.5, 1.4])
    with f1:
        budget = st.number_input(
            "Futures Account Capital ($)",
            min_value=500,
            max_value=5_000_000,
            value=5_000,
            step=500,
            key="fut_pl_budget",
            help="Enter $1,000 to see safe zero-margin-call Futures ETF Proxy plans, or $3,000–$50,000+ to size real CME Micro & E-mini Futures with safe overnight cash cushions.",
        )
    with f2:
        risk_appetite = st.selectbox(
            "Your Risk Appetite",
            ["Conservative", "Balanced", "Growth", "Aggressive"],
            index=1,
            key="fut_pl_risk",
            help="Controls margin cap, effective leverage, and which of the 3 plans is highlighted as your Best Match.",
        )
    with f3:
        timeline_key = st.selectbox(
            "Trading Horizon",
            list(FUTURES_TIMELINE_MAP.keys()),
            index=1,
            key="fut_pl_timeline",
            help="Forecast horizon used by TimesFM 2.5 to set directional bias, stop-losses, and profit targets.",
        )
    with f4:
        allow_short = st.checkbox(
            "Allow Short Positions (Two-Way Futures)",
            value=True,
            key="fut_pl_short",
            help="When checked, futures plans can go SHORT on contracts where TimesFM projects a negative return.",
        )
        include_comm = st.checkbox(
            "Include Gold & Crude Oil Futures",
            value=True,
            key="fut_pl_comm",
            help="Includes COMEX Gold (MGC/GC) and NYMEX Crude Oil (MCL/CL) for inflation & macro diversification.",
        )
        include_crypto = st.checkbox(
            "Include CME Bitcoin Futures (MBT/BTC)",
            value=False,
            key="fut_pl_crypto",
            help="Optionally includes regulated CME Micro Bitcoin Futures (high volatility).",
        )

    f_inputs = FuturesPlannerInputs(
        budget=float(budget),
        risk_appetite=risk_appetite,
        timeline_key=timeline_key,
        allow_short=allow_short,
        include_commodities=include_comm,
        include_crypto_futures=include_crypto,
    )

    if st.button(
        f"Generate 3 Margin-Safe Futures Plans for ${budget:,.0f} on GPU",
        type="primary",
        use_container_width=True,
        key="fut_pl_gen_btn",
        help="Runs batched TimesFM 2.5 GPU forecasts across global futures and computes exact Micro/Mini contracts, overnight margin buffers, and bracket stop/target levels.",
    ):
        forecaster = get_forecaster_fn()
        with st.spinner("Scanning global futures with TimesFM 2.5 on GPU & sizing margin-safe plans..."):
            try:
                fut_plans = generate_three_futures_plans(f_inputs, forecaster)
                ts_now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                st.session_state["fut_pl_plans"] = fut_plans
                st.session_state["fut_pl_last_inputs"] = f_inputs
                st.session_state["fut_pl_updated_at"] = ts_now
                save_persisted_values(
                    {"fut_pl_plans": fut_plans, "fut_pl_last_inputs": f_inputs, "fut_pl_updated_at": ts_now}
                )
                best_f = next((p for p in fut_plans if p.is_best_match), fut_plans[1] if len(fut_plans) > 1 else fut_plans[0])
                ExperimentsLog().log_experiment(
                    exp_type="Futures Plan",
                    title=f"Futures 3-Plan (${f_inputs.budget:,.0f} · {f_inputs.risk_appetite})",
                    budget=f_inputs.budget,
                    risk_profile=f_inputs.risk_appetite,
                    horizon=str(FUTURES_TIMELINE_MAP[f_inputs.timeline_key]["label"]),
                    tickers=[pos.trade_symbol for p in fut_plans for pos in p.positions],
                    headline=f"Best Match: {best_f.title} — Margin ${best_f.total_margin_used:,.0f}, Leverage {best_f.effective_leverage:.2f}x, Stop Risk -${best_f.total_risk_to_stops:,.0f} / Target +${best_f.total_target_gain:,.0f}",
                    key_metric=f"Target +${best_f.total_target_gain:,.0f} / Stop -${best_f.total_risk_to_stops:,.0f}",
                    inputs={
                        "budget": f_inputs.budget,
                        "risk_appetite": f_inputs.risk_appetite,
                        "timeline": f_inputs.timeline_key,
                        "allow_short": f_inputs.allow_short,
                        "include_commodities": f_inputs.include_commodities,
                        "include_crypto_futures": f_inputs.include_crypto_futures,
                    },
                    details=[
                        {
                            "plan": p.title,
                            "best_match": p.is_best_match,
                            "uses_etf_proxy": p.uses_etf_proxy,
                            "margin_used": p.total_margin_used,
                            "free_cash_buffer": p.free_cash_buffer,
                            "leverage": p.effective_leverage,
                            "risk_to_stops": p.total_risk_to_stops,
                            "target_gain": p.total_target_gain,
                            "positions": [
                                {
                                    "symbol": pos.trade_symbol,
                                    "mode": pos.mode,
                                    "side": pos.side,
                                    "qty": pos.contracts,
                                    "margin": pos.margin_required,
                                    "stop": pos.stop_price,
                                    "target": pos.target_price,
                                }
                                for pos in p.positions
                            ],
                        }
                        for p in fut_plans
                    ],
                )
            except Exception as exc:
                st.error(f"Could not generate futures plans: {exc}")
                return

    fut_plans: list[RecommendedFuturesPlan] = st.session_state.get("fut_pl_plans", [])
    if not fut_plans:
        st.info(
            "Enter your capital (try **$1,000** for safe ETF Proxies or **$5,000–$15,000** for real CME Micro Futures) and click **Generate 3 Margin-Safe Futures Plans**."
        )
        _render_derivatives_paper_book("Futures", section_title_fn)
        return

    st.divider()
    if any(p.uses_etf_proxy for p in fut_plans):
        st.warning(fut_plans[0].margin_safety_note)

    fh_l, fh_r = st.columns([4.2, 1.0])
    with fh_l:
        ts_lbl = st.session_state.get("fut_pl_updated_at", "")
        ts_suffix = f" · Saved {ts_lbl}" if ts_lbl else ""
        section_title_fn(
            f"2. Your 3 Tailored Futures Plans (${fut_plans[0].budget:,.0f}{ts_suffix})",
            "Auto-saved to disk so refreshing your browser never loses these plans. Every plan calculates real notional exposure, effective leverage, overnight initial margin, and bracket stops.",
        )
    with fh_r:
        if st.button("Clear Saved Plans", key="fut_pl_clear", use_container_width=True):
            for k in ("fut_pl_plans", "fut_pl_last_inputs", "fut_pl_updated_at"):
                st.session_state.pop(k, None)
            delete_persisted_keys(["fut_pl_plans", "fut_pl_last_inputs", "fut_pl_updated_at"])
            st.rerun()

    cols = st.columns(3)
    for idx, plan in enumerate(fut_plans):
        badge_html = (
            '<span style="background:#10B981; color:#0B0F17; padding:2px 9px; border-radius:999px; font-size:0.74rem; font-weight:800; margin-left:8px;">★ BEST MATCH</span>'
            if plan.is_best_match
            else ""
        )
        pos_html = "".join(
            f"<li><b>{p.side} {p.trade_symbol}</b> ({'%.2f sh' % p.contracts if 'Proxy' in p.mode else '%d×' % int(p.contracts)}) — Margin/Cap <b>${p.margin_required:,.0f}</b></li>"
            for p in plan.positions
        )
        tip = "Effective Leverage = Total Notional Exposure ÷ Your Account Capital. Always keep a large free-cash buffer for overnight futures swings."
        with cols[idx]:
            st.markdown(
                f"""
                <div class="exec-card" style="border-left-color:{plan.accent_color}; min-height: 410px;">
                  <h4>{html.escape(plan.title)}{badge_html}{info_icon_fn(tip, False)}</h4>
                  <div style="color:#94A3B8; font-size:0.84rem; margin-bottom:10px;">{html.escape(plan.subtitle)}</div>
                  <div style="background:#0B1220; border:1px solid #1E293B; border-radius:8px; padding:10px 12px; margin-bottom:10px; font-size:0.88rem;">
                    <div><b>Margin / Free Buffer:</b> <span style="color:{plan.accent_color}; font-weight:700;">${plan.total_margin_used:,.0f}</span> / ${plan.free_cash_buffer:,.0f}</div>
                    <div><b>Notional (Leverage):</b> ${plan.total_notional:,.0f} (<b>{plan.effective_leverage:.2f}×</b>)</div>
                    <div><b>Stop Risk / Target:</b> <span style="color:#EF4444;">-${plan.total_risk_to_stops:,.0f}</span> / <span style="color:#10B981;">+${plan.total_target_gain:,.0f}</span> · <b>Prob:</b> {plan.avg_prob_profit:.0f}%</div>
                  </div>
                  <p style="font-size:0.86rem; margin-bottom:8px;">{html.escape(plan.why_this_plan)}</p>
                  <ul style="font-size:0.85rem; margin-top:4px;">{pos_html}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

    section_title_fn(
        "Visual Comparison: Stop Risk, Target Gain & Margin Cushion",
        "Green = Target Gain, Red = Dollar Risk to Stop-Loss, Amber = Margin/Capital Used, Blue = Free Cash Buffer.",
    )
    st.plotly_chart(_futures_compare_chart(fut_plans), use_container_width=True)

    st.divider()
    section_title_fn(
        "3. Inspect & Manage Your Selected Futures Plan 100% Inside the App",
        "Review exact contract sizing, entry, bracket stop-loss, profit target, and 1-click paper execution.",
    )
    def_idx = next((i for i, p in enumerate(fut_plans) if p.is_best_match), 1)
    pick_title = st.radio(
        "Select Active Futures Plan",
        [p.title for p in fut_plans],
        index=def_idx,
        horizontal=True,
        key="fut_pl_pick",
    )
    chosen = next(p for p in fut_plans if p.title == pick_title)

    st.info(chosen.margin_safety_note)

    last_fi: FuturesPlannerInputs = st.session_state.get("fut_pl_last_inputs", f_inputs)
    fut_h_days = int(FUTURES_TIMELINE_MAP[last_fi.timeline_key]["days"])
    fut_adopted = _is_deriv_plan_adopted("Futures", chosen.title, [p.trade_symbol for p in chosen.positions])
    fut_logged, fut_target_d = _is_plan_logged_in_ledger([p.root_symbol for p in chosen.positions], fut_h_days)

    b1, b2, b3 = st.columns(3)
    if b1.button(
        "✓ Adopted in Futures Paper Book" if fut_adopted else f"Adopt in Futures Paper Book (${chosen.total_margin_used:,.0f})",
        type="secondary" if fut_adopted else "primary",
        use_container_width=True,
        disabled=fut_adopted,
        key=f"fut_pl_adopt_{chosen.plan_id}",
        help=(
            "Already open in your Futures Paper Book (track live P&L in My Experiments or below)."
            if fut_adopted
            else "Saves every contract (or ETF proxy leg) in this Futures plan into your built-in SQLite Futures Paper Book for tracking live P&L."
        ),
    ):
        journal = DerivativesPaperJournal()
        for p in chosen.positions:
            journal.open_position(
                asset_type="Futures",
                plan_title=chosen.title,
                ticker=p.trade_symbol,
                strategy=p.mode,
                direction=p.side,
                legs_summary=f"{p.side} {p.trade_symbol} @ ${p.entry_price:,.2f} (Notional ${p.notional_value:,.0f})",
                expiration="Front-Month / Roll",
                contracts=p.contracts,
                entry_spot=p.entry_price,
                capital_reserved=p.margin_required,
                max_profit=p.dollar_gain_to_target,
                max_loss=p.dollar_risk_to_stop,
                stop_level=p.stop_price,
                target_level=p.target_price,
                management_rule=p.management_rule,
            )
        st.rerun()

    if b2.button(
        f"✓ Logged to Prediction Ledger ({len(chosen.positions)})" if fut_logged else "Log Futures to Prediction Ledger",
        use_container_width=True,
        disabled=fut_logged,
        key=f"fut_pl_ledger_{chosen.plan_id}",
        help=(
            f"Already locked into your SQLite Prediction Ledger — will auto-grade on {fut_target_d} under Model Track Record."
            if fut_logged
            else "Locks today's TimesFM forecasts for these futures roots into SQLite so Model Track Record grades real accuracy at the end of your horizon."
        ),
    ):
        ledger = LivePredictionLedger()
        today_s = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        for p in chosen.positions:
            pred_mid = p.entry_price * (1.0 + p.tfm_move_pct / 100.0)
            ledger.log_prediction(
                ticker=p.root_symbol,
                origin_date=today_s,
                horizon_days=fut_h_days,
                spot_price=p.entry_price,
                pred_mid=pred_mid,
                pred_lo10=min(p.stop_price, p.target_price),
                pred_hi90=max(p.stop_price, p.target_price),
                source=f"futures_planner_{chosen.plan_id}",
            )
        st.rerun()

    if b3.button(
        "Post Futures Plan to Discord",
        use_container_width=True,
        key="fut_pl_discord",
        help="Posts the exact contracts, margin cushion, stops, and targets to your saved Discord webhook.",
    ):
        payload = _futures_discord_payload(chosen)
        plain = f"{chosen.title}: " + "; ".join(f"{p.side} {p.trade_symbol} ({p.mode})" for p in chosen.positions)
        try:
            statuses = send_alert_message(plain, discord_payload=payload, channel="futures")
            st.info(" · ".join(statuses))
        except Exception as exc:
            st.error(f"Discord post failed: {exc}")

    if fut_logged:
        st.caption(
            f"✓ Futures forecasts for **{chosen.title}** are locked in your **Live Prediction Ledger** (auto-grades on **{fut_target_d}** in **Model Track Record**)."
        )

    _render_eli5_card(chosen.title, explain_futures_plan_eli5(chosen), broker_label="Exact Broker Order Ticket")

    st.markdown(f"**Execution & Risk Management Rules for {chosen.title}:**")
    st.markdown(f"- **Entry:** {chosen.entry_advice}")
    st.markdown(f"- **Risk & Margin Rule:** {chosen.risk_advice}")

    f_rows = [
        {
            "Contract": p.trade_symbol,
            "Instrument": p.instrument_name,
            "Mode": p.mode,
            "Side": p.side,
            "Research": p.yahoo_url,
            "Qty": p.contracts,
            "Entry ($)": p.entry_price,
            "Notional ($)": p.notional_value,
            "Margin / Cap ($)": p.margin_required,
            "Stop ($)": p.stop_price,
            "Risk to Stop ($)": p.dollar_risk_to_stop,
            "Target ($)": p.target_price,
            "Target Gain ($)": p.dollar_gain_to_target,
            "Prob. Profit (%)": p.prob_profit_pct,
            "Trend": p.trend,
        }
        for p in chosen.positions
    ]
    f_df = pd.DataFrame(f_rows)
    f_cfg = column_help_fn(list(f_df.columns))
    f_cfg.update(
        {
            "Qty": st.column_config.NumberColumn("Qty", format="%.2f", help="Contracts (for Micro/E-mini Futures) or fractional shares (for ETF Proxy)."),
            "Entry ($)": st.column_config.NumberColumn("Entry ($)", format="$%.2f"),
            "Notional ($)": st.column_config.NumberColumn("Notional ($)", format="$%.0f", help="Total market value controlled by this position."),
            "Margin / Cap ($)": st.column_config.NumberColumn("Margin / Cap ($)", format="$%.0f", help="Estimated overnight initial margin (or cash allocated for ETF proxy)."),
            "Stop ($)": st.column_config.NumberColumn("Stop ($)", format="$%.2f", help="Hard bracket stop-loss price."),
            "Risk to Stop ($)": st.column_config.NumberColumn("Risk to Stop ($)", format="$%.0f", help="Estimated dollar loss if stopped out at the stop price."),
            "Target ($)": st.column_config.NumberColumn("Target ($)", format="$%.2f", help="TimesFM upside/downside profit target."),
            "Target Gain ($)": st.column_config.NumberColumn("Target Gain ($)", format="$%.0f", help="Estimated dollar gain if target is hit."),
            "Prob. Profit (%)": st.column_config.NumberColumn("Prob. Profit (%)", format="%.1f%%"),
        }
    )
    st.dataframe(f_df, use_container_width=True, hide_index=True, column_config=f_cfg)
    _render_derivatives_paper_book("Futures", section_title_fn)


# =============================================================================
# UNIFIED TAB 1 ENTRYPOINT
# =============================================================================
def render_investment_planner_tab(
    get_forecaster_fn: Callable[[], TimesFM2p5Forecaster],
    section_title_fn: Callable[[str, str], None],
    info_icon_fn: Callable[[str, bool], str],
    column_help_fn: Callable[[list[str]], dict[str, st.column_config.Column]],
) -> None:
    _hydrate_planner_session()
    st.subheader(
        "Personal Investment & Trade Planner (3 Tailored Plans · Managed 100% Inside the App)",
        help="Choose Stocks & ETFs, Defined-Risk Options, or Margin-Safe Futures. Enter your budget, risk comfort, and timeline — TimesFM 2.5 scans live markets on your GPU and generates 3 complete plans you can adopt, track, log, and share in 1 click.",
    )

    mode_opts = ["Stocks & ETFs (3 Plans)", "Options (3 Defined-Risk Plans)", "Futures (3 Margin-Safe Plans)"]
    saved_mode = load_persisted_state().get("planner_mode")
    default_mode_idx = mode_opts.index(saved_mode) if saved_mode in mode_opts else 0

    planner_mode = st.radio(
        "Choose Asset Class to Plan",
        mode_opts,
        index=default_mode_idx,
        horizontal=True,
        key="planner_asset_class_mode",
        help="Switch between long-term/swing Stock & ETF portfolios, OptionsANIMAL-aligned defined-risk Options spreads, and CME Micro/E-mini Futures (with automatic ETF Proxy protection for smaller budgets).",
    )
    if planner_mode != saved_mode:
        save_persisted_values({"planner_mode": planner_mode})
    st.divider()

    if planner_mode == "Stocks & ETFs (3 Plans)":
        _render_stocks_planner(get_forecaster_fn, section_title_fn, info_icon_fn, column_help_fn)
    elif planner_mode == "Options (3 Defined-Risk Plans)":
        _render_options_planner(get_forecaster_fn, section_title_fn, info_icon_fn, column_help_fn)
    else:
        _render_futures_planner(get_forecaster_fn, section_title_fn, info_icon_fn, column_help_fn)
