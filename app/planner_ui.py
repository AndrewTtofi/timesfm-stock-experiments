from __future__ import annotations

import html
from datetime import datetime, timezone
from typing import Callable

import pandas as pd
import streamlit as st

from app.analytics import asset_links
from app.charts import compare_scenarios_chart, scenario_fan_chart
from src.evaluation.prediction_ledger import LivePredictionLedger
from src.models.timesfm_2p5 import TimesFM2p5Forecaster
from src.trading.alerts import send_alert_message
from src.trading.paper_broker import LocalPaperBroker
from src.trading.planner import (
    TIMELINE_MAP,
    PlannerInputs,
    RecommendedPlan,
    generate_three_recommended_plans,
)


def _plan_discord_payload(plan: RecommendedPlan, inputs: PlannerInputs) -> dict[str, object]:
    sc = plan.scenario
    fields = [
        {
            "name": "Plan Summary",
            "value": (
                f"**Starting:** `${inputs.amount:,.0f}` · **Monthly Add:** `${inputs.monthly_contribution:,.0f}` · "
                f"**Horizon:** `{sc.horizon_days} trading days`\n"
                f"**Median Projected:** `${sc.expected_final:,.0f}` · **Downside (10%):** `${sc.downside_10_final:,.0f}` · "
                f"**Upside (90%):** `${sc.upside_90_final:,.0f}`\n"
                f"**Prob. of Profit:** `{sc.prob_profit:.0f}%` · **1-in-10 Worst Dip:** `{sc.worst_10_drawdown_pct:.1f}%`"
            ),
            "inline": False,
        }
    ]
    for h in plan.holdings:
        links = asset_links(h.ticker)
        fields.append(
            {
                "name": f"{h.ticker} ({h.name}) — {h.weight_pct:.0f}% (${h.dollars:,.0f})",
                "value": (
                    f"**Role:** {h.role} · **Shares:** `{h.shares:.4f}` @ `${h.current_price:,.2f}`\n"
                    f"**Trend:** {h.trend} · **Stop:** `${h.stop_loss:,.2f}` · **Target:** `${h.target_price:,.2f}`\n"
                    f"[Yahoo Finance]({links['yahoo']}) · [TradingView]({links['tradingview']})"
                ),
                "inline": False,
            }
        )
    return {
        "username": "TimesFM Investment Planner",
        "embeds": [
            {
                "title": f"Recommended Plan: {plan.title} (${inputs.amount:,.0f})",
                "description": f"{plan.why_this_plan}\n*(Educational research powered by Google TimesFM 2.5 — not financial advice.)*",
                "color": 0x10B981,
                "fields": fields[:25],
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        ],
    }


def render_investment_planner_tab(
    get_forecaster_fn: Callable[[], TimesFM2p5Forecaster],
    section_title_fn: Callable[[str, str], None],
    info_icon_fn: Callable[[str, bool], str],
    column_help_fn: Callable[[list[str]], dict[str, st.column_config.Column]],
) -> None:
    st.subheader(
        "Personal Investment Planner (3 Tailored Plans · Managed 100% Inside the App)",
        help="Tell the app how much you want to invest, your risk comfort, timeline, and preferences. TimesFM 2.5 scans live markets on your GPU and builds 3 complete, ready-to-adopt plans (Conservative, Balanced, Growth) with exact dollar amounts, realistic outcome ranges, and 1-click paper execution.",
    )

    # --- Step 1: User Inputs ---
    section_title_fn(
        "1. Tell Us Your Goal, Budget & Risk Appetite",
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
        f"Generate 3 Recommended Plans for ${amount:,.0f} on GPU",
        type="primary",
        use_container_width=True,
        key="pl_generate_btn",
        help="Fetches live Yahoo Finance prices, runs TimesFM 2.5 on your RTX 5080 across all candidate assets, and simulates 1,500 correlated paths for each of the 3 plans.",
    ):
        forecaster = get_forecaster_fn()
        with st.spinner("Analyzing live markets with TimesFM 2.5 on GPU & building your 3 tailored plans..."):
            try:
                plans = generate_three_recommended_plans(inputs, forecaster)
                st.session_state["pl_plans"] = plans
                st.session_state["pl_last_inputs"] = inputs
            except Exception as exc:
                st.error(f"Could not generate plans: {exc}")
                return

    plans: list[RecommendedPlan] = st.session_state.get("pl_plans", [])
    last_inputs: PlannerInputs = st.session_state.get("pl_last_inputs", inputs)

    if not plans:
        st.info(
            "Enter your investment amount (e.g. **$1,000**), pick your risk appetite & timeline above, and click **Generate 3 Recommended Plans** to get 3 complete, ready-to-manage portfolios."
        )
        return

    # --- Step 2: 3 Recommended Plan Cards Side-by-Side ---
    st.divider()
    section_title_fn(
        f"2. Your 3 Tailored Plans (${last_inputs.amount:,.0f} · {TIMELINE_MAP[last_inputs.timeline_key]['label']})",
        "Every plan is constructed dynamically from live market trends and TimesFM 2.5 calibrated forecasts. The highlighted card best matches your stated risk appetite & goal.",
    )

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

    # Side-by-side visual comparison chart
    section_title_fn(
        "Visual Comparison: All 3 Plans Side-by-Side",
        "Left: projected median dollar paths over your timeline. Right: ending dollar value with 10th-to-90th percentile downside/upside bars.",
    )
    st.plotly_chart(compare_scenarios_chart([p.scenario for p in plans]), use_container_width=True)

    # --- Step 3: Inspect & Manage Selected Plan 100% From the App ---
    st.divider()
    section_title_fn(
        "3. Choose a Plan to Inspect & Manage Directly in the App",
        "Select any of the 3 plans below to see exact dollar/share orders, TimesFM stop-losses, clickable research links, historical crisis stress tests, and 1-click actions to execute or track it.",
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

    # Action bar — 100% managed from inside the app!
    a1, a2, a3, a4 = st.columns(4)
    if a1.button(
        f"Adopt in Paper Portfolio (${last_inputs.amount:,.0f})",
        type="primary",
        use_container_width=True,
        help="Resets your built-in SQLite Local Paper Portfolio to this exact dollar amount and automatically executes all holdings with TimesFM stop-losses & targets — track live P&L anytime in Trade Desk & Paper!",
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
            f"Adopted **{chosen.title}** into your Local Paper Portfolio ({filled} holdings filled)! Open the **Trade Desk & Paper** tab to monitor live P&L, stop-losses, and audit logs."
        )

    if a2.button(
        "Send All 3 to Scenario Studio",
        use_container_width=True,
        help="Saves all 3 generated plans into Scenario Studio so you can apply custom crash or bull stress tests to them.",
    ):
        st.session_state["saved_scenarios"] = [p.scenario for p in plans]
        st.session_state["last_scenario_result"] = chosen.scenario
        st.success("All 3 plans loaded into **Scenario Studio**! Switch to that tab to run custom stress shocks.")

    if a3.button(
        "Log Plan to Prediction Ledger",
        use_container_width=True,
        help="Locks today's TimesFM forecasts for every asset in this plan into your SQLite Prediction Ledger so the app automatically grades accuracy when your timeline ends.",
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
        st.success(f"Logged {len(chosen.holdings)} assets from **{chosen.title}** to your **Live Prediction Ledger** (visible under Model Track Record).")

    if a4.button(
        "Post Plan to Discord",
        use_container_width=True,
        help="Posts this exact recommended plan (dollar allocations, shares, stop-losses, and clickable links) to your saved Discord Webhook.",
    ):
        payload = _plan_discord_payload(chosen, last_inputs)
        plain_txt = f"{chosen.title} (${last_inputs.amount:,.0f}): " + ", ".join(
            f"{h.ticker} {h.weight_pct:.0f}% (${h.dollars:,.0f})" for h in chosen.holdings
        )
        try:
            statuses = send_alert_message(plain_txt, discord_payload=payload)
            st.info(" · ".join(statuses))
        except Exception as exc:
            st.error(f"Discord post failed: {exc}")

    # Exact Holdings Order Breakdown Table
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
            "Role": st.column_config.Column("Role", help="Job this holding plays inside your portfolio (core growth, safety bond, gold hedge, cash yield)."),
            "Weight (%)": st.column_config.NumberColumn("Weight (%)", format="%.1f%%", help="Percentage of your investment allocated here."),
            "Allocate ($)": st.column_config.NumberColumn("Allocate ($)", format="$%.2f", help="Exact dollar amount to put into this asset."),
            "Live Price ($)": st.column_config.NumberColumn("Live Price ($)", format="$%.2f", help="Latest live market price from Yahoo Finance."),
            "Est. Shares": st.column_config.NumberColumn("Est. Shares", format="%.4f", help="Fractional shares purchased with the allocated dollar amount."),
            "Stop Alert ($)": st.column_config.NumberColumn("Stop Alert ($)", format="$%.2f", help="TimesFM 10% downside protective alert level."),
            "Upside Target ($)": st.column_config.NumberColumn("Upside Target ($)", format="$%.2f", help="TimesFM 90% upside target level over your chosen horizon."),
        }
    )
    st.dataframe(h_df, use_container_width=True, hide_index=True, column_config=h_cfg)

    # Outcome Cone + Historical Stress Replay side-by-side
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
