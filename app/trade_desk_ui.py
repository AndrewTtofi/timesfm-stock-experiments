from __future__ import annotations

import html
from typing import Callable

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.analytics import (
    DEFAULT_UNIVERSE,
    asset_links,
    asset_name,
    get_full_asset_directory,
)
from app.charts import BG_PAPER, BG_PLOT, GRID_COLOR, TEXT_PRIMARY
from src.data.loader import fetch_live_ohlcv
from src.models.timesfm_2p5 import TimesFM2p5Forecaster
from src.trading.alerts import (
    build_discord_suggestions_payload,
    format_suggestions_message,
    load_alert_settings,
    save_alert_settings,
    send_alert_message,
    send_discord_test_message,
)
from src.trading.paper_broker import AlpacaPaperBroker, LocalPaperBroker, PortfolioSnapshot
from src.trading.signals import RiskGuardrails, TradeSuggestion, generate_trade_suggestions


def _paper_equity_chart(eq_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if not eq_df.empty:
        ts = pd.to_datetime(eq_df["timestamp"])
        fig.add_trace(
            go.Scatter(
                x=ts,
                y=eq_df["total_equity"],
                mode="lines+markers",
                line=dict(color="#10B981", width=2.4),
                marker=dict(size=5),
                fill="tozeroy",
                fillcolor="rgba(16, 185, 129, 0.14)",
                name="Paper Equity ($)",
                hovertemplate="Time: %{x}<br>Equity: $%{y:,.2f}<extra></extra>",
            )
        )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=BG_PAPER,
        plot_bgcolor=BG_PLOT,
        font=dict(color=TEXT_PRIMARY, size=12),
        title=dict(text="Paper Portfolio Equity History ($)", font=dict(size=14), x=0.01),
        margin=dict(l=48, r=20, t=50, b=36),
        height=280,
    )
    fig.update_xaxes(gridcolor=GRID_COLOR)
    fig.update_yaxes(gridcolor=GRID_COLOR, title_text="Equity ($)")
    return fig


def _fetch_live_prices_map(tickers: list[str]) -> dict[str, float]:
    prices: dict[str, float] = {}
    for sym in set(tickers):
        try:
            df = fetch_live_ohlcv(sym, interval="1d", period="5d", auto_adjust=True)
            prices[sym] = float(df["close"].iloc[-1])
        except Exception:
            pass
    return prices


def render_trade_desk_tab(
    get_forecaster_fn: Callable[[], TimesFM2p5Forecaster],
    section_title_fn: Callable[[str, str], None],
    info_icon_fn: Callable[[str, bool], str],
    column_help_fn: Callable[[list[str]], dict[str, st.column_config.Column]],
) -> None:
    st.subheader(
        "Automated Trade Suggestions & Paper Trading Desk",
        help="Generate volatility-targeted, risk-guarded trade tickets powered by TimesFM 2.5's calibrated 10%–90% uncertainty bands, then approve and execute them in your zero-risk Local Paper Portfolio or Alpaca Paper Trading account.",
    )

    # --- 1. Execution Mode Selector (Local SQLite vs Alpaca Paper API) ---
    b_col1, b_col2, b_col3 = st.columns([2.2, 1.5, 1.3])
    with b_col1:
        broker_mode = st.radio(
            "Execution Mode (100% Paper — Zero Real Money Risk)",
            ["Local Paper Portfolio (Built-In SQLite)", "Alpaca Paper API (Optional Free Broker)"],
            horizontal=True,
            key="td_broker_mode",
            help="Local Paper Portfolio works instantly with zero external accounts. Alpaca Paper connects to paper-api.alpaca.markets using keys in .env or entered below.",
        )
    with b_col2:
        reset_amt = st.number_input(
            "Reset / Starting Paper Cash ($)",
            min_value=1_000,
            max_value=1_000_000,
            value=10_000,
            step=5_000,
            key="td_reset_amt",
            help="Choose how much simulated starting cash to fund your local paper portfolio with.",
        )
    with b_col3:
        st.write("")
        st.write("")
        if st.button(
            "Reset Local Paper Account",
            use_container_width=True,
            help="Clears all simulated local positions & orders and resets your paper cash to the selected starting amount.",
        ):
            LocalPaperBroker().reset_portfolio(float(reset_amt))
            st.session_state.pop("td_suggestions", None)
            st.success(f"Local paper portfolio reset to ${reset_amt:,.0f}.")
            st.rerun()

    use_alpaca = broker_mode.startswith("Alpaca")
    local_broker = LocalPaperBroker()
    alpaca_broker: AlpacaPaperBroker | None = None

    if use_alpaca:
        with st.expander("Alpaca Paper API Credentials (Locked to paper-api.alpaca.markets)", expanded=True):
            a1, a2 = st.columns(2)
            key_in = a1.text_input("ALPACA_API_KEY", type="password", key="alp_key", help="Paste your free Alpaca Paper key (or set ALPACA_API_KEY in .env).")
            sec_in = a2.text_input("ALPACA_SECRET_KEY", type="password", key="alp_sec", help="Paste your free Alpaca Paper secret (or set ALPACA_SECRET_KEY in .env).")
            alpaca_broker = AlpacaPaperBroker(api_key=key_in or None, secret_key=sec_in or None)
            if not alpaca_broker.is_configured:
                st.info("Enter your free Alpaca Paper keys above (or in `.env`), or switch back to **Local Paper Portfolio** to test immediately with $0 setup.")
                return

    # --- 2. Load Live Portfolio Snapshot ---
    try:
        if use_alpaca and alpaca_broker is not None:
            snap: PortfolioSnapshot = alpaca_broker.get_snapshot()
        else:
            held_raw = local_broker.get_positions_raw()
            live_prices = _fetch_live_prices_map(list(held_raw.keys())) if held_raw else {}
            snap = local_broker.get_snapshot(live_prices, record_history=False)
    except Exception as exc:
        st.error(f"Could not connect to broker: {exc}")
        return

    # Top Portfolio KPI Cards
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric(
        "Total Paper Equity",
        f"${snap.total_equity:,.2f}",
        f"{snap.total_return_pct:+.2f}% total",
        help="Cash + live market value of all open paper holdings.",
    )
    m2.metric(
        "Available Cash",
        f"${snap.cash:,.2f}",
        f"{(snap.cash / max(snap.total_equity, 1.0))*100:.1f}% of account",
        help="Uninvested paper cash available for new trades and risk buffer.",
    )
    m3.metric(
        "Invested Value",
        f"${snap.invested_value:,.2f}",
        f"{len(snap.positions)} open positions",
        help="Total current dollar value of your active paper positions.",
    )
    m4.metric(
        "Unrealized P&L",
        f"${snap.unrealized_pnl:+,.2f}",
        f"{snap.unrealized_pnl_pct:+.2f}%",
        help="Open gain or loss across currently held positions based on latest live Yahoo Finance prices.",
    )
    m5.metric(
        "Drawdown From Peak",
        f"{snap.drawdown_pct:.2f}%",
        "Circuit-breaker ready",
        help="How far your paper account is below its highest recorded equity. If drawdown breaches your kill-switch, new buys are automatically blocked.",
    )

    # Current Open Positions + Stop Checker
    if snap.positions:
        section_title_fn(
            "Current Open Paper Positions",
            "Live holdings tracked in your paper account, including stop-loss and take-profit levels set from TimesFM's uncertainty bands.",
        )
        pos_rows = []
        for sym, p in snap.positions.items():
            w_pct = (p["market_value"] / max(snap.total_equity, 1.0)) * 100.0
            pos_rows.append(
                {
                    "Ticker": sym,
                    "Name": asset_name(sym),
                    "Research": asset_links(sym)["yahoo"],
                    "Shares": round(p["shares"], 4),
                    "Avg Cost ($)": round(p["avg_cost"], 2),
                    "Current Price ($)": round(p["live_price"], 2),
                    "Value ($)": round(p["market_value"], 2),
                    "Weight (%)": round(w_pct, 1),
                    "Unrealized P&L ($)": round(p["unrealized_pnl"], 2),
                    "Unrealized P&L (%)": round(p["unrealized_pnl_pct"], 2),
                    "Stop-Loss ($)": round(p["stop_loss"], 2) if p["stop_loss"] > 0 else None,
                    "Target ($)": round(p["take_profit"], 2) if p["take_profit"] > 0 else None,
                }
            )
        pos_df = pd.DataFrame(pos_rows)
        pos_col_cfg = column_help_fn(list(pos_df.columns))
        pos_col_cfg.update(
            {
                "Shares": st.column_config.Column("Shares", help="Number of fractional shares held."),
                "Avg Cost ($)": st.column_config.Column("Avg Cost ($)", help="Average purchase price per share."),
                "Value ($)": st.column_config.Column("Value ($)", help="Current dollar value (Shares × Current Price)."),
                "Weight (%)": st.column_config.Column("Weight (%)", help="Percentage of your total paper portfolio in this asset."),
                "Unrealized P&L ($)": st.column_config.Column("Unrealized P&L ($)", help="Current paper profit or loss in dollars."),
                "Unrealized P&L (%)": st.column_config.Column("Unrealized P&L (%)", help="Current paper profit or loss in percent."),
                "Stop-Loss ($)": st.column_config.Column("Stop-Loss ($)", help="Protective exit price anchored to TimesFM's 10th-percentile downside band."),
                "Target ($)": st.column_config.Column("Target ($)", help="Upside target price anchored to TimesFM's 90th-percentile band."),
            }
        )
        st.dataframe(pos_df, use_container_width=True, hide_index=True, column_config=pos_col_cfg)

        if not use_alpaca:
            act_c1, act_c2 = st.columns([1.4, 2.6])
            if act_c1.button(
                "Check Stop-Loss / Target Exits Now",
                use_container_width=True,
                help="Checks live prices against all open stop-loss and take-profit levels and automatically closes any triggered position.",
            ):
                live_p = {sym: p["live_price"] for sym, p in snap.positions.items()}
                hits = local_broker.check_and_execute_stops(live_p)
                if hits:
                    st.warning(f"Triggered {len(hits)} automatic exit(s): {hits}")
                    st.rerun()
                else:
                    st.info("No stop-loss or take-profit levels were triggered at current prices.")
            with act_c2:
                close_cols = st.columns(min(len(snap.positions), 4))
                for idx, sym in enumerate(list(snap.positions.keys())[:4]):
                    if close_cols[idx].button(f"Close {sym}", key=f"close_{sym}", use_container_width=True, help=f"Sell 100% of your paper position in {sym} at live market price."):
                        p = snap.positions[sym]
                        local_broker.execute_order(
                            sym,
                            "SELL",
                            p["market_value"],
                            p["live_price"],
                            source="manual_close",
                            rationale="Manual full position close from Trade Desk.",
                        )
                        local_broker.get_snapshot({k: v["live_price"] for k, v in snap.positions.items()}, record_history=True)
                        st.rerun()

    # --- 3. Strategy Controls & Risk Guardrails ---
    st.divider()
    section_title_fn(
        "Configure Trade Suggestion Engine & Risk Guardrails",
        "TimesFM 2.5 computes volatility-targeted weights (smaller positions for jumpy assets, larger for calm uptrends) while strictly enforcing every risk limit below.",
    )

    full_dir = get_full_asset_directory()
    all_syms = list(full_dir.keys())
    g1, g2, g3 = st.columns([2.0, 1.3, 1.3])
    with g1:
        universe = st.multiselect(
            "Candidate Assets to Scan for Trade Suggestions",
            options=all_syms,
            default=[s for s in DEFAULT_UNIVERSE if s in all_syms],
            format_func=lambda s: f"{s} — {full_dir[s]['name']}",
            key="td_universe",
            help="Assets TimesFM will score, volatility-size, and compare against your current portfolio. Any open holdings are automatically included too.",
        )
        horizon_choice = st.selectbox(
            "Suggestion Timeframe",
            ["Short-Term (5 Trading Days)", "Medium-Term (20 Trading Days / ~1 Month)", "Long-Term (60 Trading Days / ~3 Months)"],
            index=1,
            key="td_horizon",
            help="Forecast horizon used to measure TimesFM expected move, quantile skew, stop-loss band, and target price.",
        )
        horizon_days = 5 if "5" in horizon_choice else (20 if "20" in horizon_choice else 60)
    with g2:
        max_pos_pct = st.slider(
            "Max Position Size (%)",
            5.0,
            40.0,
            20.0,
            step=2.5,
            help="Hard cap: never allocate more than this % of your portfolio to a single asset.",
        )
        target_vol_pct = st.slider(
            "Target Annual Volatility (%)",
            6.0,
            30.0,
            15.0,
            step=1.0,
            help="Lower = calmer, smaller position sizes; higher = more aggressive sizing. TimesFM's predicted volatility scales each asset automatically.",
        )
        min_cash_pct = st.slider(
            "Minimum Cash Reserve (%)",
            0.0,
            50.0,
            10.0,
            step=5.0,
            help="Minimum percentage of your account always kept in safe cash.",
        )
    with g3:
        max_risk_trade = st.slider(
            "Max Risk Per Trade (%)",
            0.5,
            5.0,
            1.5,
            step=0.25,
            help="Caps position size so that hitting the TimesFM stop-loss cannot lose more than this % of your total account.",
        )
        max_dd_kill = st.slider(
            "Drawdown Kill-Switch (%)",
            5.0,
            30.0,
            12.0,
            step=1.0,
            help="Safety circuit-breaker: if total portfolio drawdown exceeds this %, all new BUY/ADD trades are automatically blocked.",
        )
        check_earnings = st.checkbox(
            "Check Upcoming Earnings Dates (halves size within 7d)",
            value=True,
            help="Queries Yahoo Finance's earnings calendar and cuts suggested position size by 50% if an earnings release is within 7 days.",
        )

    guardrails = RiskGuardrails(
        max_position_pct=max_pos_pct,
        min_cash_reserve_pct=min_cash_pct,
        target_annual_vol_pct=target_vol_pct,
        max_risk_per_trade_pct=max_risk_trade,
        max_drawdown_pct=max_dd_kill,
    )

    gen_col, approve_all_col, alert_col = st.columns([1.8, 1.5, 1.2])
    gen_clicked = gen_col.button(
        "Generate Live Trade Suggestions on GPU",
        type="primary",
        use_container_width=True,
        help="Runs TimesFM 2.5 on your GPU across your candidate universe and produces risk-checked BUY/ADD/TRIM/SELL/HOLD tickets.",
    )

    if gen_clicked:
        if not universe:
            st.warning("Select at least one asset in the candidate universe.")
        else:
            forecaster = get_forecaster_fn()
            with st.spinner(f"Scoring {len(universe)} assets & sizing risk guardrails on GPU..."):
                suggestions, errs = generate_trade_suggestions(
                    tickers=universe,
                    forecaster=forecaster,
                    portfolio_equity=snap.total_equity,
                    current_positions=snap.positions,
                    current_daily_pnl_pct=snap.daily_pnl_pct,
                    current_drawdown_pct=snap.drawdown_pct,
                    horizon_days=horizon_days,
                    guardrails=guardrails,
                    check_earnings=check_earnings,
                )
            st.session_state["td_suggestions"] = suggestions
            st.session_state["td_errors"] = errs

    suggestions: list[TradeSuggestion] = st.session_state.get("td_suggestions", [])
    scan_errs: list[str] = st.session_state.get("td_errors", [])

    actionable = [s for s in suggestions if s.can_execute and s.action != "HOLD"]
    if approve_all_col.button(
        f"Approve & Execute All Passing ({len(actionable)})",
        disabled=len(actionable) == 0,
        use_container_width=True,
        help="Executes every passing BUY, ADD, TRIM, and SELL ticket below (sells run first to free cash) in your selected Paper Account.",
    ):
        executed_count = 0
        ordered = sorted(actionable, key=lambda x: 0 if x.action in ("SELL", "TRIM") else 1)
        for s in ordered:
            side = "BUY" if s.action in ("BUY", "ADD") else "SELL"
            try:
                if use_alpaca and alpaca_broker is not None:
                    alpaca_broker.submit_market_order(s.ticker, side, abs(s.suggested_dollars))
                else:
                    local_broker.execute_order(
                        ticker=s.ticker,
                        side=side,
                        notional_dollars=abs(s.suggested_dollars),
                        price=s.current_price,
                        fee_bps=guardrails.fee_bps,
                        stop_loss=s.stop_loss_price,
                        take_profit=s.take_profit_price,
                        source="approved_batch",
                        rationale=s.rationale,
                    )
                executed_count += 1
            except Exception as exc:
                st.warning(f"Skipped {s.ticker}: {exc}")
        if not use_alpaca:
            price_map = {s.ticker: s.current_price for s in suggestions}
            local_broker.get_snapshot(price_map, record_history=True)
        st.session_state.pop("td_suggestions", None)
        st.success(f"Executed {executed_count} paper order(s) successfully!")
        st.rerun()

    if alert_col.button(
        "Post to Discord Now",
        disabled=len(suggestions) == 0,
        use_container_width=True,
        help="Posts a rich color-coded Discord embed with all actionable recommendations, stop-losses, targets, and clickable Yahoo/Google/TradingView links to your saved Discord Webhook.",
    ):
        msg = format_suggestions_message(suggestions, snap.total_equity, snap.drawdown_pct, mode_label=snap.broker_name)
        discord_payload = build_discord_suggestions_payload(
            suggestions=suggestions,
            equity=snap.total_equity,
            cash=snap.cash,
            drawdown_pct=snap.drawdown_pct,
            mode_label=snap.broker_name,
        )
        try:
            statuses = send_alert_message(msg, discord_payload=discord_payload, channel="market_alerts")
            st.success(" · ".join(statuses))
        except Exception as exc:
            st.error(f"Alert delivery failed: {exc}")

    if scan_errs:
        st.warning("Warnings: " + "; ".join(scan_errs))

    # --- 4. Render Actionable Trade Tickets (Human-in-the-Loop Cards) ---
    if suggestions:
        section_title_fn(
            f"Trade Tickets ({len(actionable)} Actionable · {len(suggestions)} Evaluated)",
            "Review each suggestion's plain-English rationale, risk guardrails, stop-loss, and research links before clicking Approve.",
        )

        badge_colors = {
            "BUY": "#10B981",
            "ADD": "#38BDF8",
            "TRIM": "#F59E0B",
            "SELL": "#F43F5E",
            "HOLD": "#64748B",
        }

        for s in suggestions:
            if s.action == "HOLD":
                continue
            color = badge_colors.get(s.action, "#64748B")
            links = asset_links(s.ticker)
            sign = "+" if s.suggested_dollars >= 0 else "-"
            earn_html = (
                f' · <span style="color:#F59E0B; font-weight:600;">⚠ {html.escape(s.earnings_warning)}</span>'
                if s.earnings_warning != "None"
                else ""
            )

            c_card, c_btn = st.columns([4.4, 1.1])
            with c_card:
                st.markdown(
                    f"""
                    <div class="exec-card" style="border-left-color:{color}; margin:6px 0; padding:14px 18px;">
                      <h4>
                        <span style="background:{color}; color:#0B0F17; padding:2px 9px; border-radius:6px; font-size:0.8rem; font-weight:800; margin-right:10px;">{s.action}</span>
                        {html.escape(s.ticker)} ({html.escape(s.name)}) · {sign}${abs(s.suggested_dollars):,.0f} ({abs(s.suggested_shares):.3f} sh @ ${s.current_price:,.2f})
                        {info_icon_fn(f"Target weight {s.target_weight_pct:.1f}% (currently {s.current_weight_pct:.1f}%). Estimated fee ${s.estimated_fee:.2f}.", False)}
                      </h4>
                      <p style="margin-bottom:6px; font-size:0.9rem;">{html.escape(s.rationale)}</p>
                      <div style="font-size:0.83rem; color:#94A3B8;">
                        <b>Stop-Loss:</b> ${s.stop_loss_price:,.2f} · <b>Upside Target:</b> ${s.take_profit_price:,.2f} ·
                        <b>Guardrail:</b> <span style="color:{'#10B981' if s.can_execute else '#F43F5E'}; font-weight:600;">{html.escape(s.guardrail_status)}</span>
                        {earn_html}
                      </div>
                      <div class="asset-link-row" style="margin-top:8px;">
                        {html.escape(s.what_it_is)}
                        <a href="{links['yahoo']}" target="_blank" rel="noopener noreferrer">Yahoo Finance ↗</a>
                        <a href="{links['google']}" target="_blank" rel="noopener noreferrer">Google Finance ↗</a>
                        <a href="{links['tradingview']}" target="_blank" rel="noopener noreferrer">TradingView ↗</a>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c_btn:
                st.write("")
                st.write("")
                if st.button(
                    f"Approve {s.action}",
                    key=f"approve_{s.ticker}_{s.action}",
                    disabled=not s.can_execute,
                    type="primary" if s.action in ("BUY", "SELL") else "secondary",
                    use_container_width=True,
                    help=f"Submit this paper {s.action} order (${abs(s.suggested_dollars):,.0f} of {s.ticker}) to {snap.broker_name}.",
                ):
                    side = "BUY" if s.action in ("BUY", "ADD") else "SELL"
                    try:
                        if use_alpaca and alpaca_broker is not None:
                            alpaca_broker.submit_market_order(s.ticker, side, abs(s.suggested_dollars))
                        else:
                            local_broker.execute_order(
                                ticker=s.ticker,
                                side=side,
                                notional_dollars=abs(s.suggested_dollars),
                                price=s.current_price,
                                fee_bps=guardrails.fee_bps,
                                stop_loss=s.stop_loss_price,
                                take_profit=s.take_profit_price,
                                source="approved",
                                rationale=s.rationale,
                            )
                            price_map = {x.ticker: x.current_price for x in suggestions}
                            local_broker.get_snapshot(price_map, record_history=True)
                        st.session_state.pop("td_suggestions", None)
                        st.success(f"Executed paper {side} for {s.ticker}!")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Order failed: {exc}")

        # Full scored summary table (including HOLD assets)
        with st.expander("View Full Scored Asset Matrix (All Evaluated Assets Including HOLD)"):
            tbl_rows = [
                {
                    "Ticker": s.ticker,
                    "Name": s.name,
                    "Research": s.yahoo_url,
                    "Action": s.action,
                    "Score": s.confluence_score,
                    "Current Weight (%)": s.current_weight_pct,
                    "Target Weight (%)": s.target_weight_pct,
                    "Trade ($)": s.suggested_dollars,
                    "Current Price ($)": s.current_price,
                    "Stop-Loss ($)": s.stop_loss_price,
                    "Target ($)": s.take_profit_price,
                    "Predicted Vol (%)": s.predicted_vol_pct,
                    "Projected Move (%)": s.projected_move_pct,
                    "Earnings": s.earnings_warning,
                    "Guardrail": s.guardrail_status,
                }
                for s in suggestions
            ]
            full_tbl = pd.DataFrame(tbl_rows)
            t_cfg = column_help_fn(list(full_tbl.columns))
            t_cfg.update(
                {
                    "Action": st.column_config.Column("Action", help="Recommended action: BUY, ADD, TRIM, SELL, or HOLD."),
                    "Score": st.column_config.Column("Score", help="0–100 multi-factor confluence score combining trend, TimesFM forecast skew, momentum, and volatility."),
                    "Current Weight (%)": st.column_config.Column("Current Weight (%)", help="Current % of portfolio held."),
                    "Target Weight (%)": st.column_config.Column("Target Weight (%)", help="Volatility-targeted recommended weight after risk caps."),
                    "Trade ($)": st.column_config.Column("Trade ($)", help="Suggested dollar buy (+) or sell (-) to reach target weight."),
                    "Predicted Vol (%)": st.column_config.Column("Predicted Vol (%)", help="Annualized volatility implied directly by TimesFM's 10%–90% uncertainty band."),
                    "Earnings": st.column_config.Column("Earnings", help="Flags upcoming corporate earnings reports within 14 days."),
                    "Guardrail": st.column_config.Column("Guardrail", help="Whether the trade passes all hard risk limits or was capped/blocked."),
                }
            )
            st.dataframe(full_tbl, use_container_width=True, hide_index=True, column_config=t_cfg)

    # --- 5. Equity History & Audit Log ---
    if not use_alpaca:
        st.divider()
        eq_hist = local_broker.get_equity_history()
        orders_df = local_broker.get_order_history(limit=100)

        h_left, h_right = st.columns([1.2, 1.5])
        with h_left:
            section_title_fn(
                "Paper Equity Curve",
                "Tracks your simulated account value over time as paper orders execute and market prices move.",
            )
            st.plotly_chart(_paper_equity_chart(eq_hist), use_container_width=True)
        with h_right:
            section_title_fn(
                "Order Audit Log",
                "Permanent record of every approved, stop-loss, take-profit, or auto-paper trade executed in SQLite.",
            )
            if orders_df.empty:
                st.info("No paper trades executed yet. Click **Generate Live Trade Suggestions on GPU** above and approve a ticket to record your first paper fill.")
            else:
                st.dataframe(orders_df, use_container_width=True, hide_index=True)
                st.download_button(
                    "Export Order Audit Log (CSV)",
                    data=orders_df.to_csv(index=False).encode("utf-8"),
                    file_name="timesfm_paper_orders.csv",
                    mime="text/csv",
                )

    with st.expander("Discord & Telegram Alert Setup + Background Automation", expanded=False):
        saved_alerts = load_alert_settings()
        st.markdown(
            """
            **How to get your Discord Webhook URL (takes 15 seconds):**
            1. Open your Discord server and right-click the channel (e.g., `#market-alerts`) → **Edit Channel**.
            2. Go to **Integrations** → **Webhooks** → **New Webhook** → **Copy Webhook URL**.
            3. Paste it below and click **Save & Send Test Ping** (stored locally in gitignored `data/alert_settings.json` — never pushed to GitHub).
            """
        )
        d1, d2, d3 = st.columns([3.0, 1.0, 1.0])
        with d1:
            hook_in = st.text_input(
                "Discord Webhook URL",
                value=saved_alerts["discord_webhook_url"],
                type="password",
                placeholder="https://discord.com/api/webhooks/...",
                key="td_discord_hook",
                help="Secret webhook URL for the Discord channel where TimesFM should post rich trade recommendation embeds.",
            )
        with d2:
            st.write("")
            st.write("")
            if st.button("Save Webhook", use_container_width=True, help="Saves your Discord Webhook URL locally inside data/alert_settings.json so both the UI and scheduler can use it."):
                save_alert_settings(
                    discord_webhook_url=hook_in,
                    telegram_bot_token=saved_alerts["telegram_bot_token"],
                    telegram_chat_id=saved_alerts["telegram_chat_id"],
                )
                st.success("Discord Webhook saved locally!")
        with d3:
            st.write("")
            st.write("")
            if st.button("Save & Test Ping", type="primary", use_container_width=True, help="Saves your webhook URL and sends an instant test embed to your Discord channel."):
                save_alert_settings(
                    discord_webhook_url=hook_in,
                    telegram_bot_token=saved_alerts["telegram_bot_token"],
                    telegram_chat_id=saved_alerts["telegram_chat_id"],
                )
                try:
                    status = send_discord_test_message(hook_in)
                    st.success(status)
                except Exception as exc:
                    st.error(f"Discord test failed: {exc}")

        st.markdown(
            """
            **Optional Scheduled Background Posting (Docker Compose):**
            - Post one scheduled scan immediately:
              ```bash
              docker compose run --rm timesfm python scripts/trade_scheduler.py --once
              ```
            - Run automatic hourly recommendations in the background (posts straight to your saved Discord webhook):
              ```bash
              docker compose --profile automation up -d scheduler
              ```
            """
        )
