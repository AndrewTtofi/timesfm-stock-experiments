from __future__ import annotations

import html
import time
from datetime import datetime, timezone
from typing import Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.analytics import (
    HORIZON_PRESETS,
    analyze_asset_behavior,
    asset_description,
    asset_links,
    asset_name,
    compute_implied_price_cone,
    get_full_asset_directory,
)
from app.charts import (
    BG_PAPER,
    BG_PLOT,
    GRID_COLOR,
    TEXT_PRIMARY,
    plain_price_trend_forecast_chart,
    risk_reward_scatter_chart,
)
from src.data.loader import fetch_live_ohlcv
from src.markets.derivatives import (
    DEFAULT_FUTURES_UNIVERSE,
    FUTURES_DIRECTORY,
    OPTIONABLE_PRESETS,
    OptionStrategyPayoff,
    compute_option_payoff,
    fetch_options_snapshot,
    list_option_expirations,
    scan_futures_with_timesfm,
)
from src.models.timesfm_2p5 import TimesFM2p5Forecaster


def _payoff_chart(
    payoff: OptionStrategyPayoff,
    tfm_mid: float,
    tfm_lo10: float,
    tfm_hi90: float,
    ticker: str,
    expiration: str,
) -> go.Figure:
    fig = go.Figure()

    # Shaded TimesFM 80% expected price band at expiration
    fig.add_vrect(
        x0=tfm_lo10,
        x1=tfm_hi90,
        fillcolor="rgba(56, 189, 248, 0.14)",
        line_width=0,
        annotation_text="TimesFM 80% Expected Range",
        annotation_position="top left",
        annotation_font=dict(size=11, color="#38BDF8"),
    )

    pos_y = np.maximum(payoff.pnl_grid, 0.0)
    neg_y = np.minimum(payoff.pnl_grid, 0.0)

    fig.add_trace(
        go.Scatter(
            x=payoff.price_grid,
            y=pos_y,
            mode="lines",
            line=dict(color="#10B981", width=2.4),
            fill="tozeroy",
            fillcolor="rgba(16, 185, 129, 0.18)",
            name="Profit Zone ($)",
            hovertemplate=f"{ticker} at Expiry: $%{{x:,.2f}}<br>Profit: +$%{{y:,.0f}}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=payoff.price_grid,
            y=neg_y,
            mode="lines",
            line=dict(color="#F43F5E", width=2.4),
            fill="tozeroy",
            fillcolor="rgba(244, 63, 94, 0.18)",
            name="Loss Zone ($)",
            hovertemplate=f"{ticker} at Expiry: $%{{x:,.2f}}<br>Loss: $%{{y:,.0f}}<extra></extra>",
        )
    )

    fig.add_hline(y=0.0, line_width=1.1, line_color="#64748B")
    fig.add_vline(x=payoff.spot_price, line_width=1.2, line_dash="dot", line_color="#E2E8F0", annotation_text="Spot", annotation_position="bottom")
    fig.add_vline(x=payoff.breakeven, line_width=1.4, line_dash="dash", line_color="#F59E0B", annotation_text=f"BE ${payoff.breakeven:,.2f}", annotation_position="top right")
    if payoff.breakeven_upper is not None:
        fig.add_vline(x=payoff.breakeven_upper, line_width=1.4, line_dash="dash", line_color="#F59E0B", annotation_text=f"Upper BE ${payoff.breakeven_upper:,.2f}", annotation_position="top right")
    fig.add_vline(x=tfm_mid, line_width=1.2, line_dash="dot", line_color="#38BDF8")

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=BG_PAPER,
        plot_bgcolor=BG_PLOT,
        font=dict(color=TEXT_PRIMARY, size=12),
        title=dict(text=f"{ticker} · {payoff.strategy} Payoff at Expiration ({expiration})", font=dict(size=15), x=0.01),
        xaxis_title=f"{ticker} Price at Expiration ($)",
        yaxis_title="Profit / Loss at Expiration ($)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=52, r=24, t=68, b=44),
        height=400,
    )
    fig.update_xaxes(gridcolor=GRID_COLOR)
    fig.update_yaxes(gridcolor=GRID_COLOR)
    return fig


def _iv_smile_chart(calls: pd.DataFrame, puts: pd.DataFrame, spot: float, ticker: str, expiration: str) -> go.Figure:
    lo, hi = spot * 0.82, spot * 1.18
    c_sub = calls[(calls["strike"] >= lo) & (calls["strike"] <= hi) & (calls["impliedVolatility"] > 0.01) & (calls["impliedVolatility"] < 3.0)]
    p_sub = puts[(puts["strike"] >= lo) & (puts["strike"] <= hi) & (puts["impliedVolatility"] > 0.01) & (puts["impliedVolatility"] < 3.0)]

    fig = go.Figure()
    if not c_sub.empty:
        fig.add_trace(
            go.Scatter(
                x=c_sub["strike"],
                y=c_sub["impliedVolatility"] * 100.0,
                mode="lines+markers",
                line=dict(color="#10B981", width=2.0),
                marker=dict(size=5),
                name="Calls IV (%)",
            )
        )
    if not p_sub.empty:
        fig.add_trace(
            go.Scatter(
                x=p_sub["strike"],
                y=p_sub["impliedVolatility"] * 100.0,
                mode="lines+markers",
                line=dict(color="#F43F5E", width=2.0),
                marker=dict(size=5),
                name="Puts IV (%)",
            )
        )
    fig.add_vline(x=spot, line_width=1.2, line_dash="dot", line_color="#E2E8F0", annotation_text="Spot")
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=BG_PAPER,
        plot_bgcolor=BG_PLOT,
        font=dict(color=TEXT_PRIMARY, size=12),
        title=dict(text=f"{ticker} — Implied Volatility Skew ({expiration})", font=dict(size=14), x=0.01),
        xaxis_title="Strike Price ($)",
        yaxis_title="Implied Volatility (%)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=48, r=20, t=60, b=40),
        height=340,
    )
    fig.update_xaxes(gridcolor=GRID_COLOR)
    fig.update_yaxes(gridcolor=GRID_COLOR)
    return fig


def render_options_tab(
    get_forecaster_fn: Callable[[], TimesFM2p5Forecaster],
    section_title_fn: Callable[[str, str], None],
    info_icon_fn: Callable[[str, bool], str],
    asset_ref_html_fn: Callable[[list[str], str], str],
) -> None:
    st.subheader(
        "Options Lab · Implied Volatility vs. TimesFM Range",
        help="Compares how big a price move the live options market is pricing in against TimesFM 2.5's calibrated 80% expected price cone, and lets you simulate common defined-risk options strategies in plain dollars.",
    )

    full_dir = get_full_asset_directory()
    # Include all US-listed stocks & ETFs from the 60+ asset library + user-added custom assets
    optionable_options = [
        sym
        for sym in full_dir.keys()
        if not sym.endswith(("-USD", ".AS", ".DE", ".PA"))
    ]
    if not optionable_options:
        optionable_options = list(OPTIONABLE_PRESETS)

    c1, c2, c3 = st.columns([1.8, 1.2, 1.6])
    with c1:
        preset_sym = st.selectbox(
            f"Select Optionable Asset ({len(optionable_options)} available)",
            optionable_options,
            index=0,
            format_func=lambda s: f"{s} — {full_dir[s]['name']} ({full_dir[s]['category']})" if s in full_dir else s,
            key="opt_preset",
            help="All US-listed stocks and ETFs from your asset library (including any custom tickers you added). Spot crypto pairs and non-US European tickers are excluded here because Yahoo Finance only lists US equity/ETF option chains.",
        )
    with c2:
        custom_sym = st.text_input(
            "Or Enter Any Optionable Ticker",
            value="",
            placeholder="e.g. PLTR, COIN, NFLX",
            key="opt_custom",
            help="Override the selector with any US equity or ETF that lists options on Yahoo Finance.",
        ).strip().upper()
    ticker = custom_sym or preset_sym

    try:
        exps = list_option_expirations(ticker)
    except Exception as exc:
        st.error(f"Could not fetch option expirations for {ticker}: {exc}")
        return

    if not exps:
        st.warning(f"No listed options chains returned by Yahoo Finance for {ticker}.")
        return

    # Pick a nice default expiration ~2-4 weeks out if available
    now_d = pd.Timestamp(datetime.now(timezone.utc).date())
    default_idx = 0
    for idx, e in enumerate(exps):
        if (pd.Timestamp(e) - now_d).days >= 14:
            default_idx = idx
            break

    with c3:
        exp_choice = st.selectbox(
            "Expiration Date",
            exps[:16],
            index=min(default_idx, min(len(exps), 16) - 1),
            format_func=lambda d: f"{d} ({max((pd.Timestamp(d) - now_d).days, 1)} days to expiry)",
            key="opt_exp",
            help="The contract expiration date. Options lose time value (theta) faster in the final 2–3 weeks before expiration.",
        )

    with st.spinner(f"Fetching live {ticker} options chain ({exp_choice}) & running TimesFM 2.5 on GPU..."):
        try:
            snap = fetch_options_snapshot(ticker, exp_choice)
            ohlcv = fetch_live_ohlcv(ticker, interval="1d", period="5y", auto_adjust=True)
            close = ohlcv["close"].astype(float)
            lr = np.log(close / close.shift(1)).dropna()
            horizon = min(max(snap.dte_trading, 1), 120)
            forecaster = get_forecaster_fn()
            fc = forecaster.predict_batch(contexts=[lr.to_numpy(dtype=np.float32)[-512:]], horizon=horizon)
            cone = compute_implied_price_cone(snap.spot_price, fc.point[0], fc.quantiles[0])
        except Exception as exc:
            st.error(f"Options analysis failed for {ticker}: {exc}")
            return

    tfm_mid = float(cone["mid"][-1])
    tfm_lo10 = float(cone["lo10"][-1])
    tfm_hi90 = float(cone["hi90"][-1])
    tfm_half_width_pct = ((tfm_hi90 - tfm_lo10) / (2.0 * snap.spot_price)) * 100.0
    iv_ratio = (snap.market_implied_move_pct / max(tfm_half_width_pct, 0.1))

    if iv_ratio > 1.2:
        val_verdict = "Options Look Expensive vs. TimesFM"
        val_color = "#F59E0B"
        val_explain = (
            f"The options market is pricing a ±{snap.market_implied_move_pct:.1f}% move (straddle ${snap.atm_straddle_dollars:.2f}), "
            f"which is wider than TimesFM's ±{tfm_half_width_pct:.1f}% expected 80% swing — generally favors income strategies "
            f"(Covered Calls / Cash-Secured Puts) over buying pricey naked options."
        )
    elif iv_ratio < 0.85:
        val_verdict = "Options Look Inexpensive vs. TimesFM"
        val_color = "#10B981"
        val_explain = (
            f"The options market is pricing only a ±{snap.market_implied_move_pct:.1f}% move, narrower than TimesFM's "
            f"±{tfm_half_width_pct:.1f}% expected 80% swing — defined-risk buying (Calls, Puts, or Debit Spreads) or crash hedges look relatively cheap."
        )
    else:
        val_verdict = "Options Look Fairly Priced vs. TimesFM"
        val_color = "#38BDF8"
        val_explain = (
            f"Market-implied move (±{snap.market_implied_move_pct:.1f}%) aligns closely with TimesFM's expected 80% swing (±{tfm_half_width_pct:.1f}%). "
            f"Focus on directional trend and defined-risk spreads."
        )

    sent_label = (
        "Defensive / Put-Heavy" if snap.put_call_oi_ratio > 1.15 else ("Bullish / Call-Heavy" if snap.put_call_oi_ratio < 0.75 else "Balanced")
    )

    opt_tip = "Compares live ATM straddle pricing against TimesFM 2.5's calibrated 80% range, plus Eric's Bid-Ask % liquidity filter (L6 6.5), Ex-Dividend early-assignment check, and Earnings check."
    liq_color = "#10B981" if snap.liquidity_grade.startswith("EXCELLENT") else ("#F43F5E" if snap.liquidity_grade.startswith("REJECT") else "#F59E0B")
    ex_div_html = f'<span style="color:#F43F5E; font-weight:600;">⚠ {html.escape(snap.ex_dividend_warning)}</span>' if "risk" in snap.ex_dividend_warning else html.escape(snap.ex_dividend_warning)
    earn_html = f'<span style="color:#F59E0B; font-weight:600;">⚠ {html.escape(snap.earnings_warning)}</span>' if "risk" in snap.earnings_warning else html.escape(snap.earnings_warning)

    st.markdown(
        f"""
        <div class="exec-card" style="border-left-color:{val_color};">
          <h4>{html.escape(asset_name(ticker))} ({ticker}) Options · {val_verdict}{info_icon_fn(opt_tip, False)}</h4>
          <p>{html.escape(val_explain)}</p>
          <ul>
            <li><b>Expiration Window:</b> <b>{snap.expiration}</b> ({snap.dte_calendar} calendar days · ~{snap.dte_trading} trading days).</li>
            <li><b>TimesFM Expected Price at Expiry:</b> Middle <b>${tfm_mid:,.2f}</b> · 80% Likely Range <b>${tfm_lo10:,.2f} – ${tfm_hi90:,.2f}</b>.</li>
            <li><b>Chain Quality & Liquidity Audit:</b> <span style="color:{liq_color}; font-weight:600;">{html.escape(snap.liquidity_grade)}</span> · Strike Spacing: <b>{snap.strike_spacing_pct:.2f}%</b> (ideal ≤ 1.0%) · Put/Call OI: <b>{snap.put_call_oi_ratio:.2f}</b> ({sent_label}).</li>
            <li><b>Event & Early-Assignment Checks:</b> Ex-Dividend: {ex_div_html} · Earnings: {earn_html}</li>
          </ul>
          {asset_ref_html_fn([ticker], "About this underlying asset")}
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Spot Price", f"${snap.spot_price:,.2f}", f"ATM Strike ${snap.atm_strike:,.2f}", help="Current price of the underlying stock/ETF and nearest option strike.")
    k2.metric("Market Implied Move", f"±{snap.market_implied_move_pct:.1f}%", f"ATM Straddle ${snap.atm_straddle_dollars:.2f}", help="How much the options market expects the stock to move up or down by expiration (Call + Put ATM price).")
    k3.metric("TimesFM 80% Swing", f"±{tfm_half_width_pct:.1f}%", f"${tfm_lo10:,.0f} – ${tfm_hi90:,.0f}", help="Half-width of TimesFM 2.5's calibrated 10th-to-90th percentile price forecast over the same trading days.")
    k4.metric("ATM Implied Vol (IV)", f"{snap.atm_iv_pct:.1f}%", f"Spread {snap.atm_spread_pct:.1f}%", help="Annualized volatility priced into near-the-money options (uses Brenner-Subrahmanyam straddle IV fallback overnight). Spread % = (Ask - Bid) / Bid.")
    k5.metric("Put / Call OI Ratio", f"{snap.put_call_oi_ratio:.2f}", sent_label, help="Total open Put contracts divided by open Call contracts. Above 1.15 shows heavy hedging/defensive positioning.")

    # --- Interactive Strategy Payoff Simulator (9 Strategies + Verified Guardrails) ---
    st.divider()
    section_title_fn(
        "Interactive Options Strategy Payoff Simulator & Risk Guardrails",
        "Simulate 9 defined-risk, credit, income, and collar strategies using live Yahoo Finance strikes. Includes Pre-Trade Assignment Capital checks, IV valuation alignment, and Lesson 8.8 early-exit rules.",
    )

    strategy_help = {
        "Long Call": "Bullish debit bet: pay upfront premium; max loss capped at debit; profits above break-even. Best when IV is inexpensive vs. TimesFM.",
        "Long Put": "Bearish debit bet or crash insurance: pay upfront premium; profits below break-even. Best when IV is inexpensive vs. TimesFM.",
        "Covered Call": "Income strategy on 100 owned shares/contract: collect premium now in exchange for capping upside above the short call strike.",
        "Cash-Secured Put": "Get paid cash upfront while agreeing to buy 100 shares at a lower strike if the stock dips.",
        "Bull Call Spread": "Lower-cost bullish debit spread: long lower call + short higher call. Capped cost, capped profit; reduces IV crush exposure.",
        "Bull Put Spread (Credit)": "Bullish/neutral income spread: short higher put + long lower protective put (same expiry). Best when IV looks expensive vs. TimesFM.",
        "Bear Call Spread (Credit)": "Bearish/neutral income spread: short lower call + long higher protective call (same expiry). Always close before expiry to kill pin risk.",
        "Iron Condor (Credit)": "Range-bound income trade combining a Bull Put below spot and Bear Call above spot (same expiry). Best when IV is rich and TimesFM expects a tight range.",
        "Collar (Same-Expiry Protective)": "Own 100 shares + Long Put + Short Call with MATCHING expiration — creates a genuine hard floor without maturity-mismatch risk.",
    }

    s1, s2, s3, s4 = st.columns([1.8, 1.2, 1.2, 0.8])
    with s1:
        strat = st.selectbox(
            "Options Strategy (9 Strategies)",
            list(strategy_help.keys()),
            index=5,
            key="opt_strat",
            help="Choose from debit directional plays, credit income spreads, Iron Condors, or a true same-expiry protective Collar.",
        )
        st.caption(strategy_help[strat])

    calls_near = snap.calls[
        (snap.calls["strike"] >= snap.spot_price * 0.80) & (snap.calls["strike"] <= snap.spot_price * 1.20)
    ].sort_values("strike")
    if calls_near.empty:
        calls_near = snap.calls.sort_values("strike")
    puts_near = snap.puts[
        (snap.puts["strike"] >= snap.spot_price * 0.80) & (snap.puts["strike"] <= snap.spot_price * 1.20)
    ].sort_values("strike")
    if puts_near.empty:
        puts_near = snap.puts.sort_values("strike")

    call_strikes = [float(x) for x in calls_near["strike"].tolist()]
    put_strikes = [float(x) for x in puts_near["strike"].tolist()]
    c_atm_idx = int(np.argmin(np.abs(np.asarray(call_strikes) - snap.spot_price)))
    p_atm_idx = int(np.argmin(np.abs(np.asarray(put_strikes) - snap.spot_price)))

    def _mid_for(df_c: pd.DataFrame, k: float) -> float:
        sub = df_c[df_c["strike"] == k]
        return max(float(sub["mid"].iloc[0]), 0.05) if not sub.empty else 0.05

    sec_strike: float | None = None
    prem2 = 0.0
    third_strike: float | None = None
    prem3 = 0.0
    fourth_strike: float | None = None
    prem4 = 0.0

    if strat in ("Long Call", "Covered Call"):
        with s2:
            primary_strike = st.selectbox("Call Strike ($)", call_strikes, index=min(c_atm_idx + (1 if strat == "Covered Call" else 0), len(call_strikes) - 1), key="opt_k1", help="Selected call strike from the live options chain.")
            prem1 = _mid_for(calls_near, primary_strike)
        with s3:
            st.metric("Live Call Mid", f"${prem1:,.2f}/sh", f"${prem1*100:,.0f}/contract", help="Midpoint of live Bid and Ask.")
    elif strat in ("Long Put", "Cash-Secured Put"):
        with s2:
            primary_strike = st.selectbox("Put Strike ($)", put_strikes, index=max(p_atm_idx - (1 if strat == "Cash-Secured Put" else 0), 0), key="opt_k1", help="Selected put strike from the live options chain.")
            prem1 = _mid_for(puts_near, primary_strike)
        with s3:
            st.metric("Live Put Mid", f"${prem1:,.2f}/sh", f"${prem1*100:,.0f}/contract", help="Midpoint of live Bid and Ask.")
    elif strat == "Bull Call Spread":
        with s2:
            primary_strike = st.selectbox("Long Call Strike ($)", call_strikes, index=c_atm_idx, key="opt_k1", help="Lower strike call you buy.")
            prem1 = _mid_for(calls_near, primary_strike)
        with s3:
            higher = [k for k in call_strikes if k > primary_strike] or call_strikes
            sec_strike = st.selectbox("Short Call Strike ($)", higher, index=min(2, len(higher) - 1), key="opt_k2", help="Higher strike call you sell to lower cost.")
            prem2 = _mid_for(calls_near, sec_strike)
    elif strat == "Bull Put Spread (Credit)":
        with s2:
            default_sp = max(p_atm_idx - 2, 0)
            primary_strike = st.selectbox("Short Put Strike ($)", put_strikes, index=default_sp, key="opt_k1", help="Higher OTM put you sell to collect credit (usually placed near TimesFM's 10% downside band).")
            prem1 = _mid_for(puts_near, primary_strike)
        with s3:
            lower = [k for k in put_strikes if k < primary_strike] or put_strikes
            sec_strike = st.selectbox("Long Put Wing ($)", lower, index=max(len(lower) - 2, 0), key="opt_k2", help="Lower protective put you buy to cap maximum loss.")
            prem2 = _mid_for(puts_near, sec_strike)
    elif strat == "Bear Call Spread (Credit)":
        with s2:
            default_sc = min(c_atm_idx + 2, len(call_strikes) - 1)
            primary_strike = st.selectbox("Short Call Strike ($)", call_strikes, index=default_sc, key="opt_k1", help="Lower OTM call you sell to collect credit (usually placed near TimesFM's 90% upside band).")
            prem1 = _mid_for(calls_near, primary_strike)
        with s3:
            higher = [k for k in call_strikes if k > primary_strike] or call_strikes
            sec_strike = st.selectbox("Long Call Wing ($)", higher, index=min(1, len(higher) - 1), key="opt_k2", help="Higher protective call you buy to cap maximum loss.")
            prem2 = _mid_for(calls_near, sec_strike)
    elif strat == "Collar (Same-Expiry Protective)":
        with s2:
            primary_strike = st.selectbox("Long Put Floor ($)", put_strikes, index=max(p_atm_idx - 1, 0), key="opt_k1", help="Protective put strike establishing a true hard downside floor through expiration.")
            prem1 = _mid_for(puts_near, primary_strike)
        with s3:
            higher = [k for k in call_strikes if k > primary_strike] or call_strikes
            sec_strike = st.selectbox("Short Call Cap ($)", higher, index=min(2, len(higher) - 1), key="opt_k2", help="OTM call sold with the EXACT SAME expiration to help finance the protective put.")
            prem2 = _mid_for(calls_near, sec_strike)
    else:  # Iron Condor (Credit)
        with s2:
            primary_strike = st.selectbox("Short Put ($)", put_strikes, index=max(p_atm_idx - 2, 0), key="opt_k1", help="Short put defining the lower edge of the profit zone.")
            prem1 = _mid_for(puts_near, primary_strike)
            lower_p = [k for k in put_strikes if k < primary_strike] or put_strikes
            sec_strike = st.selectbox("Long Put Wing ($)", lower_p, index=max(len(lower_p) - 2, 0), key="opt_k2", help="Protective lower put capping downside risk.")
            prem2 = _mid_for(puts_near, sec_strike)
        with s3:
            higher_sc = [k for k in call_strikes if k > primary_strike] or call_strikes
            default_sc_ic = min(2, len(higher_sc) - 1)
            third_strike = st.selectbox("Short Call ($)", higher_sc, index=default_sc_ic, key="opt_k3", help="Short call defining the upper edge of the profit zone.")
            prem3 = _mid_for(calls_near, third_strike)
            higher_lc = [k for k in call_strikes if k > third_strike] or call_strikes
            fourth_strike = st.selectbox("Long Call Wing ($)", higher_lc, index=min(1, len(higher_lc) - 1), key="opt_k4", help="Protective upper call capping upside risk.")
            prem4 = _mid_for(calls_near, fourth_strike)

    with s4:
        contracts = st.number_input(
            "Contracts",
            min_value=1,
            max_value=50,
            value=1,
            step=1,
            key="opt_qty",
            help="Each standard US equity option contract covers 100 shares.",
        )

    payoff = compute_option_payoff(
        strategy=strat,
        spot_price=snap.spot_price,
        strike_primary=primary_strike,
        premium_primary=prem1,
        contracts=int(contracts),
        strike_secondary=sec_strike,
        premium_secondary=prem2,
        strike_third=third_strike,
        premium_third=prem3,
        strike_fourth=fourth_strike,
        premium_fourth=prem4,
        tfm_mid_price=tfm_mid,
        tfm_lo10_price=tfm_lo10,
        tfm_hi90_price=tfm_hi90,
    )

    p1, p2, p3, p4, p5, p6 = st.columns(6)
    cf_lbl = "Upfront Cost (Debit)" if payoff.net_cash_flow < 0 else "Upfront Income (Credit)"
    p1.metric(cf_lbl, f"${abs(payoff.net_cash_flow):,.0f}", f"{contracts} contract(s)", help="Total cash paid (debit) or received (credit) when opening this position.")
    be_text = f"${payoff.breakeven:,.2f}" if payoff.breakeven_upper is None else f"${payoff.breakeven:,.0f}–${payoff.breakeven_upper:,.0f}"
    p2.metric("Break-Even(s)", be_text, f"{((payoff.breakeven/snap.spot_price)-1)*100:+.1f}% from spot", help="Stock price(s) at expiration where profit/loss equals $0.")
    p3.metric("Max Profit", "Unlimited" if payoff.max_profit is None else f"${payoff.max_profit:,.0f}", "At expiration", help="Maximum possible dollar profit at expiration.")
    rr_sub = f"{payoff.risk_reward_ratio:.1f}:1 Risk/Reward" if payoff.risk_reward_ratio is not None else "Defined risk"
    p4.metric("Max Risk / Loss", "Unlimited" if payoff.max_loss is None else f"-${abs(payoff.max_loss):,.0f}", rr_sub, help="Maximum dollar loss at expiration (and Risk-to-Reward ratio).")
    p5.metric("TimesFM Prob. Profit", f"{payoff.prob_profit_pct:.1f}%", "From q10–q90 cone", help="Estimated probability of finishing profitable at expiration using TimesFM 2.5's calibrated distribution.")
    p6.metric(
        "Assignment Capital",
        f"${payoff.assignment_capital:,.0f}" if payoff.assignment_capital > 0 else "$0",
        "Pre-trade check (L6)",
        help="Worst-case stock capital required if short options are assigned (OptionsANIMAL L6 6.1 pre-trade capital check).",
    )

    # Smart Guardrails & Verified Exit Playbook Card (combining TimesFM + best OA lessons, blocking OA traps)
    guardrail_notes: list[str] = []
    if payoff.is_credit and iv_ratio < 0.85:
        guardrail_notes.append("⚠️ **IV Mismatch Warning:** You selected a **credit/income** strategy, but options currently look **Inexpensive** vs. TimesFM's expected move — selling cheap volatility is poor risk/reward.")
    if (not payoff.is_credit) and iv_ratio > 1.20:
        guardrail_notes.append("⚠️ **IV Mismatch Warning:** You selected a **long debit** strategy while options look **Expensive** vs. TimesFM — consider a vertical spread or waiting for lower IV to avoid IV crush.")
    if payoff.risk_reward_ratio is not None and payoff.risk_reward_ratio > 4.0 and payoff.is_credit:
        guardrail_notes.append(f"⚠️ **High Negative Skew ({payoff.risk_reward_ratio:.1f}:1):** One max loss wipes out {payoff.risk_reward_ratio:.1f} winners — consider widening credit or tightening strikes.")
    if payoff.is_credit:
        early_tp = abs(payoff.net_cash_flow) * 0.60
        guardrail_notes.append(
            f"✅ **OTM Time-Decay & Pin-Risk Rule (L8 8.8 + L3 3.4):** Take profits early around **50–65% of max credit (~${early_tp:,.0f})** and **close at least 3–5 days before expiration** — never let short spreads expire Friday."
        )
    else:
        guardrail_notes.append(
            "✅ **Disciplined Exit Rule:** Avoid asymmetric +20% profit / -50% loss traps; size strictly so max debit risk fits within 1–2% of your account and exit or re-evaluate independently rather than sunk-cost rolling."
        )
    if "risk" in snap.ex_dividend_warning and strat in ("Covered Call", "Bear Call Spread (Credit)", "Iron Condor (Credit)", "Collar (Same-Expiry Protective)"):
        guardrail_notes.append(f"⚠️ **Ex-Dividend Assignment Alert:** {snap.ex_dividend_warning}")
    if "risk" in snap.earnings_warning:
        guardrail_notes.append(f"⚠️ **Earnings Event Alert:** {snap.earnings_warning}")

    st.caption(payoff.summary)
    for note in guardrail_notes:
        st.markdown(f"- {note}")

    st.plotly_chart(_payoff_chart(payoff, tfm_mid, tfm_lo10, tfm_hi90, ticker, exp_choice), use_container_width=True)

    # --- IV Smile & Live Chain Explorer ---
    st.divider()
    section_title_fn(
        "Implied Volatility Skew & Live Calls / Puts Chain",
        "Shows live bid/ask prices, trading volume, open interest, and implied volatility across strikes near the current stock price.",
    )
    st.plotly_chart(_iv_smile_chart(snap.calls, snap.puts, snap.spot_price, ticker, exp_choice), use_container_width=True)

    chain_cols = ["strike", "lastPrice", "bid", "ask", "mid", "volume", "openInterest", "iv_pct", "inTheMoney"]
    opt_col_cfg = {
        "strike": st.column_config.NumberColumn("Strike ($)", format="$%.2f", help="Contract exercise price."),
        "lastPrice": st.column_config.NumberColumn("Last ($)", format="$%.2f", help="Last traded option price."),
        "bid": st.column_config.NumberColumn("Bid ($)", format="$%.2f", help="Highest price buyers are currently offering."),
        "ask": st.column_config.NumberColumn("Ask ($)", format="$%.2f", help="Lowest price sellers are currently asking."),
        "mid": st.column_config.NumberColumn("Mid ($)", format="$%.2f", help="Average of Bid and Ask (fair estimate for fills)."),
        "volume": st.column_config.NumberColumn("Volume", help="Number of contracts traded today."),
        "openInterest": st.column_config.NumberColumn("Open Interest", help="Total active open contracts (higher = more liquid)."),
        "iv_pct": st.column_config.NumberColumn("IV (%)", format="%.1f%%", help="Market-implied annualized volatility for this specific strike."),
        "inTheMoney": st.column_config.CheckboxColumn("ITM", help="Checked if the option currently has intrinsic value."),
    }

    c_left, c_right = st.columns(2)
    lo_b, hi_b = snap.spot_price * 0.90, snap.spot_price * 1.10
    with c_left:
        st.markdown("**Live Calls (Near Spot ±10%)**")
        c_view = snap.calls[(snap.calls["strike"] >= lo_b) & (snap.calls["strike"] <= hi_b)].copy()
        c_view["iv_pct"] = c_view["impliedVolatility"].fillna(0.0) * 100.0
        st.dataframe(c_view[chain_cols], use_container_width=True, hide_index=True, column_config=opt_col_cfg)
    with c_right:
        st.markdown("**Live Puts (Near Spot ±10%)**")
        p_view = snap.puts[(snap.puts["strike"] >= lo_b) & (snap.puts["strike"] <= hi_b)].copy()
        p_view["iv_pct"] = p_view["impliedVolatility"].fillna(0.0) * 100.0
        st.dataframe(p_view[chain_cols], use_container_width=True, hide_index=True, column_config=opt_col_cfg)


def render_futures_tab(
    get_forecaster_fn: Callable[[], TimesFM2p5Forecaster],
    section_title_fn: Callable[[str, str], None],
    info_icon_fn: Callable[[str, bool], str],
    column_help_fn: Callable[[list[str]], dict[str, st.column_config.Column]],
) -> None:
    st.subheader(
        "Global Futures Desk · 24/5 Macro Pulse & Leverage Risk Calculator",
        help="Tracks live CME/NYMEX/COMEX global futures (equity indexes, gold, silver, oil, natural gas, US Treasuries, Bitcoin futures) nearly 23 hours/day with GPU-accelerated TimesFM forecasts and plain-dollar leverage risk sizing.",
    )

    f1, f2, f3 = st.columns([2.0, 2.3, 1.0])
    with f1:
        preset_name = st.selectbox(
            "Futures Forecast Horizon",
            list(HORIZON_PRESETS.keys())[:4],
            index=0,
            key="fut_horizon",
            help="Choose Live Intraday (15m bars — updates nearly 24/5 even when US stocks are closed!) or 1-Week / 1-Month / 3-Month daily horizons.",
        )
    with f2:
        all_fut_syms = list(FUTURES_DIRECTORY.keys())
        sel_futs = st.multiselect(
            "Futures Contracts to Scan",
            options=all_fut_syms,
            default=DEFAULT_FUTURES_UNIVERSE,
            format_func=lambda s: f"{s} — {FUTURES_DIRECTORY[s]['name']} ({FUTURES_DIRECTORY[s]['category']})",
            key="fut_list",
            help="Select global equity index, metals, energy, interest-rate, agriculture, or crypto futures.",
        )
    with f3:
        refresh_opt = st.selectbox(
            "Auto-Refresh",
            ["Off", "30s", "60s", "300s"],
            index=0,
            key="fut_refresh",
            help="Automatically refresh live 24/5 futures bars and TimesFM forecasts.",
        )

    preset = HORIZON_PRESETS[preset_name]
    refresh_secs = None if refresh_opt == "Off" else int(refresh_opt.rstrip("s"))

    @st.fragment(run_every=refresh_secs)
    def _futures_live_block() -> None:
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        t1, t2 = st.columns([4, 1])
        with t1:
            st.caption(f"Fetched: **{now_utc}** · Horizon: **{preset['short_label']}** · Auto-refresh: **{refresh_opt}**")
        with t2:
            if st.button("Refresh Futures", use_container_width=True, key="fut_refresh_btn", help="Pull latest 24/5 futures quotes from Yahoo Finance."):
                st.rerun(scope="fragment")

        if not sel_futs:
            st.warning("Select at least one futures contract above.")
            return

        forecaster = get_forecaster_fn()
        t0 = time.perf_counter()
        with st.spinner(f"Scanning {len(sel_futs)} global futures contracts on GPU..."):
            fut_df, ohlcv_map, errs = scan_futures_with_timesfm(
                sel_futs,
                forecaster,
                interval=str(preset["interval"]),
                period=str(preset["period"]),
                horizon=int(preset["horizon"]),
                context_len=int(preset["context"]),
            )
        ms = (time.perf_counter() - t0) * 1000.0

        if fut_df.empty:
            st.error("No futures data returned. " + "; ".join(errs))
            return

        top_proj = fut_df.sort_values("Projected Move (%)", ascending=False).iloc[0]
        calmest = fut_df.sort_values("Annual Risk (%)", ascending=True).iloc[0]
        wildest = fut_df.sort_values("Annual Risk (%)", ascending=False).iloc[0]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Contracts Active", f"{len(fut_df)} Futures", f"GPU scan {ms:.0f} ms", help="Number of live futures contracts scanned in one GPU batch.")
        k2.metric(f"Top Projection ({preset['short_label']})", f"{top_proj['Ticker']} ({top_proj['Projected Move (%)']:+.2f}%)", str(top_proj["Name"]), help="Contract with highest TimesFM projected move over your chosen horizon.")
        k3.metric("Calmest Contract", f"{calmest['Ticker']} ({calmest['Annual Risk (%)']:.1f}%/yr)", str(calmest["Name"]), help="Lowest recent annualized volatility among scanned futures.")
        k4.metric("Most Volatile Contract", f"{wildest['Ticker']} ({wildest['Annual Risk (%)']:.1f}%/yr)", f"±${wildest['Daily $ Swing / Contract']:,.0f}/day", help="Highest volatility contract and its typical single-day dollar swing for 1 standard contract.")

        section_title_fn(
            "Global Futures Risk vs. Projected Return Map",
            "Left = calmer contracts (e.g., Treasuries); Right = high-swing contracts (e.g., Natural Gas, Bitcoin, Silver). Up = stronger TimesFM projection.",
        )
        st.plotly_chart(risk_reward_scatter_chart(fut_df, str(preset["short_label"])), use_container_width=True)

        section_title_fn(
            "Live Futures Comparison Table (Including Dollar Contract Notional & Daily Swing)",
            "Futures are leveraged instruments — check '1-Contract Notional ($)' and 'Daily $ Swing / Contract' carefully before sizing any position.",
        )
        show_cols = [
            "Ticker", "Name", "Category", "What Is It?", "Research", "Latest Bar",
            "Current Price ($)", "Last Move (%)", "Trend", "Annual Risk (%)",
            "Projected Move (%)", "80% Likely Range", "Contract Unit",
            "1-Contract Notional ($)", "Daily $ Swing / Contract", "Stance",
        ]
        f_cfg = column_help_fn(show_cols)
        f_cfg.update(
            {
                "Contract Unit": st.column_config.Column("Contract Unit", help="Underlying size controlled by 1 standard futures contract."),
                "1-Contract Notional ($)": st.column_config.NumberColumn("1-Contract Notional ($)", format="$%.0f", help="Total underlying market value controlled by 1 standard contract (Price × Multiplier)."),
                "Daily $ Swing / Contract": st.column_config.NumberColumn("Daily $ Swing / Contract", format="$%.0f", help="Typical 1-day profit or loss in dollars on 1 standard contract (1 standard deviation move)."),
            }
        )
        st.dataframe(
            fut_df[show_cols].sort_values("Projected Move (%)", ascending=False),
            use_container_width=True,
            hide_index=True,
            column_config=f_cfg,
        )

        # --- Single Contract Deep Dive & Leverage Risk Calculator ---
        st.divider()
        section_title_fn(
            "Futures Contract Deep Dive & Leverage / Micro-Contract Risk Calculator",
            "Inspect any futures contract's TimesFM forecast cone and calculate exact dollar risk for 1 Standard vs. 1 Micro contract so you never over-leverage.",
        )
        d1, d2, d3 = st.columns([1.8, 1.2, 1.2])
        with d1:
            focus_sym = st.selectbox(
                "Inspect Futures Contract",
                list(fut_df["Ticker"]),
                index=0,
                format_func=lambda s: f"{s} — {FUTURES_DIRECTORY.get(s, {}).get('name', s)}",
                key="fut_focus",
                help="Select a contract to inspect its live TimesFM price cone and calculate dollar leverage risk.",
            )
        with d2:
            acct_size = st.number_input("Your Account Size ($)", 2_000, 5_000_000, 25_000, step=5_000, key="fut_acct", help="Total trading account capital used to check whether a Standard or Micro contract fits your risk limit.")
        with d3:
            max_risk_pct = st.slider("Max Risk Per Trade (%)", 0.5, 5.0, 1.5, step=0.25, key="fut_risk_pct", help="Maximum percentage of your account you are willing to lose if the contract hits TimesFM's 10% downside band.")

        df_focus = ohlcv_map[focus_sym]
        close = df_focus["close"].astype(float)
        lr = np.log(close / close.shift(1)).dropna()
        fc_one = forecaster.predict_batch(contexts=[lr.to_numpy(dtype=np.float32)[-int(preset["context"]) :]], horizon=int(preset["horizon"]))
        last_p = float(close.iloc[-1])
        cone = compute_implied_price_cone(last_p, fc_one.point[0], fc_one.quantiles[0])

        info = FUTURES_DIRECTORY.get(focus_sym, {})
        std_mult = float(info.get("multiplier", 1.0))
        micro_sym = str(info.get("micro_symbol", "Micro N/A"))
        micro_mult = float(info.get("micro_multiplier", std_mult / 10.0))

        down_pts = max(last_p - float(cone["lo10"][-1]), last_p * 0.005)
        std_risk_dollars = down_pts * std_mult
        micro_risk_dollars = down_pts * micro_mult
        max_risk_dollars = acct_size * (max_risk_pct / 100.0)
        rec_std = int(max_risk_dollars // max(std_risk_dollars, 1.0))
        rec_micro = int(max_risk_dollars // max(micro_risk_dollars, 1.0))

        links = asset_links(focus_sym)
        lev_tip = "Futures magnify both gains and losses through contract multipliers. Micro contracts (1/10th size) let smaller accounts manage risk safely."
        st.markdown(
            f"""
            <div class="exec-card">
              <h4>{html.escape(str(info.get('name', focus_sym)))} ({focus_sym}) — Leverage & Risk Sizing{info_icon_fn(lev_tip, False)}</h4>
              <ul>
                <li><b>Standard Contract ({focus_sym}):</b> Controls <b>${last_p * std_mult:,.0f}</b> notional ({info.get('unit', '')}).
                    If price drops to TimesFM's 10% downside band (<b>{cone['lo10'][-1]:,.2f}</b>), loss is <b>-${std_risk_dollars:,.0f} per contract</b>.</li>
                <li><b>Micro Equivalent ({micro_sym}):</b> Controls <b>${last_p * micro_mult:,.0f}</b> notional.
                    Same TimesFM downside move = <b>-${micro_risk_dollars:,.0f} per micro contract</b>.</li>
                <li><b>Safe Sizing for Your ${acct_size:,.0f} Account (Max {max_risk_pct:.2f}% Risk = ${max_risk_dollars:,.0f}):</b>
                    Up to <b>{rec_std} Standard</b> contract(s) OR <b>{rec_micro} Micro ({micro_sym})</b> contract(s).</li>
              </ul>
              <div class="asset-link-row">
                {html.escape(str(info.get('description', '')))}
                <a href="{links['yahoo']}" target="_blank" rel="noopener noreferrer">Yahoo Finance ↗</a>
                <a href="{links['tradingview']}" target="_blank" rel="noopener noreferrer">TradingView ↗</a>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.plotly_chart(
            plain_price_trend_forecast_chart(
                ohlcv=df_focus,
                point_log_ret=fc_one.point[0],
                quantiles_log_ret=fc_one.quantiles[0],
                ticker=focus_sym,
                interval=str(preset["interval"]),
                history_bars=int(preset["history_bars"]),
                show_trend_lines=True,
            ),
            use_container_width=True,
        )

        if errs:
            st.warning("Skipped contracts: " + "; ".join(errs))

    _futures_live_block()
