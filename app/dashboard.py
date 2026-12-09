from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
import torch

from app.analytics import (
    ASSET_DIRECTORY,
    DEFAULT_UNIVERSE,
    HORIZON_PRESETS,
    PortfolioScenarioResult,
    analyze_asset_behavior,
    asset_name,
    compute_implied_price_cone,
    historical_crisis_replay,
    plain_stance,
    scan_assets_with_timesfm,
    simulate_portfolio_scenario,
)
from app.charts import (
    behavior_volatility_and_dip_chart,
    compare_scenarios_chart,
    dollar_growth_chart,
    equity_and_drawdown_chart,
    plain_price_trend_forecast_chart,
    quantile_calibration_chart,
    regime_comparison_chart,
    risk_reward_scatter_chart,
    scenario_fan_chart,
)
from app.query_engine import answer_market_question
from src.backtest.walk_forward import run_walk_forward
from src.config import AppConfig, ModelConfig, StrategyConfig, load_config
from src.data.loader import fetch_live_ohlcv, fetch_ohlcv
from src.data.targets import build_target_series
from src.evaluation.metrics import summarize_results
from src.models.factory import build_baselines
from src.models.timesfm_2p5 import TimesFM2p5Forecaster

OUTPUTS_ROOT = Path("outputs")
DEFAULT_CONFIG_PATH = Path("configs/default.yaml")

st.set_page_config(
    page_title="TimesFM Market Intelligence",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
  .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1420px; }
  h1, h2, h3 { letter-spacing: -0.02em; font-weight: 650; }
  .pill {
    display: inline-block;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    margin-left: 6px;
    border: 1px solid #1E293B;
    background: #111827;
  }
  .pill-green { border-color: rgba(16,185,129,0.5); color: #10B981; }
  .pill-blue { border-color: rgba(56,189,248,0.5); color: #38BDF8; }
  .pill-amber { border-color: rgba(245,158,11,0.5); color: #F59E0B; }
  .exec-card {
    background: #111827;
    border: 1px solid #1F2937;
    border-left: 4px solid #10B981;
    border-radius: 10px;
    padding: 18px 22px;
    margin: 10px 0 18px 0;
  }
  .exec-card h4 { margin: 0 0 8px 0; color: #F8FAFC; font-size: 1.08rem; }
  .exec-card p { margin: 0 0 10px 0; color: #CBD5E1; line-height: 1.55; font-size: 0.96rem; }
  .exec-card ul { margin: 6px 0 6px 0; padding-left: 20px; color: #CBD5E1; line-height: 1.6; font-size: 0.93rem; }
  .exec-caveat { color: #94A3B8; font-size: 0.82rem; margin-top: 10px; border-top: 1px solid #1F2937; padding-top: 8px; }
  .guide-box {
    background: #0F172A;
    border: 1px solid #1E293B;
    border-radius: 8px;
    padding: 10px 14px;
    color: #94A3B8;
    font-size: 0.86rem;
    margin-bottom: 12px;
  }
  div[data-testid="stMetric"] {
    background: #111827;
    border: 1px solid #1F2937;
    border-radius: 10px;
    padding: 12px 16px;
  }
  div[data-testid="stTabs"] button[data-baseweb="tab"] {
    font-size: 0.94rem;
    font-weight: 600;
    padding: 10px 18px;
  }
</style>
"""


@st.cache_resource(show_spinner="Loading Google TimesFM 2.5 onto GPU...")
def get_cached_timesfm(
    max_context: int = 512,
    max_horizon: int = 128,
    infer_is_positive: bool = False,
) -> TimesFM2p5Forecaster:
    cfg = ModelConfig(
        name="timesfm_2p5",
        repo_id="google/timesfm-2.5-200m-pytorch",
        max_context=max_context,
        max_horizon=max_horizon,
        normalize_inputs=True,
        use_continuous_quantile_head=True,
        force_flip_invariance=True,
        infer_is_positive=infer_is_positive,
        fix_quantile_crossing=True,
        torch_compile=False,
        batch_size=32,
    )
    forecaster = TimesFM2p5Forecaster(cfg, infer_is_positive=infer_is_positive)
    forecaster._ensure_loaded(max_horizon)
    return forecaster


def list_saved_runs() -> list[Path]:
    if not OUTPUTS_ROOT.exists():
        return []
    runs = [p for p in OUTPUTS_ROOT.iterdir() if p.is_dir() and (p / "predictions.parquet").exists()]
    return sorted(runs, key=lambda p: p.stat().st_mtime, reverse=True)


def us_market_status() -> tuple[str, str]:
    """Check whether regular NYSE/NASDAQ trading hours are currently active."""
    now_ny = datetime.now(ZoneInfo("America/New_York"))
    is_weekday = now_ny.weekday() < 5
    minutes = now_ny.hour * 60 + now_ny.minute
    if is_weekday and (9 * 60 + 30) <= minutes < (16 * 60):
        return (f"US Market Open ({now_ny.strftime('%H:%M')} ET)", "pill-green")
    if is_weekday and ((4 * 60) <= minutes < (9 * 60 + 30) or (16 * 60) <= minutes < (20 * 60)):
        return (f"US Extended Hours ({now_ny.strftime('%H:%M')} ET)", "pill-blue")
    return (f"US Market Closed ({now_ny.strftime('%H:%M')} ET) · Crypto 24/7", "pill-amber")


def render_header() -> bool:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    gpu_text = f"GPU: {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "CPU Mode"
    mkt_text, mkt_cls = us_market_status()

    c1, c2 = st.columns([2.6, 2.0])
    with c1:
        st.markdown("## TimesFM Market Intelligence")
        st.caption(
            "Live probabilistic market analysis, plain-English Q&A, and custom portfolio scenario modeling powered by Google TimesFM 2.5."
        )
    with c2:
        st.markdown(
            f"""
            <div style="text-align:right; padding-top:14px;">
              <span class="pill pill-green">● {gpu_text}</span>
              <span class="pill {mkt_cls}">● {mkt_text}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    bar1, bar2 = st.columns([3.8, 1.2])
    with bar1:
        st.markdown(
            '<div class="guide-box"><b>Research Notice:</b> Forecasts are probabilistic price ranges generated by '
            '<code>google/timesfm-2.5-200m-pytorch</code> strictly from historical market behavior — educational research only, not financial advice.</div>',
            unsafe_allow_html=True,
        )
    with bar2:
        prepost = st.toggle(
            "Include Pre/Post-Market",
            value=False,
            help="Include extended-hours US quotes when fetching intraday bars from Yahoo Finance.",
        )
    return prepost


# =============================================================================
# TAB 1: ASK & QUERY (DIRECT ANSWERS + UNIVERSAL SCREENER)
# =============================================================================
def render_ask_and_query_tab(prepost: bool) -> None:
    st.subheader("Ask a Direct Market Question")
    st.caption(
        "Ask about any stock, ETF, crypto, comparison, risk level, dollar investment, or model track record — answered directly with live data and GPU forecasts."
    )

    starter_questions = [
        "Compare SPY vs QQQ vs AAPL for 3 months",
        "What is the safest option right now?",
        "Should I look at NVDA short-term or long-term?",
        "What happens if I invest $10,000 in SPY for 3 months?",
        "Which assets are in a dip right now?",
        "How accurate is TimesFM on past data?",
    ]

    if "active_question" not in st.session_state:
        st.session_state["active_question"] = starter_questions[0]

    chip_cols = st.columns(3)
    for i, q_text in enumerate(starter_questions):
        if chip_cols[i % 3].button(q_text, use_container_width=True, key=f"chip_{i}"):
            st.session_state["active_question"] = q_text

    q_col, btn_col = st.columns([4.5, 1.0])
    with q_col:
        user_q = st.text_input(
            "Your question",
            value=st.session_state["active_question"],
            label_visibility="collapsed",
            placeholder="e.g. Compare MSFT vs GOOGL for 1 month, or What if I invest $25,000 in QQQ?",
        )
    with btn_col:
        ask_clicked = st.button("Get Direct Answer", type="primary", use_container_width=True)

    if ask_clicked:
        st.session_state["active_question"] = user_q

    query_to_run = st.session_state["active_question"].strip()
    if query_to_run:
        with st.spinner("Analyzing live market data & running TimesFM 2.5 on GPU..."):
            forecaster = get_cached_timesfm(max_context=512, max_horizon=128, infer_is_positive=False)
            ans = answer_market_question(query_to_run, forecaster, prepost=prepost)

        bullets_html = "".join(f"<li>{b}</li>" for b in ans.bullet_points)
        # Convert simple **bold** markdown inside card to HTML <b>
        def _md_bold(s: str) -> str:
            parts = s.split("**")
            return "".join(f"<b>{p}</b>" if idx % 2 == 1 else p for idx, p in enumerate(parts))

        st.markdown(
            f"""
            <div class="exec-card">
              <h4>{ans.headline}</h4>
              <p>{_md_bold(ans.direct_answer)}</p>
              <ul>{_md_bold(bullets_html)}</ul>
              <div class="exec-caveat">Note: {ans.caveat}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if ans.focus_ohlcv is not None and ans.focus_point is not None and ans.focus_quantiles is not None and ans.focus_ticker:
            st.plotly_chart(
                plain_price_trend_forecast_chart(
                    ohlcv=ans.focus_ohlcv,
                    point_log_ret=ans.focus_point,
                    quantiles_log_ret=ans.focus_quantiles,
                    ticker=ans.focus_ticker,
                    interval=ans.focus_interval,
                    history_bars=200 if ans.focus_interval == "1d" else 96,
                    show_trend_lines=True,
                ),
                use_container_width=True,
            )

        if ans.scatter_df is not None and not ans.scatter_df.empty:
            st.plotly_chart(
                risk_reward_scatter_chart(ans.scatter_df, ans.horizon_label),
                use_container_width=True,
            )

        if ans.table is not None and not ans.table.empty:
            st.dataframe(ans.table, use_container_width=True, hide_index=True)

    # --- Universal Screener ("Query Everything") ---
    st.divider()
    st.subheader("Universal Market Screener (Query & Filter Everything)")
    st.caption("Filter across indexes, stocks, sectors, gold, bonds, crypto, or any custom tickers by trend, risk level, and projected move.")

    all_categories = sorted({v["category"] for v in ASSET_DIRECTORY.values()})
    f1, f2, f3, f4 = st.columns([1.6, 1.5, 1.3, 1.3])
    with f1:
        sel_cats = st.multiselect("Asset Categories", all_categories, default=all_categories[:4], key="scr_cats")
        extra_syms = st.text_input("Add Custom Tickers (comma-separated)", value="", placeholder="e.g. AMD, JPM, VOO, SAP.DE", key="scr_extra")
    with f2:
        scr_horizon_name = st.selectbox("Forecast Horizon", list(HORIZON_PRESETS.keys()), index=2, key="scr_horizon")
        trend_filter = st.multiselect(
            "Filter by Trend",
            ["Strong Uptrend", "Mild Uptrend", "Sideways / Choppy", "Downtrend"],
            default=["Strong Uptrend", "Mild Uptrend", "Sideways / Choppy", "Downtrend"],
            key="scr_trend",
        )
    with f3:
        risk_filter = st.multiselect(
            "Filter by Risk Level",
            ["Low Volatility", "Moderate Volatility", "High Volatility"],
            default=["Low Volatility", "Moderate Volatility", "High Volatility"],
            key="scr_risk",
        )
        min_proj = st.slider("Min Projected Move (%)", -10.0, 10.0, -10.0, step=0.5, key="scr_min_proj")
    with f4:
        max_pullback_only = st.checkbox("Only Show Pullbacks (>3% off high)", value=False, key="scr_dip_only")
        sort_by = st.selectbox("Sort Results By", ["Projected Move (%)", "Annual Risk (%)", "6M Return (%)", "Reward/Risk Ratio", "Pullback (%)"], index=0, key="scr_sort")

    if st.button("Run Screener Query on GPU", type="primary", key="run_screener_btn"):
        chosen = [sym for sym, info in ASSET_DIRECTORY.items() if info["category"] in sel_cats]
        for extra in extra_syms.split(","):
            s = extra.strip().upper()
            if s and s not in chosen:
                chosen.append(s)

        if not chosen:
            st.warning("Select at least one category or enter a custom ticker.")
            return

        preset = HORIZON_PRESETS[scr_horizon_name]
        forecaster = get_cached_timesfm(max_context=512, max_horizon=128, infer_is_positive=False)
        with st.spinner(f"Scanning {len(chosen)} assets live on GPU..."):
            df_scan, _om, errs = scan_assets_with_timesfm(
                chosen,
                forecaster,
                interval=str(preset["interval"]),
                period=str(preset["period"]),
                horizon=int(preset["horizon"]),
                context_len=int(preset["context"]),
                prepost=prepost,
            )

        if not df_scan.empty:
            filtered = df_scan[
                df_scan["Trend"].isin(trend_filter)
                & df_scan["Risk Level"].isin(risk_filter)
                & (df_scan["Projected Move (%)"] >= min_proj)
            ]
            if max_pullback_only:
                filtered = filtered[filtered["Pullback (%)"] <= -3.0]

            asc = sort_by in ("Annual Risk (%)", "Pullback (%)")
            filtered = filtered.sort_values(sort_by, ascending=asc)

            st.success(f"Matched **{len(filtered)}** of {len(df_scan)} queried assets.")
            cols = [
                "Ticker", "Name", "Category", "Latest Bar", "Current Price ($)",
                "Trend", "Risk Level", "Annual Risk (%)", "Projected Move (%)",
                "80% Likely Range", "Reward/Risk Ratio", "6M Return (%)", "From Peak", "Stance",
            ]
            st.dataframe(filtered[cols], use_container_width=True, hide_index=True)
            st.download_button(
                "Download Screener Results (CSV)",
                data=filtered[cols].to_csv(index=False).encode("utf-8"),
                file_name="timesfm_screener_results.csv",
                mime="text/csv",
            )
        if errs:
            st.warning("Skipped: " + "; ".join(errs))


# =============================================================================
# TAB 2: MARKET OVERVIEW
# =============================================================================
def render_market_overview_tab(prepost: bool) -> None:
    st.subheader("Live Market Pulse & Opportunity Map")

    c1, c2, c3 = st.columns([2.0, 2.5, 1.0])
    with c1:
        preset_name = st.selectbox("Investment Timeframe", list(HORIZON_PRESETS.keys()), index=1, key="ov_horizon")
    with c2:
        watchlist_str = st.text_input(
            "Tracked Market Basket (edit or add any symbol)",
            value=", ".join(DEFAULT_UNIVERSE),
            key="ov_watchlist",
        )
    with c3:
        refresh_opt = st.selectbox("Auto-Refresh", ["Off", "30s", "60s", "300s"], index=0, key="ov_refresh")

    preset = HORIZON_PRESETS[preset_name]
    refresh_secs = None if refresh_opt == "Off" else int(refresh_opt.rstrip("s"))
    tickers = [t.strip().upper() for t in watchlist_str.split(",") if t.strip()]

    @st.fragment(run_every=refresh_secs)
    def _overview_block() -> None:
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        t1, t2 = st.columns([4, 1])
        with t1:
            st.caption(f"Fetched: **{now_utc}** · Horizon: **{preset['short_label']}** · Auto-refresh: **{refresh_opt}**")
        with t2:
            if st.button("Refresh Now", use_container_width=True, key="ov_refresh_btn"):
                st.rerun(scope="fragment")

        forecaster = get_cached_timesfm(max_context=512, max_horizon=128, infer_is_positive=False)
        t0 = time.perf_counter()
        with st.spinner("Fetching live market bars & running GPU batch forecast..."):
            scan_df, _om, skipped = scan_assets_with_timesfm(
                tickers,
                forecaster,
                interval=str(preset["interval"]),
                period=str(preset["period"]),
                horizon=int(preset["horizon"]),
                context_len=int(preset["context"]),
                prepost=prepost,
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if scan_df.empty:
            st.error("No market data returned. " + "; ".join(skipped))
            return

        best_proj = scan_df.sort_values("Projected Move (%)", ascending=False).iloc[0]
        calmest = scan_df.sort_values("Annual Risk (%)", ascending=True).iloc[0]
        strongest_6m = scan_df.sort_values("6M Return (%)", ascending=False).iloc[0]
        n_up = int(scan_df["Trend"].str.contains("Uptrend").sum())

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Market Breadth", f"{n_up} / {len(scan_df)} Uptrends", f"Avg Risk: {scan_df['Annual Risk (%)'].mean():.1f}%/yr")
        k2.metric(f"Top Projection ({preset['short_label']})", f"{best_proj['Ticker']} ({best_proj['Projected Move (%)']:+.2f}%)", str(best_proj["80% Likely Range"]))
        k3.metric("Strongest 6M Trend", f"{strongest_6m['Ticker']} ({strongest_6m['6M Return (%)']:+.1f}%)", str(strongest_6m["Trend"]))
        k4.metric("Calmest Ride", f"{calmest['Ticker']} ({calmest['Annual Risk (%)']:.1f}%/yr)", f"Live scan {elapsed_ms:.0f} ms")

        st.plotly_chart(risk_reward_scatter_chart(scan_df, str(preset["short_label"])), use_container_width=True)

        with st.expander("How to read the Risk vs. Return Map and Table"):
            st.markdown(
                """
                - **Horizontal Axis (Risk / Volatility):** Assets further **left** have smoother, steadier day-to-day moves; assets further **right** experience larger swings.
                - **Vertical Axis (Projected Move):** TimesFM's middle projection over your selected horizon.
                - **80% Likely Range:** Historically, TimesFM's 10th–90th percentile band has captured **~79–80% of real outcomes** — use this to check whether the potential downside fits your comfort level.
                - **Latest Bar:** Shows the exact market timestamp returned by Yahoo Finance (US stocks pause overnight/weekends while `BTC-USD` updates 24/7).
                """
            )

        cols = [
            "Ticker", "Name", "Latest Bar", "Current Price ($)", "Last Move (%)",
            "Trend", "Risk Level", "Projected Move (%)", "80% Likely Range",
            "1M Return (%)", "6M Return (%)", "From Peak", "Stance",
        ]
        st.dataframe(scan_df[cols].sort_values("Projected Move (%)", ascending=False), use_container_width=True, hide_index=True)

        if skipped:
            st.warning("Skipped: " + "; ".join(skipped))

    _overview_block()


# =============================================================================
# TAB 3: STOCK / ETF DEEP DIVE
# =============================================================================
def render_deep_dive_tab(prepost: bool) -> None:
    st.subheader("Single-Asset Deep Dive & Behavior Analysis")

    c1, c2, c3, c4 = st.columns([1.2, 2.2, 1.1, 1.0])
    with c1:
        ticker = st.text_input("Ticker Symbol", value="SPY", key="dd_ticker").strip().upper() or "SPY"
    with c2:
        preset_name = st.selectbox("Forecast Horizon", list(HORIZON_PRESETS.keys()), index=2, key="dd_horizon")
    with c3:
        show_trends = st.checkbox("Show 50d & 200d Averages", value=True, key="dd_trends")
    with c4:
        refresh_opt = st.selectbox("Auto-Refresh", ["Off", "30s", "60s", "300s"], index=0, key="dd_refresh")

    preset = HORIZON_PRESETS[preset_name]
    refresh_secs = None if refresh_opt == "Off" else int(refresh_opt.rstrip("s"))

    @st.fragment(run_every=refresh_secs)
    def _deep_dive_block() -> None:
        try:
            df = fetch_live_ohlcv(
                ticker=ticker,
                interval=str(preset["interval"]),
                period=str(preset["period"]),
                auto_adjust=True,
                prepost=prepost,
            )
            close = df["close"].astype(float)
            lr = np.log(close / close.shift(1)).dropna()
            if len(lr) < 32:
                st.warning(f"Not enough history for {ticker} ({len(lr)} bars).")
                return

            beh = analyze_asset_behavior(df, interval=str(preset["interval"]))
            ctx = lr.to_numpy(dtype=np.float32)[-int(preset["context"]) :]
            forecaster = get_cached_timesfm(max_context=512, max_horizon=128, infer_is_positive=False)
            t0 = time.perf_counter()
            fc = forecaster.predict_batch(contexts=[ctx], horizon=int(preset["horizon"]))
            gpu_ms = (time.perf_counter() - t0) * 1000.0

            pt = fc.point[0]
            qs = fc.quantiles[0]
            last_p = float(beh["last_price"])
            cone = compute_implied_price_cone(last_p, pt, qs)

            end_mid = float(cone["mid"][-1])
            end_lo = float(cone["lo10"][-1])
            end_hi = float(cone["hi90"][-1])
            proj_pct = ((end_mid / last_p) - 1.0) * 100.0
            lo_pct = ((end_lo / last_p) - 1.0) * 100.0
            hi_pct = ((end_hi / last_p) - 1.0) * 100.0
            stance = plain_stance(str(beh["trend"]), str(beh["risk_label"]), proj_pct)
            latest_bar = pd.Timestamp(beh["last_ts"]).strftime("%Y-%m-%d %H:%M") if preset["interval"] != "1d" else pd.Timestamp(beh["last_ts"]).strftime("%Y-%m-%d")

            st.markdown(
                f"""
                <div class="exec-card" style="border-left-color:{beh['risk_color']};">
                  <h4>{asset_name(ticker)} ({ticker}) · {stance} <span style="color:#94A3B8; font-weight:400; font-size:0.85rem;">(Latest bar: {latest_bar} · GPU {gpu_ms:.0f} ms)</span></h4>
                  <ul>
                    <li><b>Trend Structure:</b> <b>{beh['trend']}</b> — {beh['trend_detail']}
                        (1M: <b>{beh['ret_1m']:+.1f}%</b> · 6M: <b>{beh['ret_6m']:+.1f}%</b> · 1Y: <b>{beh['ret_1y']:+.1f}%</b>).</li>
                    <li><b>Market Behavior:</b> <b>{beh['risk_label']}</b> ({beh['ann_vol']:.1f}%/yr). Typical daily move is
                        <b>±{beh['daily_swing_pct']:.2f}%</b> (~<b>±${beh['daily_swing_dollars']:.2f}/day</b>). {beh['vol_regime_note']} Currently <b>{beh['dip_text']}</b>.</li>
                    <li><b>TimesFM Projection ({preset['short_label']}):</b> Middle estimate <b>${end_mid:,.2f} ({proj_pct:+.2f}%)</b>;
                        80% expected range <b>${end_lo:,.2f} ({lo_pct:+.1f}%)</b> to <b>${end_hi:,.2f} ({hi_pct:+.1f}%)</b>.</li>
                  </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Current Price", f"${last_p:,.2f}", f"{beh['last_bar_pct']:+.2f}% latest bar")
            m2.metric(f"Projected ({preset['short_label']})", f"${end_mid:,.2f}", f"{proj_pct:+.2f}%")
            m3.metric("80% Expected Range", f"${end_lo:,.2f} – ${end_hi:,.2f}", f"{lo_pct:+.1f}% to {hi_pct:+.1f}%")
            m4.metric("Volatility Profile", str(beh["risk_label"]), f"±{beh['daily_swing_pct']:.2f}% / day")

            st.plotly_chart(
                plain_price_trend_forecast_chart(
                    ohlcv=df,
                    point_log_ret=pt,
                    quantiles_log_ret=qs,
                    ticker=ticker,
                    interval=str(preset["interval"]),
                    history_bars=int(preset["history_bars"]),
                    show_trend_lines=show_trends,
                ),
                use_container_width=True,
            )

            daily_df = df if preset["interval"] == "1d" else fetch_live_ohlcv(ticker, interval="1d", period="5y", auto_adjust=True)
            st.plotly_chart(behavior_volatility_and_dip_chart(daily_df, ticker), use_container_width=True)

            st.markdown("#### Historical Dollar Reality Check")
            w1, w2 = st.columns([1.2, 1.2])
            with w1:
                invest_amt = st.number_input("Starting Amount ($)", 500, 1_000_000, 10_000, step=1_000, key="dd_invest")
            with w2:
                years_back = st.radio("Lookback Period", [1, 3, 5], index=2, horizontal=True, key="dd_years")

            cutoff = daily_df.index[-1] - pd.Timedelta(days=int(years_back * 365.25))
            hist_sub = daily_df[daily_df.index >= cutoff]
            if len(hist_sub) > 5:
                c_sub = hist_sub["close"].astype(float)
                val_series = invest_amt * (c_sub / c_sub.iloc[0])
                final_val = float(val_series.iloc[-1])
                profit = final_val - invest_amt
                peak_val = val_series.cummax()
                worst_dip_pct = float(((val_series - peak_val) / peak_val).min()) * 100.0
                worst_dip_dollars = float((val_series - peak_val).min())

                p1, p2, p3 = st.columns(3)
                p1.metric(f"Value After {years_back}Y", f"${final_val:,.0f}", f"{profit:+,.0f} ({(profit/invest_amt)*100:+.1f}%)")
                p2.metric("Worst Temporary Drop (%)", f"{worst_dip_pct:.1f}%", "Peak-to-trough drawdown")
                p3.metric("Worst Temporary Drop ($)", f"-${abs(worst_dip_dollars):,.0f}", "Max unrealized dip")
                st.plotly_chart(dollar_growth_chart(daily_df, ticker, float(invest_amt), years=int(years_back)), use_container_width=True)
        except Exception as exc:
            st.error(f"Could not analyze {ticker}: {exc}")

    _deep_dive_block()


# =============================================================================
# TAB 4: SCENARIO STUDIO (CREATE, STRESS-TEST & COMPARE SCENARIOS)
# =============================================================================
def render_scenario_studio_tab() -> None:
    st.subheader("Portfolio & Market Scenario Studio")
    st.caption(
        "Design custom short-term or long-term portfolios, apply stress shocks or tailwinds, simulate 1,500 correlated TimesFM-calibrated paths, and compare multiple scenarios side by side."
    )

    if "saved_scenarios" not in st.session_state:
        st.session_state["saved_scenarios"] = []
    if "sc_portfolio_preset" not in st.session_state:
        st.session_state["sc_portfolio_preset"] = {"SPY": 60, "QQQ": 20, "GLD": 20}
    if "sc_stress_params" not in st.session_state:
        st.session_state["sc_stress_params"] = {"drift": 0.0, "vol": 1.0, "shock": 0.0, "name": "Base Case (TimesFM)"}

    # Quick Portfolio Templates + Stress Presets
    st.markdown("**1. Quick Templates (Optional)**")
    p_cols = st.columns(4)
    if p_cols[0].button("Balanced 60/40 (SPY · TLT)", use_container_width=True):
        st.session_state["sc_portfolio_preset"] = {"SPY": 60, "TLT": 40}
        st.rerun()
    if p_cols[1].button("All-Weather (SPY · TLT · GLD)", use_container_width=True):
        st.session_state["sc_portfolio_preset"] = {"SPY": 50, "TLT": 30, "GLD": 20}
        st.rerun()
    if p_cols[2].button("Growth Tech (QQQ · MSFT · NVDA)", use_container_width=True):
        st.session_state["sc_portfolio_preset"] = {"QQQ": 50, "MSFT": 25, "NVDA": 25}
        st.rerun()
    if p_cols[3].button("Core Index (100% SPY)", use_container_width=True):
        st.session_state["sc_portfolio_preset"] = {"SPY": 100}
        st.rerun()

    s_cols = st.columns(5)
    if s_cols[0].button("Base Case (Pure TimesFM)", use_container_width=True):
        st.session_state["sc_stress_params"] = {"drift": 0.0, "vol": 1.0, "shock": 0.0, "name": "Base Case (TimesFM)"}
        st.rerun()
    if s_cols[1].button("Bull Tailwind (+10% / Calm)", use_container_width=True):
        st.session_state["sc_stress_params"] = {"drift": 10.0, "vol": 0.85, "shock": 0.0, "name": "Bull Market Tailwind"}
        st.rerun()
    if s_cols[2].button("Correction (-10% / 1.5x Vol)", use_container_width=True):
        st.session_state["sc_stress_params"] = {"drift": -5.0, "vol": 1.5, "shock": -10.0, "name": "10% Market Correction"}
        st.rerun()
    if s_cols[3].button("Crash Shock (-25% / 2.5x Vol)", use_container_width=True):
        st.session_state["sc_stress_params"] = {"drift": -10.0, "vol": 2.5, "shock": -25.0, "name": "Severe Crash Stress Test"}
        st.rerun()
    if s_cols[4].button("High-Vol Chop (0% / 1.8x Vol)", use_container_width=True):
        st.session_state["sc_stress_params"] = {"drift": 0.0, "vol": 1.8, "shock": 0.0, "name": "High-Volatility Chop"}
        st.rerun()

    st.markdown("**2. Configure Your Portfolio & Market Assumptions**")
    left, right = st.columns([1.15, 1.15])
    sp = st.session_state["sc_stress_params"]

    with left:
        scenario_name = st.text_input("Scenario Label", value=str(sp["name"]))
        all_known = list(ASSET_DIRECTORY.keys())
        default_tickers = list(st.session_state["sc_portfolio_preset"].keys())
        chosen_assets = st.multiselect(
            "Select Portfolio Assets",
            options=all_known,
            default=[t for t in default_tickers if t in all_known] or ["SPY"],
        )
        custom_asset = st.text_input("Or add any custom ticker (optional)", value="", placeholder="e.g. AMD, VOO").strip().upper()
        if custom_asset and custom_asset not in chosen_assets:
            chosen_assets.append(custom_asset)

        weights: dict[str, float] = {}
        if chosen_assets:
            w_cols = st.columns(min(len(chosen_assets), 4))
            for idx, sym in enumerate(chosen_assets):
                default_w = int(st.session_state["sc_portfolio_preset"].get(sym, round(100 / len(chosen_assets))))
                weights[sym] = float(
                    w_cols[idx % len(w_cols)].number_input(
                        f"{sym} Weight %",
                        min_value=0,
                        max_value=100,
                        value=default_w,
                        step=5,
                        key=f"w_{sym}",
                    )
                )

        c_cap1, c_cap2, c_cap3 = st.columns(3)
        with c_cap1:
            starting_capital = st.number_input("Starting Capital ($)", 500, 5_000_000, 10_000, step=1_000)
        with c_cap2:
            monthly_dca = st.number_input("Monthly Add / DCA ($)", 0, 100_000, 0, step=250)
        with c_cap3:
            horizon_map = {"1 Week (5d)": 5, "1 Month (20d)": 20, "3 Months (60d)": 60, "6 Months (120d)": 120}
            h_choice = st.selectbox("Scenario Horizon", list(horizon_map.keys()), index=2)
            horizon_days = horizon_map[h_choice]

    with right:
        annual_drift_shift = st.slider(
            "Macro Drift Shift (Annualized %)",
            min_value=-30.0,
            max_value=30.0,
            value=float(sp["drift"]),
            step=1.0,
            help="Shift expected annualized returns up (bull tailwind) or down (recession headwind) relative to TimesFM's baseline.",
        )
        vol_mult = st.slider(
            "Volatility / Risk Multiplier",
            min_value=0.5,
            max_value=3.0,
            value=float(sp["vol"]),
            step=0.1,
            help="1.0x uses TimesFM's calibrated volatility; 2.0x doubles daily swing sizes to stress-test turbulent markets.",
        )
        immediate_shock = st.slider(
            "Immediate Day-1 Shock (%)",
            min_value=-30.0,
            max_value=15.0,
            value=float(sp["shock"]),
            step=1.0,
            help="Simulate an immediate gap drop or rally on day 1 (e.g. -20% sudden crash).",
        )
        use_stoploss = st.checkbox("Apply Portfolio Stop-Loss Guardrail (Exit to Cash if Drop Exceeds Threshold)", value=False)
        stop_loss_val = st.slider("Stop-Loss Threshold (%)", 5.0, 30.0, 10.0, step=1.0) if use_stoploss else None

    b1, b2, b3 = st.columns([1.6, 1.6, 1.0])
    run_sc = b1.button("Simulate Scenario on GPU", type="primary", use_container_width=True)
    save_sc = b2.button("Simulate & Save to Comparison", use_container_width=True)
    if b3.button("Clear Saved", use_container_width=True):
        st.session_state["saved_scenarios"] = []
        st.session_state.pop("last_scenario_result", None)
        st.rerun()

    if run_sc or save_sc:
        if not weights or sum(weights.values()) <= 0:
            st.warning("Assign at least one positive asset weight.")
        else:
            forecaster = get_cached_timesfm(max_context=512, max_horizon=128, infer_is_positive=False)
            with st.spinner("Running TimesFM 2.5 GPU forecast & 1,500 correlated portfolio paths..."):
                res, ohlcv_map = simulate_portfolio_scenario(
                    name=scenario_name.strip() or "Custom Scenario",
                    weights=weights,
                    forecaster=forecaster,
                    starting_capital=float(starting_capital),
                    monthly_contribution=float(monthly_dca),
                    horizon_days=horizon_days,
                    annual_drift_shift_pct=annual_drift_shift,
                    volatility_multiplier=vol_mult,
                    immediate_shock_pct=immediate_shock,
                    stop_loss_pct=stop_loss_val,
                )
            st.session_state["last_scenario_result"] = res
            st.session_state["last_scenario_ohlcv"] = ohlcv_map
            if save_sc:
                # Replace if same name exists, else append
                existing = [s for s in st.session_state["saved_scenarios"] if s.name != res.name]
                existing.append(res)
                st.session_state["saved_scenarios"] = existing

    if "last_scenario_result" in st.session_state:
        res: PortfolioScenarioResult = st.session_state["last_scenario_result"]
        ohlcv_map = st.session_state.get("last_scenario_ohlcv", {})

        alloc_summary = " · ".join(f"{k} {v*100:.0f}%" for k, v in res.weights.items())
        net_med = res.expected_final - res.total_contributed
        net_lo = res.downside_10_final - res.total_contributed
        net_hi = res.upside_90_final - res.total_contributed

        st.markdown(
            f"""
            <div class="exec-card">
              <h4>Scenario Result: {res.name} <span style="color:#94A3B8; font-weight:400; font-size:0.86rem;">({alloc_summary} · {res.horizon_days} trading days)</span></h4>
              <p>Starting with <b>${res.starting_capital:,.0f}</b> (total contributed: <b>${res.total_contributed:,.0f}</b>),
                 the median projected value is <b>${res.expected_final:,.0f} ({net_med:+,.0f})</b>, with a
                 <b>{res.prob_profit:.0f}%</b> modeled probability of finishing above your total contributions.
                 In a bad 1-in-10 scenario, value finishes near <b>${res.downside_10_final:,.0f} ({net_lo:+,.0f})</b>;
                 in a strong 9-in-10 scenario, it reaches <b>${res.upside_90_final:,.0f} ({net_hi:+,.0f})</b>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Median Projected Value", f"${res.expected_final:,.0f}", f"{(net_med/res.total_contributed)*100:+.1f}%")
        k2.metric("Downside Case (10th pct)", f"${res.downside_10_final:,.0f}", f"{net_lo:+,.0f}")
        k3.metric("Upside Case (90th pct)", f"${res.upside_90_final:,.0f}", f"{net_hi:+,.0f}")
        k4.metric("Probability of Profit", f"{res.prob_profit:.1f}%", "Above total contributed")
        k5.metric("Typical / Severe Dip", f"{res.median_max_drawdown_pct:.1f}%", f"1-in-10 worst dip: {res.worst_10_drawdown_pct:.1f}%")

        st.plotly_chart(scenario_fan_chart(res), use_container_width=True)

        if ohlcv_map:
            replay_df = historical_crisis_replay(res.weights, ohlcv_map, starting_capital=res.starting_capital)
            if not replay_df.empty:
                st.markdown("#### Historical Stress Replay (How This Exact Portfolio Performed in Real Past Markets)")
                st.dataframe(replay_df, use_container_width=True, hide_index=True)

    saved: list[PortfolioScenarioResult] = st.session_state["saved_scenarios"]
    if len(saved) >= 1:
        st.divider()
        st.markdown(f"### Saved Scenario Comparison ({len(saved)} saved)")
        st.plotly_chart(compare_scenarios_chart(saved), use_container_width=True)
        comp_rows = [
            {
                "Scenario": s.name,
                "Allocation": ", ".join(f"{k} {v*100:.0f}%" for k, v in s.weights.items()),
                "Horizon (d)": s.horizon_days,
                "Contributed ($)": round(s.total_contributed, 0),
                "Downside 10% ($)": round(s.downside_10_final, 0),
                "Median ($)": round(s.expected_final, 0),
                "Upside 90% ($)": round(s.upside_90_final, 0),
                "Prob. Profit (%)": round(s.prob_profit, 1),
                "1-in-10 Worst Dip (%)": round(s.worst_10_drawdown_pct, 1),
            }
            for s in saved
        ]
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)


# =============================================================================
# TAB 5: MODEL TRACK RECORD & QUANT LAB
# =============================================================================
def render_track_record_tab() -> None:
    st.subheader("Model Track Record (11-Year Zero-Lookahead Validation)")
    st.caption("Honest audit of how TimesFM 2.5 actually performed on real historical market regimes without peeking at future prices.")

    runs = list_saved_runs()
    if runs:
        run_names = [r.name for r in runs]
        selected_name = st.selectbox("Saved Historical Validation Run", run_names, index=0)
        run_dir = OUTPUTS_ROOT / selected_name

        @st.cache_data(show_spinner=False)
        def _load_preds(path_str: str) -> pd.DataFrame:
            return pd.read_parquet(path_str)

        preds = _load_preds(str(run_dir / "predictions.parquet"))

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            sel_ticker = st.selectbox("Asset", list(preds["ticker"].unique()), index=0)
        with c2:
            invest_dollars = st.number_input("Test Capital ($)", 1_000, 1_000_000, 10_000, step=1_000)
        with c3:
            style_label = st.selectbox(
                "Strategy Rule",
                ["Invest when forecast > 0, Cash otherwise", "Long when > 0, Short when < 0"],
                index=0,
            )
        with c4:
            cost_bps = st.slider("Trading Cost (bps)", 0.0, 25.0, 5.0, step=1.0)

        strat_mode = "long_flat" if style_label.startswith("Invest") else "long_short"
        strat_cfg = StrategyConfig(mode=strat_mode, signal_threshold=0.0, transaction_cost_bps=cost_bps)
        overall_df, regime_df = summarize_results(preds, strat_cfg)

        tfm_row = overall_df[(overall_df["ticker"] == sel_ticker) & (overall_df["model"] == "timesfm_2p5")]
        if not tfm_row.empty:
            r = tfm_row.iloc[0]
            tfm_final = invest_dollars * (1.0 + float(r["cum_return"]))
            bh_final = invest_dollars * (1.0 + float(r["bh_cum_return"]))
            st.markdown(
                f"""
                <div class="exec-card">
                  <h4>Validation Report Card: {sel_ticker} (2016–2026)</h4>
                  <ul>
                    <li><b>Daily Direction Accuracy:</b> <b>{r['directional_accuracy']*100:.1f}%</b> (guessing next-day up/down direction).</li>
                    <li><b>Range Honesty (Key Strength):</b> TimesFM's 80% uncertainty band actually contained reality <b>{r['interval_80_coverage']*100:.1f}%</b> of the time.</li>
                    <li><b>${invest_dollars:,.0f} Historical Comparison:</b> TimesFM signal ended at <b>${tfm_final:,.0f}</b> (worst drop <b>{r['max_drawdown']*100:.1f}%</b>)
                        vs. Buy & Hold at <b>${bh_final:,.0f}</b> (worst drop <b>{r['bh_max_drawdown']*100:.1f}%</b>).</li>
                  </ul>
                  <div class="exec-caveat">Why this matters: TimesFM is most valuable for honest risk ranges, volatility awareness, and scenario planning — not as a blind daily trading bot.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.plotly_chart(
            equity_and_drawdown_chart(preds, sel_ticker, strat_cfg, starting_dollars=float(invest_dollars)),
            use_container_width=True,
        )

        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(quantile_calibration_chart(overall_df, sel_ticker), use_container_width=True)
        with col_b:
            if not regime_df.empty:
                st.plotly_chart(
                    regime_comparison_chart(regime_df, "ann_sharpe", "Risk-Adjusted Score (Sharpe) by Market Era"),
                    use_container_width=True,
                )

        with st.expander("Advanced Quant Metrics Table (MAE, RMSE, Spearman IC, Pinball Loss)"):
            st.dataframe(overall_df, use_container_width=True, hide_index=True)

    with st.expander("Run a New Walk-Forward Historical Backtest on Custom Tickers"):
        base_cfg: AppConfig = load_config(DEFAULT_CONFIG_PATH)
        r1, r2, r3 = st.columns(3)
        with r1:
            tickers_str = st.text_input("Tickers", value="SPY, QQQ, AAPL", key="bt_tickers")
            start_date = st.text_input("Start Date", value="2018-01-01", key="bt_start")
        with r2:
            target_type = st.selectbox("Target", ["log_return", "close", "realized_vol"], index=0, key="bt_target")
            horizon = st.slider("Horizon (days)", 1, 20, 5, key="bt_h")
        with r3:
            step_size = st.slider("Step Size (days)", 1, 20, 5, key="bt_step")
            cost_bps_run = st.number_input("Trading Fee (bps)", 0.0, 50.0, 5.0, key="bt_cost")

        if st.button("Start Live Backtest on GPU", type="primary"):
            tickers = [t.strip().upper() for t in tickers_str.split(",") if t.strip()]
            cfg = base_cfg
            cfg.data.tickers = tickers
            cfg.data.start_date = start_date
            cfg.target.type = target_type
            cfg.walk_forward.horizon = horizon
            cfg.walk_forward.step_size = step_size
            cfg.strategy.transaction_cost_bps = float(cost_bps_run)

            infer_pos = target_type != "log_return"
            primary_model = get_cached_timesfm(max_context=512, max_horizon=128, infer_is_positive=infer_pos)
            all_models = [primary_model, *build_baselines(cfg)]

            status_box = st.empty()
            pbar = st.progress(0.0)
            all_preds: list[pd.DataFrame] = []
            try:
                for i, sym in enumerate(tickers):
                    status_box.info(f"[{i+1}/{len(tickers)}] Testing **{sym}** across historical periods...")
                    ohlcv = fetch_ohlcv(sym, start_date=cfg.data.start_date, cache_dir=cfg.data.cache_dir, use_cache=True)
                    prepared = build_target_series(ohlcv, ticker=sym, target_type=cfg.target.type)

                    def _cb(done: int, total: int) -> None:
                        pbar.progress(min((i + done / max(total, 1)) / len(tickers), 1.0))

                    primary_model.on_batch_progress = _cb
                    all_preds.append(run_walk_forward(prepared, all_models, cfg.walk_forward, max_context=cfg.model.max_context))
                    primary_model.on_batch_progress = None

                pbar.progress(1.0)
                full_preds = pd.concat(all_preds, ignore_index=True)
                overall_new, regime_new = summarize_results(full_preds, cfg.strategy)
                run_id = f"ui_{target_type}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
                out_dir = OUTPUTS_ROOT / run_id
                out_dir.mkdir(parents=True, exist_ok=True)
                full_preds.to_parquet(out_dir / "predictions.parquet", index=False)
                overall_new.to_csv(out_dir / "summary_overall.csv", index=False)
                regime_new.to_csv(out_dir / "summary_by_regime.csv", index=False)
                (out_dir / "run_metadata.json").write_text(
                    json.dumps({"run_id": run_id, "tickers": tickers, "target_type": target_type}, indent=2),
                    encoding="utf-8",
                )
                status_box.success(f"Completed & saved as `{run_id}`.")
                st.rerun()
            finally:
                primary_model.on_batch_progress = None


def main() -> None:
    prepost = render_header()
    tab_ask, tab_overview, tab_deep, tab_scenarios, tab_track = st.tabs(
        [
            "Ask & Query",
            "Market Overview",
            "Stock / ETF Deep Dive",
            "Scenario Studio",
            "Model Track Record",
        ]
    )
    with tab_ask:
        render_ask_and_query_tab(prepost)
    with tab_overview:
        render_market_overview_tab(prepost)
    with tab_deep:
        render_deep_dive_tab(prepost)
    with tab_scenarios:
        render_scenario_studio_tab()
    with tab_track:
        render_track_record_tab()


if __name__ == "__main__":
    main()
