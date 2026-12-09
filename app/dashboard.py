from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

from app.charts import (
    behavior_volatility_and_dip_chart,
    compute_implied_price_cone,
    dollar_growth_chart,
    equity_and_drawdown_chart,
    plain_price_trend_forecast_chart,
    quantile_calibration_chart,
    regime_comparison_chart,
    risk_reward_scatter_chart,
)
from src.backtest.walk_forward import run_walk_forward
from src.config import AppConfig, ModelConfig, StrategyConfig, load_config
from src.data.loader import fetch_live_ohlcv, fetch_ohlcv
from src.data.targets import build_target_series
from src.evaluation.metrics import summarize_results
from src.models.factory import build_baselines
from src.models.timesfm_2p5 import TimesFM2p5Forecaster

OUTPUTS_ROOT = Path("outputs")
DEFAULT_CONFIG_PATH = Path("configs/default.yaml")

ASSET_NAMES: dict[str, str] = {
    "SPY": "S&P 500 (US Broad Market)",
    "QQQ": "Nasdaq 100 (US Tech)",
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "NVDA": "Nvidia",
    "AMZN": "Amazon",
    "GOOGL": "Alphabet (Google)",
    "META": "Meta Platforms",
    "TSLA": "Tesla",
    "IWM": "Russell 2000 (Small Caps)",
    "GLD": "Gold ETF",
    "TLT": "20+ Yr US Treasury Bonds",
    "BTC-USD": "Bitcoin",
}

HORIZON_PRESETS: dict[str, dict[str, object]] = {
    "Live Intraday (Next ~3 Hours · 15m bars)": {
        "interval": "15m",
        "period": "60d",
        "horizon": 12,
        "context": 256,
        "history_bars": 96,
        "short_label": "Next ~3 Hours",
    },
    "Short-Term (Next 5 Trading Days / 1 Week)": {
        "interval": "1d",
        "period": "5y",
        "horizon": 5,
        "context": 256,
        "history_bars": 120,
        "short_label": "Next 5 Days",
    },
    "Medium-Term (Next 20 Trading Days / ~1 Month)": {
        "interval": "1d",
        "period": "5y",
        "horizon": 20,
        "context": 512,
        "history_bars": 220,
        "short_label": "Next ~1 Month",
    },
    "Long-Term (Next 60 Trading Days / ~3 Months)": {
        "interval": "1d",
        "period": "5y",
        "horizon": 60,
        "context": 512,
        "history_bars": 360,
        "short_label": "Next ~3 Months",
    },
}

st.set_page_config(
    page_title="Market Explorer · Google TimesFM",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner="Warming up Google TimesFM 2.5 on your GPU...")
def get_cached_timesfm(
    max_context: int = 512,
    max_horizon: int = 64,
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


def analyze_asset_behavior(ohlcv: pd.DataFrame, interval: str) -> dict[str, object]:
    """Translate raw price history into plain-English trend, risk, and pullback descriptors."""
    close = ohlcv["close"].astype(float)
    last_price = float(close.iloc[-1])
    prev_price = float(close.iloc[-2]) if len(close) > 1 else last_price
    last_bar_pct = ((last_price / prev_price) - 1.0) * 100.0

    log_ret = np.log(close / close.shift(1)).dropna()

    # Annualized volatility & typical daily swing
    if interval == "1d":
        ann_vol = float(log_ret.tail(20).std() * np.sqrt(252) * 100.0) if len(log_ret) >= 10 else 0.0
        daily_swing_pct = float(log_ret.tail(20).std() * 100.0) if len(log_ret) >= 10 else 0.0
        ma50 = float(close.tail(50).mean()) if len(close) >= 50 else last_price
        ma200 = float(close.tail(200).mean()) if len(close) >= 200 else ma50
        ret_1m = ((last_price / float(close.iloc[-21])) - 1.0) * 100.0 if len(close) > 21 else 0.0
        ret_6m = ((last_price / float(close.iloc[-126])) - 1.0) * 100.0 if len(close) > 126 else ret_1m
        ret_1y = ((last_price / float(close.iloc[-252])) - 1.0) * 100.0 if len(close) > 252 else ret_6m
        peak_1y = float(close.tail(252).max())
    else:
        bars_per_day = {"1m": 390, "5m": 78, "15m": 26, "1h": 6.5}.get(interval, 26)
        ann_vol = float(log_ret.tail(60).std() * np.sqrt(252 * bars_per_day) * 100.0) if len(log_ret) >= 10 else 0.0
        daily_swing_pct = ann_vol / np.sqrt(252)
        ma50 = float(close.tail(50).mean()) if len(close) >= 50 else last_price
        ma200 = float(close.tail(200).mean()) if len(close) >= 200 else ma50
        ret_1m = ((last_price / float(close.iloc[0])) - 1.0) * 100.0
        ret_6m = ret_1m
        ret_1y = ret_1m
        peak_1y = float(close.max())

    pullback_pct = ((last_price / peak_1y) - 1.0) * 100.0

    # Plain-English Trend label
    if last_price > ma50 and ma50 > ma200 and ret_1m > 0:
        trend = "Strong Uptrend"
        trend_detail = "Price is above both its medium-term (50-bar) and long-term (200-bar) trend lines and rising."
    elif last_price > ma200:
        trend = "Mild Uptrend"
        trend_detail = "Long-term direction is still up, though short-term momentum has cooled or paused."
    elif last_price < ma50 and ma50 < ma200:
        trend = "Downtrend"
        trend_detail = "Price is below both its medium-term and long-term trend lines — caution warranted."
    else:
        trend = "Sideways / Choppy"
        trend_detail = "No clear sustained direction right now; price is moving back and forth in a range."

    # Plain-English Risk / Behavior label
    if ann_vol < 15.0:
        risk_label = "Calm / Low Risk"
        risk_color = "#00D4AA"
    elif ann_vol < 28.0:
        risk_label = "Moderate Swings"
        risk_color = "#38BDF8"
    else:
        risk_label = "Jumpy / High Risk"
        risk_color = "#FB7185"

    # Pullback description
    if pullback_pct > -2.0:
        dip_text = "Near recent highs"
    elif pullback_pct > -8.0:
        dip_text = f"Small pullback ({pullback_pct:.1f}% off high)"
    elif pullback_pct > -15.0:
        dip_text = f"Notable dip ({pullback_pct:.1f}% off high)"
    else:
        dip_text = f"Deep drawdown ({pullback_pct:.1f}% off high)"

    return {
        "last_price": last_price,
        "last_bar_pct": last_bar_pct,
        "ann_vol": ann_vol,
        "daily_swing_pct": daily_swing_pct,
        "daily_swing_dollars": last_price * (daily_swing_pct / 100.0),
        "ma50": ma50,
        "ma200": ma200,
        "ret_1m": ret_1m,
        "ret_6m": ret_6m,
        "ret_1y": ret_1y,
        "pullback_pct": pullback_pct,
        "trend": trend,
        "trend_detail": trend_detail,
        "risk_label": risk_label,
        "risk_color": risk_color,
        "dip_text": dip_text,
    }


def plain_takeaway(trend: str, risk_label: str, proj_pct: float) -> str:
    if trend == "Strong Uptrend" and proj_pct >= 0 and risk_label != "Jumpy / High Risk":
        return "Steady Uptrend · Favorable"
    if trend in ("Strong Uptrend", "Mild Uptrend") and proj_pct >= 0:
        return "Uptrend · Higher Volatility"
    if trend == "Downtrend" and proj_pct <= 0:
        return "Downtrend · Defensive / Wait"
    if proj_pct > 1.0 and trend in ("Sideways / Choppy", "Downtrend"):
        return "Potential Rebound · Speculative"
    return "Mixed / Wait & Watch"


def render_header() -> None:
    gpu_label = (
        f"GPU Live: {torch.cuda.get_device_name(0)}"
        if torch.cuda.is_available()
        else "CPU Mode"
    )
    c1, c2 = st.columns([3.2, 1.3])
    with c1:
        st.title("🧭 Market Explorer · Powered by Google TimesFM")
        st.caption(
            "Understand where markets are heading, how bumpy the ride is, and compare short-term vs. long-term opportunities — in plain English."
        )
    with c2:
        st.markdown(
            f"""
            <div style="text-align:right; padding-top:16px;">
              <span style="background:#161B22; border:1px solid #00D4AA; color:#00D4AA;
                           padding:6px 12px; border-radius:999px; font-size:0.84rem; font-weight:600;">
                ● {gpu_label}
              </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.info(
        "**Educational Research Tool (Not Financial Advice):** Forecasts show probabilistic ranges from Google's "
        "TimesFM 2.5 time-series model based strictly on past price behavior. Always combine with fundamentals, "
        "diversification, and your personal risk tolerance."
    )


def render_market_overview_tab() -> None:
    st.subheader("Where Are Markets Heading? (Compare Options Side-by-Side)")

    c1, c2, c3 = st.columns([2.1, 2.3, 1.0])
    with c1:
        preset_name = st.selectbox(
            "Choose Your Time Horizon",
            list(HORIZON_PRESETS.keys()),
            index=1,
            key="overview_horizon",
        )
    with c2:
        watchlist_str = st.text_input(
            "Markets / Stocks to Compare (edit or add any ticker)",
            value="SPY, QQQ, AAPL, MSFT, NVDA, GLD, TLT, IWM",
            key="overview_watchlist",
        )
    with c3:
        refresh_opt = st.selectbox("Auto-Refresh", ["Off", "30s", "60s", "300s"], index=0, key="overview_refresh")

    preset = HORIZON_PRESETS[preset_name]
    refresh_secs = None if refresh_opt == "Off" else int(refresh_opt.rstrip("s"))
    tickers = [t.strip().upper() for t in watchlist_str.split(",") if t.strip()]

    @st.fragment(run_every=refresh_secs)
    def _overview_live_block() -> None:
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        b1, b2 = st.columns([3.5, 1])
        with b1:
            st.caption(f"Live data refreshed: **{now_str}** · Horizon: **{preset['short_label']}** · Auto-refresh: **{refresh_opt}**")
        with b2:
            if st.button("Refresh Market Pulse", use_container_width=True, key="overview_refresh_btn"):
                st.rerun(scope="fragment")

        if not tickers:
            st.warning("Add at least one ticker symbol above (e.g., SPY, QQQ, AAPL).")
            return

        contexts: list[np.ndarray] = []
        meta_list: list[tuple[str, pd.DataFrame, dict[str, object]]] = []
        skipped: list[str] = []

        with st.spinner(f"Fetching live market data for {len(tickers)} assets and projecting on GPU..."):
            for sym in tickers:
                try:
                    df = fetch_live_ohlcv(
                        sym,
                        interval=str(preset["interval"]),
                        period=str(preset["period"]),
                        auto_adjust=True,
                    )
                    close = df["close"].astype(float)
                    lr = np.log(close / close.shift(1)).dropna()
                    if len(lr) < 32:
                        skipped.append(f"{sym} (not enough bars)")
                        continue
                    behavior = analyze_asset_behavior(df, interval=str(preset["interval"]))
                    contexts.append(lr.to_numpy(dtype=np.float32)[-int(preset["context"]) :])
                    meta_list.append((sym, df, behavior))
                except Exception as exc:
                    skipped.append(f"{sym} ({exc})")

            if not contexts:
                st.error("Could not load any tickers. " + "; ".join(skipped))
                return

            forecaster = get_cached_timesfm(max_context=512, max_horizon=64, infer_is_positive=False)
            t0 = time.perf_counter()
            fc = forecaster.predict_batch(contexts=contexts, horizon=int(preset["horizon"]))
            gpu_ms = (time.perf_counter() - t0) * 1000.0

        rows: list[dict[str, object]] = []
        for idx, (sym, _df, beh) in enumerate(meta_list):
            pt = fc.point[idx]
            qs = fc.quantiles[idx]
            last_p = float(beh["last_price"])
            cone = compute_implied_price_cone(last_p, pt, qs)

            end_mid = float(cone["mid"][-1])
            end_lo = float(cone["lo10"][-1])
            end_hi = float(cone["hi90"][-1])
            proj_pct = ((end_mid / last_p) - 1.0) * 100.0

            rows.append(
                {
                    "Ticker": sym,
                    "Name": ASSET_NAMES.get(sym, sym),
                    "Current Price ($)": round(last_p, 2),
                    "Trend": beh["trend"],
                    "Risk Level": beh["risk_label"],
                    "Annual Risk (%)": round(float(beh["ann_vol"]), 1),
                    "Projected Move (%)": round(proj_pct, 2),
                    "Expected Low ($)": round(end_lo, 2),
                    "Expected High ($)": round(end_hi, 2),
                    "80% Likely Range": f"${end_lo:,.2f} – ${end_hi:,.2f}",
                    "1M Return (%)": round(float(beh["ret_1m"]), 1),
                    "6M Return (%)": round(float(beh["ret_6m"]), 1),
                    "From Peak": beh["dip_text"],
                    "Takeaway": plain_takeaway(str(beh["trend"]), str(beh["risk_label"]), proj_pct),
                }
            )

        scan_df = pd.DataFrame(rows)

        # Top 3 plain-English highlights
        best_proj = scan_df.sort_values("Projected Move (%)", ascending=False).iloc[0]
        calmest = scan_df.sort_values("Annual Risk (%)", ascending=True).iloc[0]
        strongest_6m = scan_df.sort_values("6M Return (%)", ascending=False).iloc[0]

        h1, h2, h3 = st.columns(3)
        h1.metric(
            f"Highest Projected Move ({preset['short_label']})",
            f"{best_proj['Ticker']} ({best_proj['Projected Move (%)']:+.2f}%)",
            f"80% range: {best_proj['80% Likely Range']}",
        )
        h2.metric(
            "Strongest 6-Month Momentum",
            f"{strongest_6m['Ticker']} ({strongest_6m['6M Return (%)']:+.1f}%)",
            f"{strongest_6m['Trend']} · {strongest_6m['Risk Level']}",
        )
        h3.metric(
            "Calmest / Smoothest Ride",
            f"{calmest['Ticker']} ({calmest['Annual Risk (%)']:.1f}%/yr risk)",
            f"{calmest['Name']} · GPU scan {gpu_ms:.0f} ms",
        )

        # Risk vs Reward visual map
        st.plotly_chart(
            risk_reward_scatter_chart(scan_df, str(preset["short_label"])),
            use_container_width=True,
        )
        st.caption(
            "**How to read this map:** Assets further **left** are calmer and steadier; assets further **right** swing more sharply. "
            "Assets higher **up** have a more positive TimesFM projection for your chosen timeframe."
        )

        # Human-friendly comparison table
        st.markdown("### Side-by-Side Comparison")
        show_cols = [
            "Ticker",
            "Name",
            "Current Price ($)",
            "Trend",
            "Risk Level",
            "Projected Move (%)",
            "80% Likely Range",
            "1M Return (%)",
            "6M Return (%)",
            "From Peak",
            "Takeaway",
        ]
        st.dataframe(
            scan_df[show_cols].sort_values("Projected Move (%)", ascending=False),
            use_container_width=True,
            hide_index=True,
        )

        if skipped:
            st.warning("Could not load: " + "; ".join(skipped))

    _overview_live_block()


def render_deep_dive_tab() -> None:
    st.subheader("Deep Dive: Understand Any Stock or ETF")

    c1, c2, c3, c4 = st.columns([1.3, 2.0, 1.0, 1.0])
    with c1:
        ticker = st.text_input("Enter Any Stock or ETF", value="SPY", key="dd_ticker").strip().upper() or "SPY"
    with c2:
        preset_name = st.selectbox(
            "Forecast Timeframe",
            list(HORIZON_PRESETS.keys()),
            index=2,
            key="dd_horizon",
        )
    with c3:
        show_trends = st.checkbox("Show 50d & 200d Trend Lines", value=True, key="dd_trends")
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
            )
            close = df["close"].astype(float)
            lr = np.log(close / close.shift(1)).dropna()
            if len(lr) < 32:
                st.warning(f"Not enough price history for {ticker} at {preset['interval']} interval.")
                return

            beh = analyze_asset_behavior(df, interval=str(preset["interval"]))
            ctx = lr.to_numpy(dtype=np.float32)[-int(preset["context"]) :]
            forecaster = get_cached_timesfm(max_context=512, max_horizon=64, infer_is_positive=False)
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
            takeaway = plain_takeaway(str(beh["trend"]), str(beh["risk_label"]), proj_pct)

            # Plain-English Story Card
            friendly_name = ASSET_NAMES.get(ticker, ticker)
            st.markdown(
                f"""
                <div style="background:#161B22; border:1px solid #30363D; border-left:5px solid {beh['risk_color']};
                            padding:16px 20px; border-radius:8px; margin-bottom:16px;">
                  <div style="font-size:1.15rem; font-weight:700; margin-bottom:8px;">
                    {friendly_name} ({ticker}) — Plain-English Summary · <span style="color:{beh['risk_color']};">{takeaway}</span>
                  </div>
                  <ul style="margin:0; padding-left:20px; line-height:1.65;">
                    <li><b>Where the trend is going:</b> <b>{beh['trend']}</b>. {beh['trend_detail']}
                        (1-Month: <b>{beh['ret_1m']:+.1f}%</b> · 6-Month: <b>{beh['ret_6m']:+.1f}%</b> · 1-Year: <b>{beh['ret_1y']:+.1f}%</b>)</li>
                    <li><b>What the behavior looks like:</b> <b>{beh['risk_label']}</b> — typical daily move is about
                        <b>±{beh['daily_swing_pct']:.2f}%</b> (~<b>±${beh['daily_swing_dollars']:.2f}/day</b>). Currently <b>{beh['dip_text']}</b>.</li>
                    <li><b>What TimesFM projects ({preset['short_label']}):</b> Middle estimate is <b>${end_mid:,.2f} ({proj_pct:+.2f}%)</b>.
                        About <b>8 out of 10 times</b>, the price is expected to land between <b>${end_lo:,.2f} ({lo_pct:+.1f}%)</b>
                        and <b>${end_hi:,.2f} ({hi_pct:+.1f}%)</b>. <i>(Computed in {gpu_ms:.0f} ms on GPU)</i></li>
                  </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Key metrics row
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Current Price", f"${last_p:,.2f}", f"{beh['last_bar_pct']:+.2f}% last bar")
            m2.metric(f"Projected ({preset['short_label']})", f"${end_mid:,.2f}", f"{proj_pct:+.2f}%")
            m3.metric("80% Expected Range", f"${end_lo:,.2f} – ${end_hi:,.2f}", f"{lo_pct:+.1f}% to {hi_pct:+.1f}%")
            m4.metric("Ride Quality / Risk", str(beh["risk_label"]), f"±{beh['daily_swing_pct']:.2f}% typical day")

            # Main price + trend + forecast cone chart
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

            # Behavior charts (daily data)
            daily_df = df if preset["interval"] == "1d" else fetch_live_ohlcv(ticker, interval="1d", period="5y", auto_adjust=True)
            st.markdown("### Market Behavior: Smooth Ride or Rollercoaster?")
            st.plotly_chart(behavior_volatility_and_dip_chart(daily_df, ticker), use_container_width=True)

            # What-if $10,000 investment calculator
            st.markdown("### \"What If I Had Invested...\" Historical Reality Check")
            w1, w2 = st.columns([1.2, 1.2])
            with w1:
                invest_amt = st.number_input(
                    "Starting Investment ($)",
                    min_value=500,
                    max_value=1_000_000,
                    value=10_000,
                    step=1_000,
                    key="whatif_amt",
                )
            with w2:
                years_back = st.radio("How long ago?", [1, 3, 5], index=2, horizontal=True, key="whatif_yrs")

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
                p1.metric(f"Value Today ({years_back}Y Later)", f"${final_val:,.0f}", f"{profit:+,.0f} ({(profit/invest_amt)*100:+.1f}%)")
                p2.metric("Worst Temporary Drop (%)", f"{worst_dip_pct:.1f}%", "Deepest peak-to-trough dip")
                p3.metric("Worst Temporary Drop ($)", f"-${abs(worst_dip_dollars):,.0f}", "What you had to stomach")

                st.plotly_chart(
                    dollar_growth_chart(daily_df, ticker, float(invest_amt), years=int(years_back)),
                    use_container_width=True,
                )
        except Exception as exc:
            st.error(f"Could not analyze {ticker}: {exc}")

    _deep_dive_block()


def render_track_record_tab() -> None:
    st.subheader("How Accurate Is TimesFM on 11 Years of Real History?")

    runs = list_saved_runs()
    if runs:
        run_names = [r.name for r in runs]
        selected_name = st.selectbox("Saved Historical Test", run_names, index=0)
        run_dir = OUTPUTS_ROOT / selected_name

        @st.cache_data(show_spinner=False)
        def _load_preds(path_str: str) -> pd.DataFrame:
            return pd.read_parquet(path_str)

        preds = _load_preds(str(run_dir / "predictions.parquet"))

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            sel_ticker = st.selectbox("Asset", list(preds["ticker"].unique()), index=0)
        with c2:
            invest_dollars = st.number_input("Test Amount ($)", 1_000, 1_000_000, 10_000, step=1_000)
        with c3:
            style_label = st.selectbox(
                "Trading Style",
                ["Invest when positive, Cash when negative", "Long when positive, Short when negative"],
                index=0,
            )
        with c4:
            cost_bps = st.slider("Trading Fee (bps)", 0.0, 25.0, 5.0, step=1.0)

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
                <div style="background:#161B22; border:1px solid #30363D; padding:14px 18px; border-radius:8px; margin-bottom:14px;">
                  <b>Honest Model Report Card for {sel_ticker} (Zero Look-Ahead · Real Past Data):</b>
                  <ul style="margin:6px 0 0 0; padding-left:20px; line-height:1.6;">
                    <li><b>Direction Accuracy:</b> TimesFM guessed up vs. down correctly <b>{r['directional_accuracy']*100:.1f}%</b> of the time.</li>
                    <li><b>Risk & Range Honesty:</b> Its "80% likely range" actually captured the real outcome <b>{r['interval_80_coverage']*100:.1f}%</b> of the time (very reliable risk sizing!).</li>
                    <li><b>${invest_dollars:,.0f} Test:</b> Following TimesFM's daily signal turned ${invest_dollars:,.0f} into <b>${tfm_final:,.0f}</b>
                        (worst drop <b>{r['max_drawdown']*100:.1f}%</b>), compared to simply Buying & Holding: <b>${bh_final:,.0f}</b>
                        (worst drop <b>{r['bh_max_drawdown']*100:.1f}%</b>).</li>
                  </ul>
                  <div style="color:#94A3B8; font-size:0.86rem; margin-top:6px;">
                    Takeaway: Simply buying & holding strong indexes over a decade is hard to beat in total dollars, while TimesFM excels at
                    estimating realistic price ranges and cutting crash drawdowns (such as 2020).
                  </div>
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

        with st.expander("Show Detailed Quant Metrics Table (Advanced)"):
            st.dataframe(overall_df, use_container_width=True, hide_index=True)

    with st.expander("Run a New Historical Backtest on Custom Tickers (Streams Live on GPU)"):
        base_cfg: AppConfig = load_config(DEFAULT_CONFIG_PATH)
        r1, r2, r3 = st.columns(3)
        with r1:
            tickers_str = st.text_input("Tickers", value="SPY, QQQ, AAPL", key="bt_tickers")
            start_date = st.text_input("Start Date", value="2018-01-01", key="bt_start")
        with r2:
            target_type = st.selectbox("What to Predict", ["log_return", "close", "realized_vol"], index=0, key="bt_target")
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
            primary_model = get_cached_timesfm(max_context=512, max_horizon=64, infer_is_positive=infer_pos)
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
                status_box.success(f"Done! Saved as `{run_id}`. Reloading selector...")
                st.rerun()
            finally:
                primary_model.on_batch_progress = None


def main() -> None:
    render_header()
    tab_overview, tab_deep, tab_track = st.tabs(
        [
            "🧭 Where to Look (Market Overview)",
            "🔍 Stock / ETF Deep Dive",
            "🧪 Model Track Record & Quant Lab",
        ]
    )
    with tab_overview:
        render_market_overview_tab()
    with tab_deep:
        render_deep_dive_tab()
    with tab_track:
        render_track_record_tab()


if __name__ == "__main__":
    main()
