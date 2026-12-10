from __future__ import annotations

import base64
import html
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
    DEFAULT_UNIVERSE,
    HORIZON_PRESETS,
    PortfolioScenarioResult,
    analyze_asset_behavior,
    asset_description,
    asset_links,
    asset_name,
    compute_implied_price_cone,
    get_full_asset_directory,
    historical_crisis_replay,
    plain_stance,
    save_custom_asset,
    scan_assets_with_timesfm,
    search_yahoo_symbols,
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
from app.benchmarks_ui import (
    render_live_prediction_ledger_section,
    render_portfolio_benchmark_section,
    render_significance_section,
)
from app.autopilot_ui import render_autopilot_tab
from app.derivatives_ui import render_futures_tab, render_options_tab
from app.experiments_ui import render_experiments_tab
from app.planner_ui import render_investment_planner_tab
from app.query_engine import answer_market_question
from src.trading.autopilot_state import load_autopilot_config
from src.trading.challenge import compute_live_challenge_status
from src.trading.experiments_log import ExperimentsLog
from src.trading.session_store import (
    delete_persisted_keys,
    load_persisted_state,
    save_persisted_values,
)
from app.trade_desk_ui import render_trade_desk_tab
from src.backtest.vol_targeted import run_vol_targeted_backtest
from src.backtest.walk_forward import run_walk_forward
from src.config import AppConfig, ModelConfig, StrategyConfig, load_config
from src.data.loader import fetch_live_ohlcv, fetch_ohlcv
from src.data.targets import build_target_series
from src.evaluation.metrics import summarize_results
from src.models.factory import build_baselines
from src.models.timesfm_2p5 import TimesFM2p5Forecaster

OUTPUTS_ROOT = Path("outputs")
DEFAULT_CONFIG_PATH = Path("configs/default.yaml")

_SENTINEL_ICON_PATH = Path("assets/sentinel_icon.png")

st.set_page_config(
    page_title="Sentinel AI — Market Intelligence",
    page_icon=str(_SENTINEL_ICON_PATH) if _SENTINEL_ICON_PATH.exists() else "◆",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
  .block-container { padding-top: 3.2rem; padding-bottom: 2.5rem; max-width: 1420px; }
  h1, h2, h3 { letter-spacing: -0.02em; font-weight: 650; }
  .status-pill-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    margin: 4px 0 10px 0;
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    border: 1px solid #1E293B;
    background: #111827;
    white-space: nowrap;
  }
  .pill-green { border-color: rgba(16,185,129,0.5); color: #10B981; }
  .pill-blue { border-color: rgba(56,189,248,0.5); color: #38BDF8; }
  .pill-amber { border-color: rgba(245,158,11,0.5); color: #F59E0B; }

  /* Reusable small hoverable (i) info icon */
  .info-i {
    position: relative;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 17px;
    height: 17px;
    border-radius: 50%;
    background: rgba(56, 189, 248, 0.14);
    border: 1px solid rgba(56, 189, 248, 0.55);
    color: #38BDF8;
    font-size: 11px;
    font-weight: 700;
    font-style: normal;
    line-height: 1;
    cursor: help;
    margin: 0 4px 0 7px;
    flex-shrink: 0;
    vertical-align: middle;
    user-select: none;
    transition: border-color 0.15s, color 0.15s, background 0.15s;
  }
  .info-i:hover {
    background: rgba(16, 185, 129, 0.2);
    border-color: #10B981;
    color: #10B981;
  }
  .info-i::after {
    content: attr(data-tip);
    position: absolute;
    bottom: calc(100% + 8px);
    left: 50%;
    transform: translateX(-50%);
    width: 280px;
    max-width: 70vw;
    padding: 9px 11px;
    border-radius: 8px;
    background: #0F172A;
    border: 1px solid #334155;
    color: #E2E8F0;
    font-size: 12px;
    font-weight: 400;
    line-height: 1.45;
    text-align: left;
    white-space: normal;
    box-shadow: 0 10px 25px rgba(0, 0, 0, 0.55);
    opacity: 0;
    pointer-events: none;
    z-index: 9999;
    transition: opacity 0.15s ease-in-out;
  }
  .info-i:hover::after {
    opacity: 1;
  }
  .info-i-right::after {
    left: auto;
    right: 0;
    transform: none;
  }
  .info-i-down::after {
    bottom: auto;
    top: calc(100% + 8px);
  }
  .section-row {
    display: flex;
    align-items: center;
    margin: 14px 0 4px 0;
  }
  .section-title-md {
    font-size: 1.05rem;
    font-weight: 650;
    color: #F1F5F9;
  }
  .exec-card {
    background: #111827;
    border: 1px solid #1F2937;
    border-left: 4px solid #10B981;
    border-radius: 10px;
    padding: 18px 22px;
    margin: 10px 0 18px 0;
  }
  .exec-card h4 { margin: 0 0 8px 0; color: #F8FAFC; font-size: 1.08rem; display: flex; align-items: center; flex-wrap: wrap; }
  .exec-card p { margin: 0 0 10px 0; color: #CBD5E1; line-height: 1.55; font-size: 0.96rem; }
  .exec-card ul { margin: 6px 0 6px 0; padding-left: 20px; color: #CBD5E1; line-height: 1.6; font-size: 0.93rem; }
  .asset-links-box {
    margin-top: 12px;
    padding-top: 10px;
    border-top: 1px solid #1F2937;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .asset-link-row {
    background: #0B1220;
    border: 1px solid #1E293B;
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 0.86rem;
    color: #CBD5E1;
    line-height: 1.45;
  }
  .asset-link-row a {
    color: #38BDF8;
    text-decoration: none;
    font-weight: 600;
    margin-left: 8px;
    white-space: nowrap;
  }
  .asset-link-row a:hover {
    color: #10B981;
    text-decoration: underline;
  }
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


def info_icon_html(tip: str, align_right: bool = False, open_down: bool = False) -> str:
    safe_tip = html.escape(tip, quote=True)
    classes = ["info-i"]
    if align_right:
        classes.append("info-i-right")
    if open_down:
        classes.append("info-i-down")
    return f'<span class="{" ".join(classes)}" data-tip="{safe_tip}" title="{safe_tip}">i</span>'


def section_title(title: str, help_text: str) -> None:
    st.markdown(
        f'<div class="section-row"><span class="section-title-md">{html.escape(title)}</span>{info_icon_html(help_text)}</div>',
        unsafe_allow_html=True,
    )


def render_asset_reference_html(tickers: list[str], heading: str = "What are these assets? (Click to research)") -> str:
    """Build a compact plain-English explainer + clickable research links for recommended tickers."""
    unique_syms = list(dict.fromkeys(t.strip().upper() for t in tickers if t and t.strip()))
    if not unique_syms:
        return ""
    rows = []
    for sym in unique_syms[:6]:
        links = asset_links(sym)
        desc = html.escape(asset_description(sym))
        name = html.escape(asset_name(sym))
        rows.append(
            f'<div class="asset-link-row">'
            f'<b>{html.escape(sym)}</b> ({name}) — {desc}'
            f' <a href="{links["yahoo"]}" target="_blank" rel="noopener noreferrer">Yahoo Finance ↗</a>'
            f' <a href="{links["google"]}" target="_blank" rel="noopener noreferrer">Google Finance ↗</a>'
            f' <a href="{links["tradingview"]}" target="_blank" rel="noopener noreferrer">TradingView ↗</a>'
            f'</div>'
        )
    return (
        f'<div class="asset-links-box">'
        f'<div style="font-size:0.82rem; font-weight:600; color:#94A3B8;">{html.escape(heading)}</div>'
        + "".join(rows)
        + "</div>"
    )


def column_help_config(columns: list[str]) -> dict[str, st.column_config.Column]:
    """Attach plain-English hover (i) explanations to every table column header."""
    descriptions: dict[str, str] = {
        "Ticker": "Market symbol used on exchanges (e.g., SPY = S&P 500 ETF, AAPL = Apple).",
        "Name": "Full asset or fund name.",
        "What Is It?": "Plain-English summary of what this stock, ETF, or asset actually represents.",
        "Research": "Click to open this asset's official profile, news, holdings, and financials on Yahoo Finance.",
        "Category": "Asset class or market sector (broad index, tech, bonds, gold, crypto).",
        "Latest Bar": "Timestamp of the most recent price bar returned by Yahoo Finance.",
        "Current Price ($)": "Most recent closing/traded price in USD.",
        "Last Move (%)": "Percentage price change during the latest completed bar.",
        "Trend": "Overall direction comparing current price to its 50-day (medium-term) and 200-day (long-term) moving averages.",
        "Risk Level": "Plain-English volatility tier: Low (<15%/yr), Moderate (15–28%/yr), or High (>28%/yr).",
        "Annual Risk (%)": "Annualized 20-day volatility — roughly how wide the price swings over a typical year. Lower = calmer ride.",
        "Daily Swing (%)": "Typical single-day percentage move (+/- 1 standard deviation).",
        "Projected Move (%)": "TimesFM 2.5 middle (median) projected percentage change over your chosen timeframe.",
        "80% Likely Range": "Price band from TimesFM's 10th to 90th percentile — historically captured ~80% of real outcomes.",
        "Reward/Risk Ratio": "Upside (90th pct) divided by downside (10th pct). Above 1.0 means upside range exceeds downside range.",
        "1M Return (%)": "Actual price return over the past ~1 month (21 trading days).",
        "6M Return (%)": "Actual price return over the past ~6 months (126 trading days).",
        "1Y Return (%)": "Actual price return over the past ~1 year (252 trading days).",
        "Pullback (%)": "How far below its 1-year highest price the asset currently sits (0% = at peak).",
        "From Peak": "Plain-English summary of whether the asset is near highs or in a pullback/dip.",
        "Stance": "Combined summary of trend direction, volatility risk, and TimesFM projection (not financial advice).",
        # Scenario & replay columns
        "Historical Period": "Real historical market regime used to replay your exact portfolio allocation.",
        "Starting ($)": "Initial dollar amount at the start of that historical period.",
        "Ending ($)": "What your portfolio would have been worth at the end of that historical period.",
        "Total Return (%)": "Total percentage gain or loss over that historical period.",
        "Worst Temporary Drop (%)": "Deepest peak-to-trough percentage drop you would have experienced during that period.",
        "Scenario": "Custom name you gave this saved scenario.",
        "Allocation": "Normalized percentage weights across the assets in this scenario.",
        "Horizon (d)": "Number of future trading days simulated (~20 days = 1 month, ~60 days = 3 months).",
        "Contributed ($)": "Starting capital plus all scheduled monthly contributions added during the scenario.",
        "Downside 10% ($)": "Pessimistic 1-in-10 ending value — 90% of simulated paths finished above this amount.",
        "Median ($)": "Middle (50th percentile) ending portfolio value across 1,500 simulated paths.",
        "Upside 90% ($)": "Optimistic 9-in-10 ending value — only 10% of simulated paths finished above this amount.",
        "Prob. Profit (%)": "Percentage of the 1,500 simulated paths that ended higher than your total dollars contributed.",
        "1-in-10 Worst Dip (%)": "Severe peak-to-trough drawdown seen in the worst 10% of simulated paths.",
        # Track record / quant columns
        "Direction Hit Rate": "Percentage of days the model correctly predicted whether the asset moved up or down.",
        "80% Range Honesty": "Percentage of real outcomes that actually fell inside TimesFM's predicted 10%–90% range (target: 80%).",
        "TimesFM Return": "Cumulative historical return following the simple TimesFM directional rule (net of fees).",
        "TimesFM Worst Drop": "Deepest peak-to-trough drop experienced by the TimesFM signal strategy.",
        "Buy & Hold Return": "Cumulative return from simply buying and holding the asset over the same 11-year window.",
        "Buy & Hold Worst Drop": "Deepest peak-to-trough crash experienced by simply buying and holding.",
        "ticker": "Asset symbol tested.",
        "model": "Forecasting model compared (TimesFM 2.5 vs. Zero-Return vs. 20-Day Moving Average Drift).",
        "mae": "Mean Absolute Error — average size of daily return forecast mistakes (lower is better).",
        "rmse": "Root Mean Squared Error — penalizes large forecast misses more heavily (lower is better).",
        "directional_accuracy": "Fraction of days where predicted up/down direction matched reality (0.50 = coin flip).",
        "spearman_ic": "Information Coefficient (Spearman rank correlation) between predicted and actual returns (+1 = perfect, 0 = no rank edge).",
        "mean_pinball_loss": "Probabilistic accuracy score across all 9 quantile levels (10%–90%). Lower = better calibrated uncertainty.",
        "quantile_calibration_mae": "Average gap between predicted quantile probability and actual hit rate (0.00 = perfect honesty).",
        "interval_80_coverage": "Actual share of real days landing inside the predicted 10%–90% interval (ideal = 0.80).",
        "cum_return": "Total cumulative strategy return over the backtest period (e.g., 1.60 = +160%).",
        "ann_sharpe": "Annualized Sharpe Ratio — return earned per unit of volatility risk (above 1.0 is strong).",
        "max_drawdown": "Worst peak-to-trough percentage decline during the backtest (e.g., -0.25 = -25%).",
        "bh_cum_return": "Buy & Hold cumulative return over the exact same period for comparison.",
        "bh_ann_sharpe": "Buy & Hold annualized Sharpe ratio over the same period.",
        "bh_max_drawdown": "Buy & Hold worst peak-to-trough crash over the same period.",
    }
    cfg_map: dict[str, st.column_config.Column] = {}
    for col in columns:
        if col == "Research":
            cfg_map[col] = st.column_config.LinkColumn(
                "Research",
                help=descriptions["Research"],
                display_text="Yahoo Finance ↗",
            )
        elif col in descriptions:
            cfg_map[col] = st.column_config.Column(col, help=descriptions[col])
    return cfg_map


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
    now_ny = datetime.now(ZoneInfo("America/New_York"))
    is_weekday = now_ny.weekday() < 5
    minutes = now_ny.hour * 60 + now_ny.minute
    if is_weekday and (9 * 60 + 30) <= minutes < (16 * 60):
        return (f"US Market Open ({now_ny.strftime('%H:%M')} ET)", "pill-green")
    if is_weekday and ((4 * 60) <= minutes < (9 * 60 + 30) or (16 * 60) <= minutes < (20 * 60)):
        return (f"US Extended Hours ({now_ny.strftime('%H:%M')} ET)", "pill-blue")
    return (f"US Market Closed ({now_ny.strftime('%H:%M')} ET) · Crypto 24/7", "pill-amber")


@st.cache_data(ttl=60, show_spinner=False)
def _cached_origin_story_banner() -> dict[str, object] | None:
    try:
        ch = compute_live_challenge_status()
        return {
            "name": ch.config.name,
            "start_date": ch.config.start_date,
            "day": ch.day_number,
            "duration": ch.config.duration_days,
            "initial": ch.config.initial_capital,
            "current": ch.current_equity,
            "pnl": ch.pnl_dollars,
            "ret_pct": ch.return_pct,
            "bm": ch.config.benchmark_ticker,
            "alpha": ch.alpha_vs_benchmark_pct,
        }
    except Exception:
        return None


def render_header() -> bool:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    gpu_text = f"GPU: {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "CPU Mode"
    mkt_text, mkt_cls = us_market_status()
    ap_cfg = load_autopilot_config()
    is_live_acct = ap_cfg.account_mode.upper() == "LIVE"
    acct_pill_text = (
        "LIVE ACCOUNT · ARMED (REAL $)" if (is_live_acct and ap_cfg.live_trading_armed)
        else ("LIVE ACCOUNT · DISARMED (Read-Only)" if is_live_acct else "DEMO ACCOUNT (Paper · Virtual $)")
    )
    acct_pill_style = (
        "border-color: rgba(239,68,68,0.85); color: #FCA5A5; background: #2A0F14;"
        if is_live_acct
        else "border-color: rgba(56,189,248,0.55); color: #38BDF8;"
    )

    gpu_tip = "TimesFM 2.5 runs locally inside Docker on your NVIDIA GPU with zero cloud API fees and full privacy."
    mkt_tip = "Regular US stock trading is 9:30 AM – 4:00 PM New York time (Mon–Fri). Crypto like BTC-USD updates 24/7."
    acct_tip = "Switch between DEMO (Virtual Paper Money) and LIVE (Real Brokerage API) inside the Autopilot tab."

    logo_b64 = ""
    if _SENTINEL_ICON_PATH.exists():
        logo_b64 = base64.b64encode(_SENTINEL_ICON_PATH.read_bytes()).decode("ascii")
    logo_img = (
        f'<img src="data:image/png;base64,{logo_b64}" width="44" height="44" '
        'style="border-radius:10px; border:1px solid rgba(16,185,129,0.4); box-shadow:0 0 14px rgba(16,185,129,0.22); vertical-align:middle; margin-right:12px;" />'
        if logo_b64
        else ""
    )
    st.markdown(
        '<div style="display:flex; align-items:center; margin-bottom:2px;">'
        f'{logo_img}'
        '<div>'
        f'<div style="font-size:1.75rem; font-weight:800; letter-spacing:-0.02em; color:#F8FAFC; line-height:1.15;">Sentinel AI '
        f'<span style="font-size:0.92rem; font-weight:500; color:#94A3B8; margin-left:6px;">Market Intelligence</span>'
        f'{info_icon_html("Hover over any (i) icon across Sentinel AI for a plain-English explanation of what each metric, chart, or control does.", open_down=True)}</div>'
        '<div style="font-size:0.86rem; color:#94A3B8; margin-top:2px;">Autonomous probabilistic investing, plain-English risk guardrails, and live parallel challenges powered by Google TimesFM 2.5.</div>'
        '</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="status-pill-bar">
          <span class="pill" style="{acct_pill_style}">● {acct_pill_text}{info_icon_html(acct_tip, align_right=False, open_down=True)}</span>
          <span class="pill pill-green">● {gpu_text}{info_icon_html(gpu_tip, align_right=False, open_down=True)}</span>
          <span class="pill {mkt_cls}">● {mkt_text}{info_icon_html(mkt_tip, align_right=False, open_down=True)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if is_live_acct:
        arm_msg = (
            f"**ARMED** (Cap: `${ap_cfg.max_live_order_dollars:,.0f}`/order · `${ap_cfg.max_live_daily_dollars:,.0f}`/day · 1-Click Co-Pilot Approval Required)"
            if ap_cfg.live_trading_armed
            else "**DISARMED (Read-Only Safe Mode)** — go to **Autopilot** to arm or switch back to DEMO."
        )
        st.error(f"🔴 **LIVE REAL-MONEY ACCOUNT SELECTED** — Status: {arm_msg}")

    story = _cached_origin_story_banner()
    if story is not None:
        pnl_v = float(story["pnl"])
        ret_v = float(story["ret_pct"])
        alpha_v = float(story["alpha"])
        border_col = "#10B981" if pnl_v >= 0 else "#EF4444"
        pnl_sign = "+" if pnl_v >= 0 else "-"
        tot_word = "up" if pnl_v >= 0 else "down"
        alpha_txt = (
            f"ahead of {story['bm']} by +{alpha_v:.2f}%"
            if alpha_v >= 0
            else f"behind {story['bm']} by {alpha_v:.2f}%"
        )
        banner_html = (
            f'<div style="background:#0F172A; border:1px solid #1E293B; border-left:4px solid {border_col}; '
            f'border-radius:10px; padding:10px 14px; margin:6px 0 10px 0; color:#E2E8F0; font-size:0.93rem;">'
            f'<b>📖 The Story So Far (Day {story["day"]} of {story["duration"]}):</b> '
            f'Started on <b>{story["start_date"]}</b> with <b>${float(story["initial"]):,.0f}</b> &rarr; '
            f'now worth <b>${float(story["current"]):,.2f}</b> '
            f'(<span style="color:{border_col}; font-weight:700;">{tot_word} {pnl_sign}${abs(pnl_v):,.2f} ({ret_v:+.2f}%)</span> · '
            f'<b>{alpha_txt}</b>).'
            f'</div>'
        )
        st.markdown(banner_html, unsafe_allow_html=True)

    bar1, bar2 = st.columns([3.8, 1.2])
    with bar1:
        st.markdown(
            '<div class="guide-box"><b>Research Notice:</b> '
            'Forecasts are probabilistic price ranges generated by <code>google/timesfm-2.5-200m-pytorch</code> strictly from historical market behavior — educational research only, not financial advice.'
            f'{info_icon_html("TimesFM only sees historical price sequences; it cannot know breaking news, earnings surprises, or macro policy changes ahead of time.", align_right=True, open_down=True)}</div>',
            unsafe_allow_html=True,
        )
    with bar2:
        prepost = st.toggle(
            "Include Pre/Post-Market",
            value=False,
            help="When enabled, intraday charts include pre-market (4:00–9:30 AM ET) and after-hours (4:00–8:00 PM ET) US quotes from Yahoo Finance.",
        )
    return prepost


# =============================================================================
# TAB 1: ASK & QUERY (DIRECT ANSWERS + UNIVERSAL SCREENER)
# =============================================================================
def render_ask_and_query_tab(prepost: bool) -> None:
    st.subheader(
        "Ask a Direct Market Question",
        help="Type any plain-English question about stocks, ETFs, crypto, comparisons, risk, dollar projections, or TimesFM's accuracy. The engine fetches live Yahoo Finance data and runs GPU forecasts to answer directly.",
    )
    st.caption(
        "Click any starter question or write your own — include ticker names (e.g. Apple, NVDA, SPY, Gold, Bitcoin), timeframes (1 week, 3 months), or dollar amounts ($10,000)."
    )

    starter_questions = [
        ("Compare SPY vs QQQ vs AAPL for 3 months", "Side-by-side live comparison of trend, volatility, and 3-month TimesFM projections."),
        ("What is the safest option right now?", "Ranks all tracked markets from calmest (lowest volatility) to bumpiest."),
        ("Should I look at NVDA short-term or long-term?", "Compares 1-week short-term vs. 3-month long-term outlook, trend alignment, and risk for NVDA."),
        ("What happens if I invest $10,000 in SPY for 3 months?", "Translates TimesFM's probabilistic forecast into expected, downside, and upside dollar values."),
        ("Which assets are in a dip right now?", "Finds assets trading furthest below their 1-year peak along with trend and rebound ranges."),
        ("How accurate is TimesFM on past data?", "Pulls real 11-year zero-lookahead validation results from your local walk-forward backtest."),
    ]

    if "active_question" not in st.session_state:
        st.session_state["active_question"] = starter_questions[0][0]

    chip_cols = st.columns(3)
    for i, (q_text, q_help) in enumerate(starter_questions):
        if chip_cols[i % 3].button(q_text, use_container_width=True, help=q_help, key=f"chip_{i}"):
            st.session_state["active_question"] = q_text

    q_col, btn_col = st.columns([4.5, 1.0])
    with q_col:
        user_q = st.text_input(
            "Ask a question about any market, stock, comparison, or dollar amount",
            value=st.session_state["active_question"],
            placeholder="e.g. Compare MSFT vs GOOGL for 1 month, or What if I invest $25,000 in QQQ?",
            help="Supports company names (Apple, Nvidia, Gold, Bonds, Bitcoin) or any Yahoo Finance ticker (AMD, JPM, VOO, SAP.DE), horizons (today, 1 week, 1 month, 3 months, 6 months), and dollar amounts ($5k, $10,000).",
        )
    with btn_col:
        st.write("")
        st.write("")
        ask_clicked = st.button(
            "Get Direct Answer",
            type="primary",
            use_container_width=True,
            help="Fetch fresh live market bars and run TimesFM 2.5 on your GPU to answer this question.",
        )

    if ask_clicked:
        st.session_state["active_question"] = user_q

    query_to_run = st.session_state["active_question"].strip()
    if query_to_run:
        with st.spinner("Analyzing live market data & running TimesFM 2.5 on GPU..."):
            forecaster = get_cached_timesfm(max_context=512, max_horizon=128, infer_is_positive=False)
            ans = answer_market_question(query_to_run, forecaster, prepost=prepost)

        if ask_clicked:
            ExperimentsLog().log_experiment(
                exp_type="Market Q&A",
                title=query_to_run[:90],
                tickers=ans.recommended_tickers or [],
                headline=ans.headline,
                key_metric="Direct TimesFM Answer",
                inputs={"question": query_to_run, "prepost": prepost},
                details={"headline": ans.headline, "answer": ans.direct_answer, "bullets": ans.bullet_points},
            )

        def _md_bold(s: str) -> str:
            parts = s.split("**")
            return "".join(f"<b>{p}</b>" if idx % 2 == 1 else p for idx, p in enumerate(parts))

        bullets_html = "".join(f"<li>{_md_bold(b)}</li>" for b in ans.bullet_points)
        links_html = render_asset_reference_html(ans.recommended_tickers or [], heading="About the featured assets (click to research further)")
        answer_tip = "This direct answer is computed live from real Yahoo Finance prices and Google TimesFM 2.5 probabilistic forecasts — no hardcoded or simulated numbers."
        st.markdown(
            f"""
            <div class="exec-card">
              <h4>{html.escape(ans.headline)}{info_icon_html(answer_tip)}</h4>
              <p>{_md_bold(ans.direct_answer)}</p>
              <ul>{bullets_html}</ul>
              {links_html}
              <div class="exec-caveat">Note: {html.escape(ans.caveat)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if ans.focus_ohlcv is not None and ans.focus_point is not None and ans.focus_quantiles is not None and ans.focus_ticker:
            section_title(
                f"{ans.focus_ticker} Forecast Chart",
                "White line = real price history. Blue/amber dotted lines = 50-day & 200-day trend averages. Green dashed line = TimesFM middle projection; shaded bands = 60% and 80% expected price ranges.",
            )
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
            section_title(
                "Risk vs. Projected Return Map",
                "Assets further LEFT are calmer and steadier; assets further RIGHT swing more sharply. Assets higher UP have a higher TimesFM projected move over this timeframe.",
            )
            st.plotly_chart(
                risk_reward_scatter_chart(ans.scatter_df, ans.horizon_label),
                use_container_width=True,
            )

        if ans.table is not None and not ans.table.empty:
            section_title(
                "Supporting Data Table",
                "Hover over any column header's (i) icon to see what that metric means. Click any column header to sort.",
            )
            st.dataframe(
                ans.table,
                use_container_width=True,
                hide_index=True,
                column_config=column_help_config(list(ans.table.columns)),
            )

    # --- Universal Screener ("Query Everything") ---
    st.divider()
    st.subheader(
        "Universal Market Screener (Query & Filter Everything)",
        help="Scan multiple market categories plus any custom tickers in one GPU batch, then filter by trend direction, volatility risk, minimum projected move, or pullbacks.",
    )

    full_dir = get_full_asset_directory()
    all_categories = sorted({v["category"] for v in full_dir.values()})
    f1, f2, f3, f4 = st.columns([1.6, 1.5, 1.3, 1.3])
    with f1:
        sel_cats = st.multiselect(
            "Asset Categories",
            all_categories,
            default=all_categories[:3],
            key="scr_cats",
            help="Choose from 60+ built-in assets across US indexes, Tech & AI, US Sectors, Blue-Chip Dividends, Europe/International, Bonds & Cash, Commodities, Crypto, plus your custom assets.",
        )
        extra_syms = st.text_input(
            "Add Custom Tickers (comma-separated)",
            value="",
            placeholder="e.g. AMD, JPM, VOO, SAP.DE",
            key="scr_extra",
            help="Add any valid Yahoo Finance ticker symbol (US stocks, ETFs, international stocks like ASML.AS, or crypto like ETH-USD).",
        )
    with f2:
        scr_horizon_name = st.selectbox(
            "Forecast Horizon",
            list(HORIZON_PRESETS.keys()),
            index=2,
            key="scr_horizon",
            help="How far ahead TimesFM should project: intraday (~3 hrs), short-term (1 week), medium-term (1 month), or long-term (3–6 months).",
        )
        trend_filter = st.multiselect(
            "Filter by Trend",
            ["Strong Uptrend", "Mild Uptrend", "Sideways / Choppy", "Downtrend"],
            default=["Strong Uptrend", "Mild Uptrend", "Sideways / Choppy", "Downtrend"],
            key="scr_trend",
            help="Keep only assets matching these trend directions (based on 50-day and 200-day moving averages).",
        )
    with f3:
        risk_filter = st.multiselect(
            "Filter by Risk Level",
            ["Low Volatility", "Moderate Volatility", "High Volatility"],
            default=["Low Volatility", "Moderate Volatility", "High Volatility"],
            key="scr_risk",
            help="Filter by how bumpy the ride is: Low (<15%/yr vol), Moderate (15–28%/yr), High (>28%/yr).",
        )
        min_proj = st.slider(
            "Min Projected Move (%)",
            -10.0,
            10.0,
            -10.0,
            step=0.5,
            key="scr_min_proj",
            help="Hide assets whose TimesFM middle projected move is below this percentage.",
        )
    with f4:
        max_pullback_only = st.checkbox(
            "Only Show Pullbacks (>3% off high)",
            value=False,
            key="scr_dip_only",
            help="Useful for 'buy the dip' research: only display assets currently trading at least 3% below their 1-year peak.",
        )
        sort_by = st.selectbox(
            "Sort Results By",
            ["Projected Move (%)", "Annual Risk (%)", "6M Return (%)", "Reward/Risk Ratio", "Pullback (%)"],
            index=0,
            key="scr_sort",
            help="Choose how to rank the filtered table (e.g., highest projected return, calmest risk, or deepest pullback).",
        )

    if st.button(
        "Run Screener Query on GPU",
        type="primary",
        key="run_screener_btn",
        help="Fetch live market data for all selected categories + custom tickers and forecast them together in a single GPU batch.",
    ):
        chosen = [sym for sym, info in full_dir.items() if info["category"] in sel_cats]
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
                "Ticker", "Name", "What Is It?", "Research", "Category", "Latest Bar", "Current Price ($)",
                "Trend", "Risk Level", "Annual Risk (%)", "Projected Move (%)",
                "80% Likely Range", "Reward/Risk Ratio", "6M Return (%)", "From Peak", "Stance",
            ]
            st.dataframe(
                filtered[cols],
                use_container_width=True,
                hide_index=True,
                column_config=column_help_config(cols),
            )
            st.download_button(
                "Download Screener Results (CSV)",
                data=filtered[cols].to_csv(index=False).encode("utf-8"),
                file_name="timesfm_screener_results.csv",
                mime="text/csv",
                help="Save this filtered table as a spreadsheet-ready CSV file.",
            )
        if errs:
            st.warning("Skipped: " + "; ".join(errs))


# =============================================================================
# TAB 2: MARKET OVERVIEW
# =============================================================================
def render_market_overview_tab(prepost: bool) -> None:
    st.subheader(
        "Live Market Pulse & Opportunity Map",
        help="A live bird's-eye view of major indexes, tech leaders, gold, bonds, and crypto so you can compare trend direction, risk, and TimesFM's expected ranges at a glance.",
    )

    c1, c2, c3 = st.columns([2.0, 2.5, 1.0])
    with c1:
        preset_name = st.selectbox(
            "Investment Timeframe",
            list(HORIZON_PRESETS.keys()),
            index=1,
            key="ov_horizon",
            help="Switch between intraday (~3 hours), short-term (1 week), medium-term (1 month), or long-term (3–6 months).",
        )
    with c2:
        watchlist_str = st.text_input(
            "Tracked Market Basket (edit or add any symbol)",
            value=", ".join(DEFAULT_UNIVERSE),
            key="ov_watchlist",
            help="Comma-separated list of Yahoo Finance tickers to scan together on your GPU.",
        )
    with c3:
        refresh_opt = st.selectbox(
            "Auto-Refresh",
            ["Off", "30s", "60s", "300s"],
            index=0,
            key="ov_refresh",
            help="Automatically re-fetch live market bars and re-run TimesFM at this interval without reloading the whole page.",
        )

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
            if st.button("Refresh Now", use_container_width=True, key="ov_refresh_btn", help="Pull fresh live market bars from Yahoo Finance immediately."):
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
        k1.metric(
            "Market Breadth",
            f"{n_up} / {len(scan_df)} Uptrends",
            f"Avg Risk: {scan_df['Annual Risk (%)'].mean():.1f}%/yr",
            help="How many assets in your basket are currently in an uptrend (price above its 200-day average). Higher breadth signals healthier overall market momentum.",
        )
        k2.metric(
            f"Top Projection ({preset['short_label']})",
            f"{best_proj['Ticker']} ({best_proj['Projected Move (%)']:+.2f}%)",
            str(best_proj["80% Likely Range"]),
            help="The asset with the highest TimesFM median projected percentage move over your chosen horizon, along with its 80% likely price range.",
        )
        k3.metric(
            "Strongest 6M Trend",
            f"{strongest_6m['Ticker']} ({strongest_6m['6M Return (%)']:+.1f}%)",
            str(strongest_6m["Trend"]),
            help="The asset with the strongest actual price gain over the past 6 months.",
        )
        k4.metric(
            "Calmest Ride",
            f"{calmest['Ticker']} ({calmest['Annual Risk (%)']:.1f}%/yr)",
            f"Live scan {elapsed_ms:.0f} ms",
            help="The asset with the lowest recent annualized volatility — smoothest day-to-day price behavior.",
        )

        section_title(
            "Risk vs. Projected Return Map",
            "Compare every asset visually: LEFT = calmer/steadier, RIGHT = more volatile/bumpy; UP = stronger TimesFM projected return, DOWN = weaker projection. Hover over any dot for full details.",
        )
        st.plotly_chart(risk_reward_scatter_chart(scan_df, str(preset["short_label"])), use_container_width=True)

        section_title(
            "Side-by-Side Market Comparison Table",
            "Hover over any column header's (i) icon to see its definition, or click a column header to sort.",
        )
        cols = [
            "Ticker", "Name", "What Is It?", "Research", "Latest Bar", "Current Price ($)", "Last Move (%)",
            "Trend", "Risk Level", "Projected Move (%)", "80% Likely Range",
            "1M Return (%)", "6M Return (%)", "From Peak", "Stance",
        ]
        st.dataframe(
            scan_df[cols].sort_values("Projected Move (%)", ascending=False),
            use_container_width=True,
            hide_index=True,
            column_config=column_help_config(cols),
        )

        if skipped:
            st.warning("Skipped: " + "; ".join(skipped))

    _overview_block()


# =============================================================================
# TAB 3: STOCK / ETF DEEP DIVE
# =============================================================================
def render_deep_dive_tab(prepost: bool) -> None:
    st.subheader(
        "Single-Asset Deep Dive & Behavior Analysis",
        help="Inspect any individual stock, ETF, or cryptocurrency in full detail: trend structure, TimesFM future price cone, volatility/dip history, and a historical dollar investment check.",
    )

    full_dir = get_full_asset_directory()
    all_syms = list(full_dir.keys())

    c1, c2, c3, c4, c5 = st.columns([1.8, 1.0, 1.8, 1.0, 0.9])
    with c1:
        dd_selected = st.selectbox(
            f"Select Asset ({len(all_syms)} in library)",
            options=all_syms,
            index=0,
            format_func=lambda s: f"{s} — {full_dir[s]['name']} ({full_dir[s]['category']})",
            key="dd_asset_select",
            help="Choose from all 61+ built-in global stocks, ETFs, sectors, bonds, commodities, crypto, and any custom assets you saved.",
        )
    with c2:
        dd_custom = st.text_input(
            "Or Custom Ticker",
            value="",
            placeholder="e.g. RACE",
            key="dd_ticker",
            help="Optional: type any other Yahoo Finance ticker symbol (overrides the dropdown).",
        ).strip().upper()
    ticker = dd_custom or dd_selected
    with c3:
        preset_name = st.selectbox(
            "Forecast Horizon",
            list(HORIZON_PRESETS.keys()),
            index=2,
            key="dd_horizon",
            help="Choose how far into the future TimesFM should project prices and uncertainty bands.",
        )
    with c4:
        st.write("")
        st.write("")
        show_trends = st.checkbox(
            "50d & 200d Avg",
            value=True,
            key="dd_trends",
            help="Overlays the 50-day (medium-term) and 200-day (long-term) moving average lines. Price above both typically indicates a healthy uptrend.",
        )
    with c5:
        refresh_opt = st.selectbox(
            "Auto-Refresh",
            ["Off", "30s", "60s", "300s"],
            index=0,
            key="dd_refresh",
            help="Automatically refresh live quotes and re-forecast on your GPU at this interval.",
        )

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

            brief_tip = "Plain-English synthesis combining moving-average trend structure, 20-day realized volatility, distance from 1-year highs, and TimesFM 2.5's probabilistic forecast."
            dd_links_html = render_asset_reference_html([ticker], heading="What is this asset? (External research links)")
            st.markdown(
                f"""
                <div class="exec-card" style="border-left-color:{beh['risk_color']};">
                  <h4>{html.escape(asset_name(ticker))} ({html.escape(ticker)}) · {html.escape(stance)}{info_icon_html(brief_tip)}
                      <span style="color:#94A3B8; font-weight:400; font-size:0.85rem; margin-left:8px;">(Latest bar: {latest_bar} · GPU {gpu_ms:.0f} ms)</span></h4>
                  <ul>
                    <li><b>Trend Structure:</b> <b>{beh['trend']}</b> — {beh['trend_detail']}
                        (1M: <b>{beh['ret_1m']:+.1f}%</b> · 6M: <b>{beh['ret_6m']:+.1f}%</b> · 1Y: <b>{beh['ret_1y']:+.1f}%</b>).</li>
                    <li><b>Market Behavior:</b> <b>{beh['risk_label']}</b> ({beh['ann_vol']:.1f}%/yr). Typical daily move is
                        <b>±{beh['daily_swing_pct']:.2f}%</b> (~<b>±${beh['daily_swing_dollars']:.2f}/day</b>). {beh['vol_regime_note']} Currently <b>{beh['dip_text']}</b>.</li>
                    <li><b>TimesFM Projection ({preset['short_label']}):</b> Middle estimate <b>${end_mid:,.2f} ({proj_pct:+.2f}%)</b>;
                        80% expected range <b>${end_lo:,.2f} ({lo_pct:+.1f}%)</b> to <b>${end_hi:,.2f} ({hi_pct:+.1f}%)</b>.</li>
                  </ul>
                  {dd_links_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                "Current Price",
                f"${last_p:,.2f}",
                f"{beh['last_bar_pct']:+.2f}% latest bar",
                help="Latest price fetched from Yahoo Finance and percentage change over the most recent bar.",
            )
            m2.metric(
                f"Projected ({preset['short_label']})",
                f"${end_mid:,.2f}",
                f"{proj_pct:+.2f}%",
                help="TimesFM 2.5's middle (median) projected price at the end of your selected timeframe.",
            )
            m3.metric(
                "80% Expected Range",
                f"${end_lo:,.2f} – ${end_hi:,.2f}",
                f"{lo_pct:+.1f}% to {hi_pct:+.1f}%",
                help="10th-to-90th percentile price envelope. On 11 years of past data, ~80% of actual outcomes landed inside this range.",
            )
            m4.metric(
                "Volatility Profile",
                str(beh["risk_label"]),
                f"±{beh['daily_swing_pct']:.2f}% / day",
                help="Measures how bumpy daily price swings have been over the last 20 trading days.",
            )

            section_title(
                "Price Trend & TimesFM Future Cone",
                "Zoom or drag on the chart to inspect any period. The shaded green cone shows where TimesFM expects the price to travel — inner band = 60% likely range, outer band = 80% likely range.",
            )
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
            section_title(
                "Market Behavior Diagnostics (Volatility & Pullbacks)",
                "Left chart shows whether swings are currently calm or stormy compared to history. Right chart shows how deeply this asset has dipped below its highs and how fast it typically recovers.",
            )
            st.plotly_chart(behavior_volatility_and_dip_chart(daily_df, ticker), use_container_width=True)

            section_title(
                "Historical Dollar Reality Check",
                "See what a real dollar investment in this asset would have grown to over the last 1, 3, or 5 years — and the worst temporary dollar loss you would have had to endure.",
            )
            w1, w2 = st.columns([1.2, 1.2])
            with w1:
                invest_amt = st.number_input(
                    "Starting Amount ($)",
                    500,
                    1_000_000,
                    10_000,
                    step=1_000,
                    key="dd_invest",
                    help="Hypothetical dollar amount invested at the start of the selected lookback period.",
                )
            with w2:
                years_back = st.radio(
                    "Lookback Period (Years)",
                    [1, 3, 5],
                    index=2,
                    horizontal=True,
                    key="dd_years",
                    help="How many years ago the hypothetical investment was made.",
                )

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
                p1.metric(
                    f"Value After {years_back}Y",
                    f"${final_val:,.0f}",
                    f"{profit:+,.0f} ({(profit/invest_amt)*100:+.1f}%)",
                    help="Ending portfolio value today assuming buy-and-hold with dividends/splits adjusted.",
                )
                p2.metric(
                    "Worst Temporary Drop (%)",
                    f"{worst_dip_pct:.1f}%",
                    "Peak-to-trough drawdown",
                    help="Largest percentage drop from any previous peak during this lookback window.",
                )
                p3.metric(
                    "Worst Temporary Drop ($)",
                    f"-${abs(worst_dip_dollars):,.0f}",
                    "Max unrealized dip",
                    help="Largest dollar drop from peak value you would have experienced on paper before recovery.",
                )
                st.plotly_chart(dollar_growth_chart(daily_df, ticker, float(invest_amt), years=int(years_back)), use_container_width=True)
        except Exception as exc:
            st.error(f"Could not analyze {ticker}: {exc}")

    _deep_dive_block()


# =============================================================================
# TAB 4: SCENARIO STUDIO (CREATE, STRESS-TEST & COMPARE SCENARIOS)
# =============================================================================
def render_scenario_studio_tab() -> None:
    st.subheader(
        "Portfolio & Market Scenario Studio",
        help="Build custom multi-asset portfolios, apply bull/bear/crash stress assumptions, simulate 1,500 correlated TimesFM-calibrated future paths, and save multiple scenarios to compare side by side.",
    )

    saved_disk = load_persisted_state()
    if "saved_scenarios" not in st.session_state:
        st.session_state["saved_scenarios"] = saved_disk.get("saved_scenarios", [])
    if "last_scenario_result" not in st.session_state and "last_scenario_result" in saved_disk:
        st.session_state["last_scenario_result"] = saved_disk["last_scenario_result"]
    if "sc_portfolio_preset" not in st.session_state:
        st.session_state["sc_portfolio_preset"] = {"SPY": 60, "QQQ": 20, "GLD": 20}
    if "sc_stress_params" not in st.session_state:
        st.session_state["sc_stress_params"] = {"drift": 0.0, "vol": 1.0, "shock": 0.0, "name": "Base Case (TimesFM)"}

    section_title(
        "1. Quick Portfolio & Market Stress Templates",
        "Click any portfolio template to pre-fill asset weights, and click any market stress preset to test calm bull markets, corrections, or sudden crashes.",
    )
    p_cols = st.columns(4)
    if p_cols[0].button("Balanced 60/40 (SPY · TLT)", use_container_width=True, help="Classic balanced allocation: 60% S&P 500 stocks, 40% long-term US Treasury bonds."):
        st.session_state["sc_portfolio_preset"] = {"SPY": 60, "TLT": 40}
        st.rerun()
    if p_cols[1].button("All-Weather (SPY · TLT · GLD)", use_container_width=True, help="Diversified defensive mix: 50% stocks, 30% bonds, 20% gold hedge."):
        st.session_state["sc_portfolio_preset"] = {"SPY": 50, "TLT": 30, "GLD": 20}
        st.rerun()
    if p_cols[2].button("Growth Tech (QQQ · MSFT · NVDA)", use_container_width=True, help="Higher-return, higher-volatility tech focus: 50% Nasdaq 100, 25% Microsoft, 25% Nvidia."):
        st.session_state["sc_portfolio_preset"] = {"QQQ": 50, "MSFT": 25, "NVDA": 25}
        st.rerun()
    if p_cols[3].button("Core Index (100% SPY)", use_container_width=True, help="Pure US broad market benchmark: 100% S&P 500 ETF."):
        st.session_state["sc_portfolio_preset"] = {"SPY": 100}
        st.rerun()

    s_cols = st.columns(5)
    if s_cols[0].button("Base Case (Pure TimesFM)", use_container_width=True, help="No artificial shocks — uses TimesFM 2.5's raw forecast drift and calibrated volatility."):
        st.session_state["sc_stress_params"] = {"drift": 0.0, "vol": 1.0, "shock": 0.0, "name": "Base Case (TimesFM)"}
        st.rerun()
    if s_cols[1].button("Bull Tailwind (+10% / Calm)", use_container_width=True, help="Simulates a supportive market environment: +10% annualized drift boost and slightly calmer swings (0.85x vol)."):
        st.session_state["sc_stress_params"] = {"drift": 10.0, "vol": 0.85, "shock": 0.0, "name": "Bull Market Tailwind"}
        st.rerun()
    if s_cols[2].button("Correction (-10% / 1.5x Vol)", use_container_width=True, help="Simulates a standard 10% market pullback on day 1 with elevated volatility (1.5x) and -5% drift headwind."):
        st.session_state["sc_stress_params"] = {"drift": -5.0, "vol": 1.5, "shock": -10.0, "name": "10% Market Correction"}
        st.rerun()
    if s_cols[3].button("Crash Shock (-25% / 2.5x Vol)", use_container_width=True, help="Severe crisis stress test (like March 2020): immediate -25% shock with 2.5x turbulence."):
        st.session_state["sc_stress_params"] = {"drift": -10.0, "vol": 2.5, "shock": -25.0, "name": "Severe Crash Stress Test"}
        st.rerun()
    if s_cols[4].button("High-Vol Chop (0% / 1.8x Vol)", use_container_width=True, help="Sideways whipsaw market: zero extra drift but 1.8x larger daily swings."):
        st.session_state["sc_stress_params"] = {"drift": 0.0, "vol": 1.8, "shock": 0.0, "name": "High-Volatility Chop"}
        st.rerun()

    section_title(
        "2. Configure Portfolio Allocation & Stress Parameters",
        "Customize which assets you hold, how much money you invest (including optional monthly additions), and any custom market shock or stop-loss rule.",
    )
    left, right = st.columns([1.15, 1.15])
    sp = st.session_state["sc_stress_params"]

    with left:
        scenario_name = st.text_input(
            "Scenario Label",
            value=str(sp["name"]),
            help="Give this scenario a memorable name so you can compare it against other saved scenarios below.",
        )
        full_dir = get_full_asset_directory()
        all_known = list(full_dir.keys())
        default_tickers = list(st.session_state["sc_portfolio_preset"].keys())
        chosen_assets = st.multiselect(
            f"Select Portfolio Assets ({len(all_known)} available in library)",
            options=all_known,
            default=[t for t in default_tickers if t in all_known] or ["SPY"],
            format_func=lambda s: f"{s} — {full_dir[s]['name']} ({full_dir[s]['category']})",
            help="Choose from 60+ global stocks, ETFs, sectors, bonds, commodities, crypto, and any custom assets you search & add below.",
        )

        # Live Global Symbol Search (by company name, ETF, sector, or keyword)
        with st.expander("Search & Add Any Global Stock, ETF, Bond, or Crypto (by name or keyword)"):
            sq1, sq2 = st.columns([3.2, 1.0])
            with sq1:
                search_q = st.text_input(
                    "Search by company name, ETF, sector, or country",
                    value="",
                    placeholder="e.g. Ferrari, Semiconductor, Japan, Ethereum, Coca-Cola, Vanguard",
                    key="sc_global_search",
                    help="Queries Yahoo Finance live across all global exchanges so you do not need to memorize ticker symbols.",
                )
            with sq2:
                st.write("")
                st.write("")
                do_search = st.button("Search Global", use_container_width=True, key="sc_global_search_btn")

            if do_search and search_q.strip():
                st.session_state["sc_search_results"] = search_yahoo_symbols(search_q, max_results=8)

            results = st.session_state.get("sc_search_results", [])
            if results:
                for item in results:
                    r_col1, r_col2 = st.columns([3.4, 1.1])
                    r_col1.markdown(
                        f"**{item['symbol']}** — {item['name']} · `{item['type']}` ({item['exchange']})"
                    )
                    if r_col2.button(
                        "+ Add to Library",
                        key=f"add_sym_{item['symbol']}",
                        use_container_width=True,
                        help=f"Save {item['symbol']} permanently to your asset library and include it in your portfolio.",
                    ):
                        save_custom_asset(item["symbol"], item["name"], category="My Custom Assets")
                        preset_copy = dict(st.session_state["sc_portfolio_preset"])
                        preset_copy[item["symbol"]] = preset_copy.get(item["symbol"], 20)
                        st.session_state["sc_portfolio_preset"] = preset_copy
                        st.rerun()

        custom_asset = st.text_input(
            "Or paste any ticker directly (comma-separated, optional)",
            value="",
            placeholder="e.g. RACE, SOXX, ETH-USD",
            help="Quickly include one or more exact Yahoo Finance ticker symbols directly in this simulation.",
        ).strip().upper()
        for tok in custom_asset.split(","):
            t = tok.strip()
            if t and t not in chosen_assets:
                chosen_assets.append(t)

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
                        help=f"Percentage allocation for {sym}. Weights are automatically normalized to 100%.",
                    )
                )

        c_cap1, c_cap2, c_cap3 = st.columns(3)
        with c_cap1:
            starting_capital = st.number_input(
                "Starting Capital ($)",
                500,
                5_000_000,
                10_000,
                step=1_000,
                help="Initial dollar amount invested on day 0.",
            )
        with c_cap2:
            monthly_dca = st.number_input(
                "Monthly Add / DCA ($)",
                0,
                100_000,
                0,
                step=250,
                help="Optional dollar-cost averaging amount added every ~21 trading days (once per month).",
            )
        with c_cap3:
            horizon_map = {"1 Week (5d)": 5, "1 Month (20d)": 20, "3 Months (60d)": 60, "6 Months (120d)": 120}
            h_choice = st.selectbox(
                "Scenario Horizon",
                list(horizon_map.keys()),
                index=2,
                help="How far forward to simulate your portfolio.",
            )
            horizon_days = horizon_map[h_choice]

    with right:
        annual_drift_shift = st.slider(
            "Macro Drift Shift (Annualized %)",
            min_value=-30.0,
            max_value=30.0,
            value=float(sp["drift"]),
            step=1.0,
            help="Adds a bull tailwind (+%) or recession drag (-%) on top of TimesFM's baseline daily return projection.",
        )
        vol_mult = st.slider(
            "Volatility / Risk Multiplier",
            min_value=0.5,
            max_value=3.0,
            value=float(sp["vol"]),
            step=0.1,
            help="1.0x uses TimesFM's calibrated volatility. Raise to 1.5x–2.5x to test how your portfolio holds up in stormy markets.",
        )
        immediate_shock = st.slider(
            "Immediate Day-1 Shock (%)",
            min_value=-30.0,
            max_value=15.0,
            value=float(sp["shock"]),
            step=1.0,
            help="Simulates a sudden opening gap drop (e.g., -20% surprise crash) or surge on Day 1.",
        )
        use_stoploss = st.checkbox(
            "Apply Portfolio Stop-Loss Guardrail",
            value=False,
            help="If enabled, any simulated path that drops below this drawdown threshold automatically exits to cash (0% return) for the rest of the horizon.",
        )
        stop_loss_val = (
            st.slider(
                "Stop-Loss Threshold (%)",
                5.0,
                30.0,
                10.0,
                step=1.0,
                help="Maximum peak-to-trough drop allowed before switching to cash.",
            )
            if use_stoploss
            else None
        )

    b1, b2, b3 = st.columns([1.6, 1.6, 1.0])
    run_sc = b1.button(
        "Simulate Scenario on GPU",
        type="primary",
        use_container_width=True,
        help="Run TimesFM 2.5 on your GPU and generate 1,500 correlated portfolio trajectories.",
    )
    save_sc = b2.button(
        "Simulate & Save to Comparison",
        use_container_width=True,
        help="Run this scenario and add it to the Saved Scenario Comparison board below so you can compare multiple portfolios or stress tests side by side.",
    )
    if b3.button("Clear Saved", use_container_width=True, help="Remove all saved scenarios from the comparison board."):
        st.session_state["saved_scenarios"] = []
        st.session_state.pop("last_scenario_result", None)
        delete_persisted_keys(["saved_scenarios", "last_scenario_result"])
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
                existing = [s for s in st.session_state["saved_scenarios"] if s.name != res.name]
                existing.append(res)
                st.session_state["saved_scenarios"] = existing
                save_persisted_values({"saved_scenarios": existing, "last_scenario_result": res})
            else:
                save_persisted_values({"last_scenario_result": res})

            ExperimentsLog().log_experiment(
                exp_type="Scenario Studio",
                title=res.name,
                budget=res.starting_capital,
                horizon=f"{res.horizon_days} trading days",
                tickers=list(res.weights.keys()),
                headline=(
                    f"Median ${res.expected_final:,.0f} (80% range ${res.downside_10_final:,.0f}–${res.upside_90_final:,.0f}), "
                    f"Prob. Profit {res.prob_profit:.0f}%, 1-in-10 Dip {res.worst_10_drawdown_pct:.1f}%"
                ),
                key_metric=f"Median ${res.expected_final:,.0f} · Prob {res.prob_profit:.0f}%",
                inputs={
                    "starting_capital": res.starting_capital,
                    "monthly_dca": float(monthly_dca),
                    "horizon_days": res.horizon_days,
                    "weights": {k: f"{v*100:.1f}%" for k, v in res.weights.items()},
                    "drift_shift_pct": annual_drift_shift,
                    "vol_multiplier": vol_mult,
                    "immediate_shock_pct": immediate_shock,
                    "stop_loss_pct": stop_loss_val,
                },
                details={
                    "total_contributed": round(res.total_contributed, 2),
                    "expected_final": round(res.expected_final, 2),
                    "downside_10_final": round(res.downside_10_final, 2),
                    "upside_90_final": round(res.upside_90_final, 2),
                    "prob_profit_pct": round(res.prob_profit, 1),
                    "worst_10_drawdown_pct": round(res.worst_10_drawdown_pct, 1),
                },
            )

    if "last_scenario_result" in st.session_state:
        res: PortfolioScenarioResult = st.session_state["last_scenario_result"]
        ohlcv_map = st.session_state.get("last_scenario_ohlcv", {})

        alloc_summary = " · ".join(f"{k} {v*100:.0f}%" for k, v in res.weights.items())
        net_med = res.expected_final - res.total_contributed
        net_lo = res.downside_10_final - res.total_contributed
        net_hi = res.upside_90_final - res.total_contributed

        sc_tip = "Based on 1,500 correlated Monte Carlo paths whose daily drift and volatility come from TimesFM 2.5's live forecast plus your custom stress sliders."
        sc_links_html = render_asset_reference_html(list(res.weights.keys()), heading="Assets in this portfolio (click to research)")
        st.markdown(
            f"""
            <div class="exec-card">
              <h4>Scenario Result: {html.escape(res.name)}{info_icon_html(sc_tip)}
                  <span style="color:#94A3B8; font-weight:400; font-size:0.86rem; margin-left:8px;">({alloc_summary} · {res.horizon_days} trading days)</span></h4>
              <p>Starting with <b>${res.starting_capital:,.0f}</b> (total contributed: <b>${res.total_contributed:,.0f}</b>),
                 the median projected value is <b>${res.expected_final:,.0f} ({net_med:+,.0f})</b>, with a
                 <b>{res.prob_profit:.0f}%</b> modeled probability of finishing above your total contributions.
                 In a bad 1-in-10 scenario, value finishes near <b>${res.downside_10_final:,.0f} ({net_lo:+,.0f})</b>;
                 in a strong 9-in-10 scenario, it reaches <b>${res.upside_90_final:,.0f} ({net_hi:+,.0f})</b>.</p>
              {sc_links_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric(
            "Median Projected Value",
            f"${res.expected_final:,.0f}",
            f"{(net_med/res.total_contributed)*100:+.1f}%",
            help="Middle (50th percentile) ending dollar value across all 1,500 simulated paths.",
        )
        k2.metric(
            "Downside Case (10th pct)",
            f"${res.downside_10_final:,.0f}",
            f"{net_lo:+,.0f}",
            help="Bad-luck 1-in-10 ending value — 90% of simulated outcomes ended higher than this.",
        )
        k3.metric(
            "Upside Case (90th pct)",
            f"${res.upside_90_final:,.0f}",
            f"{net_hi:+,.0f}",
            help="Strong-market 9-in-10 ending value — top 10% of simulated outcomes exceeded this.",
        )
        k4.metric(
            "Probability of Profit",
            f"{res.prob_profit:.1f}%",
            "Above total contributed",
            help="Share of the 1,500 simulated scenarios that finished with more money than you put in.",
        )
        k5.metric(
            "Typical / Severe Dip",
            f"{res.median_max_drawdown_pct:.1f}%",
            f"1-in-10 worst dip: {res.worst_10_drawdown_pct:.1f}%",
            help="Median peak-to-trough drop during the scenario, plus the harsher 1-in-10 worst drawdown.",
        )

        section_title(
            "Projected Portfolio Outcome Cone",
            "Green line = median path. Inner blue band = middle 50% of outcomes (25th–75th pct). Outer band = 80% of outcomes (10th–90th pct). Dashed gray line = total dollars you contributed.",
        )
        st.plotly_chart(scenario_fan_chart(res), use_container_width=True)

        if ohlcv_map:
            replay_df = historical_crisis_replay(res.weights, ohlcv_map, starting_capital=res.starting_capital)
            if not replay_df.empty:
                section_title(
                    "Historical Stress Replay (Real Past Markets)",
                    "Shows how your exact portfolio weights would have actually performed during real past episodes like the 2022 bear market and the 2023–2024 rally.",
                )
                st.dataframe(
                    replay_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config=column_help_config(list(replay_df.columns)),
                )

    saved: list[PortfolioScenarioResult] = st.session_state["saved_scenarios"]
    if len(saved) >= 1:
        st.divider()
        section_title(
            f"Saved Scenario Comparison ({len(saved)} saved)",
            "Compare multiple portfolios or stress tests directly on the same chart. Error bars on the right show each scenario's 10th-to-90th percentile outcome range.",
        )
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
        comp_df = pd.DataFrame(comp_rows)
        st.dataframe(
            comp_df,
            use_container_width=True,
            hide_index=True,
            column_config=column_help_config(list(comp_df.columns)),
        )


# =============================================================================
# TAB 5: MODEL TRACK RECORD & QUANT LAB
# =============================================================================
def render_track_record_tab() -> None:
    st.subheader(
        "Model Track Record (11-Year Zero-Lookahead Validation)",
        help="Audits how accurately TimesFM 2.5 performed on 11 years of real historical data (2016–2026) under strict walk-forward rules where the model never sees future prices.",
    )

    runs = list_saved_runs()
    if runs:
        run_names = [r.name for r in runs]
        selected_name = st.selectbox(
            "Saved Historical Validation Run",
            run_names,
            index=0,
            help="Select any previously completed walk-forward backtest saved in your local outputs/ folder.",
        )
        run_dir = OUTPUTS_ROOT / selected_name

        @st.cache_data(show_spinner=False)
        def _load_preds(path_str: str) -> pd.DataFrame:
            return pd.read_parquet(path_str)

        preds = _load_preds(str(run_dir / "predictions.parquet"))

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            sel_ticker = st.selectbox("Asset", list(preds["ticker"].unique()), index=0, help="Choose which tested ticker to inspect.")
        with c2:
            invest_dollars = st.number_input("Test Capital ($)", 1_000, 1_000_000, 10_000, step=1_000, help="Starting dollar amount used to visualize historical strategy growth.")
        with c3:
            style_label = st.selectbox(
                "Strategy Rule",
                ["Invest when forecast > 0, Cash otherwise", "Long when > 0, Short when < 0"],
                index=0,
                help="Long/Flat stays in cash when the model predicts negative returns. Long/Short actively bets on drops as well.",
            )
        with c4:
            cost_bps = st.slider(
                "Trading Cost (bps)",
                0.0,
                25.0,
                5.0,
                step=1.0,
                help="Simulated brokerage/slippage fee per trade in basis points (10 bps = 0.10%). Re-calculates instantly.",
            )

        strat_mode = "long_flat" if style_label.startswith("Invest") else "long_short"
        strat_cfg = StrategyConfig(mode=strat_mode, signal_threshold=0.0, transaction_cost_bps=cost_bps)
        overall_df, regime_df = summarize_results(preds, strat_cfg)

        tfm_row = overall_df[(overall_df["ticker"] == sel_ticker) & (overall_df["model"] == "timesfm_2p5")]
        if not tfm_row.empty:
            r = tfm_row.iloc[0]
            tfm_final = invest_dollars * (1.0 + float(r["cum_return"]))
            bh_final = invest_dollars * (1.0 + float(r["bh_cum_return"]))
            tfm_preds = preds[(preds["ticker"] == sel_ticker) & (preds["model"] == "timesfm_2p5")]
            vt_res = run_vol_targeted_backtest(tfm_preds, strat_cfg, target_annual_vol=0.14)
            vt_final = invest_dollars * (1.0 + float(vt_res.metrics["cum_return"]))
            rep_tip = "Strict walk-forward test: on every date t, TimesFM only saw past prices up to date t before predicting t+1..t+5."
            st.markdown(
                f"""
                <div class="exec-card">
                  <h4>Validation Report Card: {sel_ticker} (2016–2026){info_icon_html(rep_tip)}</h4>
                  <ul>
                    <li><b>Daily Direction Accuracy:</b> <b>{r['directional_accuracy']*100:.1f}%</b> (guessing next-day up/down direction).</li>
                    <li><b>Range Honesty (Key Strength):</b> TimesFM's 80% uncertainty band actually contained reality <b>{r['interval_80_coverage']*100:.1f}%</b> of the time.</li>
                    <li><b>${invest_dollars:,.0f} Historical Comparison:</b>
                        Simple TimesFM signal ended at <b>${tfm_final:,.0f}</b> (Sharpe <b>{r['ann_sharpe']:.2f}</b>, worst drop <b>{r['max_drawdown']*100:.1f}%</b>);
                        <b>Volatility-Targeted TimesFM</b> (using its calibrated 80% bands for sizing) ended at <b>${vt_final:,.0f}</b>
                        (Sharpe <b>{vt_res.metrics['ann_sharpe']:.2f}</b>, worst drop <b>{vt_res.metrics['max_drawdown']*100:.1f}%</b>);
                        Buy & Hold ended at <b>${bh_final:,.0f}</b> (Sharpe <b>{r['bh_ann_sharpe']:.2f}</b>, worst drop <b>{r['bh_max_drawdown']*100:.1f}%</b>).</li>
                  </ul>
                  <div class="exec-caveat">Why this matters: Volatility-targeted sizing leverages TimesFM's proven uncertainty calibration to slash crash drawdowns while improving risk-adjusted returns.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        section_title(
            "11-Year Dollar Growth & Drawdown Comparison",
            "Top chart compares what $10,000 grew to under TimesFM, simple baselines, and Buy & Hold (after trading fees). Bottom chart shows temporary crash drops from each peak.",
        )
        st.plotly_chart(
            equity_and_drawdown_chart(preds, sel_ticker, strat_cfg, starting_dollars=float(invest_dollars)),
            use_container_width=True,
        )

        col_a, col_b = st.columns(2)
        with col_a:
            section_title(
                "Forecast Range Honesty (Calibration)",
                "The closer a model's curve hugs the dashed diagonal line, the more trustworthy its upside/downside probability bands are.",
            )
            st.plotly_chart(quantile_calibration_chart(overall_df, sel_ticker), use_container_width=True)
        with col_b:
            if not regime_df.empty:
                section_title(
                    "Performance Across Market Eras",
                    "Compares risk-adjusted score (Sharpe ratio) across calm bull markets, the 2020 COVID shock, the 2022 bear market, and the 2023–2026 AI cycle.",
                )
                st.plotly_chart(
                    regime_comparison_chart(regime_df, "ann_sharpe", "Risk-Adjusted Score (Sharpe) by Market Era"),
                    use_container_width=True,
                )

        with st.expander("Advanced Quant Metrics Table (MAE, RMSE, Spearman IC, Pinball Loss)"):
            st.dataframe(
                overall_df,
                use_container_width=True,
                hide_index=True,
                column_config=column_help_config(list(overall_df.columns)),
            )

        render_significance_section(preds, section_title)

    get_fm = lambda: get_cached_timesfm(max_context=512, max_horizon=128, infer_is_positive=False)
    render_portfolio_benchmark_section(get_fm, section_title)
    render_live_prediction_ledger_section(get_fm, section_title)

    with st.expander("Run a New Walk-Forward Historical Backtest on Custom Tickers"):
        base_cfg: AppConfig = load_config(DEFAULT_CONFIG_PATH)
        r1, r2, r3 = st.columns(3)
        with r1:
            tickers_str = st.text_input("Tickers", value="SPY, QQQ, AAPL", key="bt_tickers", help="Comma-separated list of tickers to validate historically.")
            start_date = st.text_input("Start Date", value="2018-01-01", key="bt_start", help="Historical start date (YYYY-MM-DD).")
        with r2:
            target_type = st.selectbox("Target", ["log_return", "close", "realized_vol"], index=0, key="bt_target", help="log_return = daily percentage returns (recommended); close = raw price; realized_vol = 20-day volatility.")
            horizon = st.slider("Horizon (days)", 1, 20, 5, key="bt_h", help="How many trading days ahead each walk-forward step predicts.")
        with r3:
            step_size = st.slider("Step Size (days)", 1, 20, 5, key="bt_step", help="How many days to advance between consecutive walk-forward origins (5 = weekly non-overlapping steps).")
            cost_bps_run = st.number_input("Trading Fee (bps)", 0.0, 50.0, 5.0, key="bt_cost", help="Simulated trading cost in basis points (5 bps = 0.05%).")

        if st.button("Start Live Backtest on GPU", type="primary", help="Run a strict zero-lookahead walk-forward benchmark on your GPU and save results to outputs/."):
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


NAV_TABS: list[str] = [
    "Investment Planner",
    "My Experiments",
    "Autopilot",
    "Ask & Query",
    "Market Overview",
    "Stock / ETF Deep Dive",
    "Scenario Studio",
    "Trade Desk & Paper",
    "Options Lab",
    "Futures Desk",
    "Model Track Record",
]


def main() -> None:
    prepost = render_header()

    # Resolve active tab from URL query param (?tab=...) -> persisted disk state -> default
    saved_ui = load_persisted_state()
    qp_tab = st.query_params.get("tab")
    if isinstance(qp_tab, list):
        qp_tab = qp_tab[0] if qp_tab else None
    default_tab = (
        qp_tab
        if qp_tab in NAV_TABS
        else (saved_ui.get("active_tab") if saved_ui.get("active_tab") in NAV_TABS else NAV_TABS[0])
    )
    if "active_nav_tab" not in st.session_state or st.session_state["active_nav_tab"] not in NAV_TABS:
        st.session_state["active_nav_tab"] = default_tab

    picked = st.segmented_control(
        "Navigation",
        options=NAV_TABS,
        default=st.session_state["active_nav_tab"],
        label_visibility="collapsed",
        key="nav_segmented_ctrl",
    )
    active_tab = picked if picked in NAV_TABS else st.session_state["active_nav_tab"]
    if active_tab != st.session_state["active_nav_tab"] or st.query_params.get("tab") != active_tab:
        st.session_state["active_nav_tab"] = active_tab
        st.query_params["tab"] = active_tab
        save_persisted_values({"active_tab": active_tab})

    st.divider()
    get_fm = lambda: get_cached_timesfm(max_context=512, max_horizon=128, infer_is_positive=False)

    if active_tab == "Investment Planner":
        render_investment_planner_tab(
            get_forecaster_fn=get_fm,
            section_title_fn=section_title,
            info_icon_fn=info_icon_html,
            column_help_fn=column_help_config,
        )
    elif active_tab == "My Experiments":
        render_experiments_tab(
            section_title_fn=section_title,
            info_icon_fn=info_icon_html,
            column_help_fn=column_help_config,
            get_forecaster_fn=get_fm,
        )
    elif active_tab == "Autopilot":
        render_autopilot_tab(
            get_forecaster_fn=get_fm,
            section_title_fn=section_title,
            info_icon_fn=info_icon_html,
            column_help_fn=column_help_config,
        )
    elif active_tab == "Ask & Query":
        render_ask_and_query_tab(prepost)
    elif active_tab == "Market Overview":
        render_market_overview_tab(prepost)
    elif active_tab == "Stock / ETF Deep Dive":
        render_deep_dive_tab(prepost)
    elif active_tab == "Scenario Studio":
        render_scenario_studio_tab()
    elif active_tab == "Trade Desk & Paper":
        render_trade_desk_tab(
            get_forecaster_fn=get_fm,
            section_title_fn=section_title,
            info_icon_fn=info_icon_html,
            column_help_fn=column_help_config,
        )
    elif active_tab == "Options Lab":
        render_options_tab(
            get_forecaster_fn=get_fm,
            section_title_fn=section_title,
            info_icon_fn=info_icon_html,
            asset_ref_html_fn=render_asset_reference_html,
        )
    elif active_tab == "Futures Desk":
        render_futures_tab(
            get_forecaster_fn=get_fm,
            section_title_fn=section_title,
            info_icon_fn=info_icon_html,
            column_help_fn=column_help_config,
        )
    elif active_tab == "Model Track Record":
        render_track_record_tab()


if __name__ == "__main__":
    main()
