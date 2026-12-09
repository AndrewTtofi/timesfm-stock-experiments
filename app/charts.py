from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from app.analytics import PortfolioScenarioResult, compute_implied_price_cone
from src.backtest.strategy import run_signal_backtest
from src.config import StrategyConfig
from src.models.base import QUANTILE_LEVELS

BG_PAPER = "#0B0F17"
BG_PLOT = "#0F1521"
GRID_COLOR = "rgba(148, 163, 184, 0.12)"
TEXT_PRIMARY = "#E2E8F0"
TEXT_MUTED = "#94A3B8"

MODEL_COLORS: dict[str, str] = {
    "timesfm_2p5": "#10B981",
    "timesfm_3p0": "#38BDF8",
    "zero_return": "#64748B",
    "random_walk": "#64748B",
    "ma_drift_20d": "#F59E0B",
    "buy_and_hold": "#E2E8F0",
}

SCENARIO_PALETTE = ["#10B981", "#38BDF8", "#F59E0B", "#A78BFA", "#F43F5E", "#2DD4BF"]


def _base_layout(fig: go.Figure, title: str, height: int = 420) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=BG_PAPER,
        plot_bgcolor=BG_PLOT,
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", color=TEXT_PRIMARY, size=12),
        title=dict(text=title, font=dict(size=15, color=TEXT_PRIMARY), x=0.01, xanchor="left"),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color=TEXT_MUTED),
        ),
        margin=dict(l=52, r=24, t=68, b=44),
        height=height,
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    return fig


def _color_for(model_name: str, fallback_idx: int = 0) -> str:
    if model_name in MODEL_COLORS:
        return MODEL_COLORS[model_name]
    return SCENARIO_PALETTE[fallback_idx % len(SCENARIO_PALETTE)]


def _future_timestamps(last_ts: pd.Timestamp, horizon: int, interval: str) -> pd.DatetimeIndex:
    if interval == "1d":
        return pd.bdate_range(start=last_ts + pd.offsets.BDay(1), periods=horizon)
    delta_map = {
        "1m": pd.Timedelta(minutes=1),
        "2m": pd.Timedelta(minutes=2),
        "5m": pd.Timedelta(minutes=5),
        "15m": pd.Timedelta(minutes=15),
        "30m": pd.Timedelta(minutes=30),
        "1h": pd.Timedelta(hours=1),
    }
    step = delta_map.get(interval, pd.Timedelta(days=1))
    return pd.date_range(start=last_ts + step, periods=horizon, freq=step)


def risk_reward_scatter_chart(scan_df: pd.DataFrame, horizon_label: str) -> go.Figure:
    """Visual market map: Risk / Volatility (X) vs. Projected Move (Y)."""
    trend_colors = {
        "Strong Uptrend": "#10B981",
        "Mild Uptrend": "#38BDF8",
        "Sideways / Choppy": "#F59E0B",
        "Downtrend": "#F43F5E",
    }
    fig = go.Figure()
    for trend, grp in scan_df.groupby("Trend", sort=False):
        fig.add_trace(
            go.Scatter(
                x=grp["Annual Risk (%)"],
                y=grp["Projected Move (%)"],
                mode="markers+text",
                text=grp["Ticker"],
                textposition="top center",
                textfont=dict(size=12, color=TEXT_PRIMARY),
                marker=dict(
                    size=16,
                    color=trend_colors.get(str(trend), "#94A3B8"),
                    line=dict(width=1.5, color=BG_PAPER),
                ),
                name=str(trend),
                customdata=np.stack(
                    [
                        grp["Name"],
                        grp["Current Price ($)"],
                        grp["6M Return (%)"],
                        grp["Expected Low ($)"],
                        grp["Expected High ($)"],
                    ],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{text}</b> · %{customdata[0]}<br>"
                    "Current Price: $%{customdata[1]:,.2f}<br>"
                    f"TimesFM Projection ({horizon_label}): %{{y:+.2f}}%<br>"
                    "80% Expected Range: $%{customdata[3]:,.2f} – $%{customdata[4]:,.2f}<br>"
                    "6-Month Trend: %{customdata[2]:+.1f}%<br>"
                    "Annualized Volatility: %{x:.1f}%"
                    "<extra></extra>"
                ),
            )
        )
    fig.add_hline(y=0.0, line_width=1, line_dash="dash", line_color="#475569")
    _base_layout(fig, f"Risk vs. Projected Return Map ({horizon_label})", height=430)
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title_text="Annualized Volatility % (Left = Calmer · Right = More Volatile)")
    fig.update_yaxes(title_text=f"TimesFM Projected Move ({horizon_label}, %)")
    return fig


def plain_price_trend_forecast_chart(
    ohlcv: pd.DataFrame,
    point_log_ret: np.ndarray,
    quantiles_log_ret: np.ndarray,
    ticker: str,
    interval: str,
    history_bars: int = 180,
    show_trend_lines: bool = True,
) -> go.Figure:
    """Institutional price + moving average trend lines + TimesFM forecast cone."""
    df = ohlcv.copy()
    close = df["close"].astype(float)
    ma50 = close.rolling(50).mean()
    ma200 = close.rolling(200).mean()

    hist = df.tail(history_bars)
    ma50_tail = ma50.tail(history_bars)
    ma200_tail = ma200.tail(history_bars)

    last_ts = pd.Timestamp(hist.index[-1])
    last_price = float(hist["close"].iloc[-1])
    fut_idx = _future_timestamps(last_ts, len(point_log_ret), interval)
    cone = compute_implied_price_cone(last_price, point_log_ret, quantiles_log_ret)
    x_fc = [last_ts, *fut_idx]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x_fc, y=[last_price, *cone["hi90"]], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(
        go.Scatter(
            x=x_fc,
            y=[last_price, *cone["lo10"]],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(16, 185, 129, 0.13)",
            name="80% Expected Range (10th–90th pct)",
            hovertemplate="Date: %{x}<br>Lower 10% Bound: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(go.Scatter(x=x_fc, y=[last_price, *cone["hi80"]], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(
        go.Scatter(
            x=x_fc,
            y=[last_price, *cone["lo20"]],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(16, 185, 129, 0.26)",
            name="60% Core Range (20th–80th pct)",
            hovertemplate="Date: %{x}<br>Lower 20% Bound: $%{y:,.2f}<extra></extra>",
        )
    )

    if show_trend_lines and interval == "1d":
        if ma50_tail.notna().sum() > 5:
            fig.add_trace(
                go.Scatter(
                    x=hist.index,
                    y=ma50_tail,
                    mode="lines",
                    line=dict(color="#38BDF8", width=1.4, dash="dot"),
                    name="50-Day Average (Medium-Term)",
                    hovertemplate="50-Day Avg: $%{y:,.2f}<extra></extra>",
                )
            )
        if ma200_tail.notna().sum() > 5:
            fig.add_trace(
                go.Scatter(
                    x=hist.index,
                    y=ma200_tail,
                    mode="lines",
                    line=dict(color="#F59E0B", width=1.6, dash="dot"),
                    name="200-Day Average (Long-Term)",
                    hovertemplate="200-Day Avg: $%{y:,.2f}<extra></extra>",
                )
            )

    fig.add_trace(
        go.Scatter(
            x=hist.index,
            y=hist["close"],
            mode="lines",
            line=dict(color="#F8FAFC", width=2.1),
            name=f"{ticker} Actual Price",
            hovertemplate="Date: %{x}<br>Price: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_fc,
            y=[last_price, *cone["mid"]],
            mode="lines+markers",
            line=dict(color="#10B981", width=2.6, dash="dash"),
            marker=dict(size=4.5),
            name="TimesFM Projected Path",
            hovertemplate="Forecast: %{x}<br>Projected: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_vline(x=last_ts, line_width=1.2, line_dash="dot", line_color="#64748B")
    fig.add_annotation(
        x=last_ts,
        y=1.0,
        yref="paper",
        text=" LATEST BAR ",
        showarrow=False,
        font=dict(size=10, color=TEXT_PRIMARY),
        bgcolor="#1E293B",
    )

    _base_layout(fig, f"{ticker} — Historical Trend & TimesFM Forecast Range", height=450)
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="Price ($)")
    return fig


def behavior_volatility_and_dip_chart(ohlcv: pd.DataFrame, ticker: str, lookback_days: int = 500) -> go.Figure:
    """Two-panel market behavior chart: Rolling Volatility + Drawdown From Peak."""
    df = ohlcv.tail(lookback_days).copy()
    close = df["close"].astype(float)
    log_ret = np.log(close / close.shift(1))
    rolling_vol = log_ret.rolling(20).std() * np.sqrt(252) * 100.0
    peak = close.cummax()
    pullback = ((close - peak) / peak) * 100.0

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Market Bumpiness (20-Day Annualized Volatility %)",
            "Pullbacks & Recovery History (% Below Peak)",
        ),
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=rolling_vol,
            mode="lines",
            fill="tozeroy",
            fillcolor="rgba(245, 158, 11, 0.16)",
            line=dict(color="#F59E0B", width=1.9),
            hovertemplate="Date: %{x}<br>Volatility: %{y:.1f}%/yr<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=pullback,
            mode="lines",
            fill="tozeroy",
            fillcolor="rgba(244, 63, 94, 0.18)",
            line=dict(color="#F43F5E", width=1.9),
            hovertemplate="Date: %{x}<br>Below Peak: %{y:.1f}%<extra></extra>",
        ),
        row=1,
        col=2,
    )
    _base_layout(fig, f"{ticker} — Volatility & Drawdown Behavior", height=320)
    fig.update_layout(showlegend=False)
    fig.update_yaxes(title_text="Annualized Vol %", row=1, col=1)
    fig.update_yaxes(title_text="Drop From Peak %", row=1, col=2)
    return fig


def dollar_growth_chart(ohlcv: pd.DataFrame, ticker: str, investment_dollars: float, years: int = 5) -> go.Figure:
    cutoff = ohlcv.index[-1] - pd.Timedelta(days=int(years * 365.25))
    sub = ohlcv[ohlcv.index >= cutoff]
    if sub.empty:
        sub = ohlcv
    close = sub["close"].astype(float)
    value = investment_dollars * (close / close.iloc[0])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sub.index,
            y=value,
            mode="lines",
            fill="tozeroy",
            fillcolor="rgba(16, 185, 129, 0.14)",
            line=dict(color="#10B981", width=2.2),
            name=f"{ticker} Value",
            hovertemplate="Date: %{x}<br>Portfolio Value: $%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_hline(
        y=investment_dollars,
        line_width=1,
        line_dash="dash",
        line_color="#64748B",
        annotation_text=f"Starting ${investment_dollars:,.0f}",
    )
    _base_layout(fig, f"Historical Growth of ${investment_dollars:,.0f} in {ticker} ({years}-Year Lookback)", height=320)
    fig.update_yaxes(title_text="Portfolio Value ($)")
    return fig


def scenario_fan_chart(result: PortfolioScenarioResult) -> go.Figure:
    """Probabilistic dollar outcome cone for a custom portfolio scenario."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=result.dates, y=result.p90_path, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(
        go.Scatter(
            x=result.dates,
            y=result.p10_path,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(56, 189, 248, 0.14)",
            name="10th–90th Percentile Range (80% of outcomes)",
            hovertemplate="Date: %{x}<br>Downside 10%: $%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(go.Scatter(x=result.dates, y=result.p75_path, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(
        go.Scatter(
            x=result.dates,
            y=result.p25_path,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(56, 189, 248, 0.28)",
            name="25th–75th Core Range (50% of outcomes)",
            hovertemplate="Date: %{x}<br>25th Pct: $%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=result.dates,
            y=result.p50_path,
            mode="lines",
            line=dict(color="#10B981", width=2.8),
            name="Median Projected Value",
            hovertemplate="Date: %{x}<br>Median: $%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_hline(
        y=result.total_contributed,
        line_width=1.2,
        line_dash="dash",
        line_color="#94A3B8",
        annotation_text=f"Total Contributed (${result.total_contributed:,.0f})",
    )
    _base_layout(fig, f"Scenario Projection: {result.name} ({result.horizon_days} Trading Days)", height=430)
    fig.update_xaxes(title_text="Projected Date")
    fig.update_yaxes(title_text="Portfolio Value ($)")
    return fig


def compare_scenarios_chart(scenarios: list[PortfolioScenarioResult]) -> go.Figure:
    """Compare median paths and downside/upside ranges across saved scenarios."""
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.58, 0.42],
        subplot_titles=("Median Trajectory Comparison ($)", "Ending Value Range: Downside · Median · Upside ($)"),
    )
    for idx, sc in enumerate(scenarios):
        color = SCENARIO_PALETTE[idx % len(SCENARIO_PALETTE)]
        fig.add_trace(
            go.Scatter(
                x=sc.dates,
                y=sc.p50_path,
                mode="lines",
                line=dict(color=color, width=2.4),
                name=sc.name,
                hovertemplate=f"<b>{sc.name}</b><br>Date: %{{x}}<br>Median: $%{{y:,.0f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Bar(
                x=[sc.name],
                y=[sc.expected_final],
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=[max(sc.upside_90_final - sc.expected_final, 0.0)],
                    arrayminus=[max(sc.expected_final - sc.downside_10_final, 0.0)],
                    color="#E2E8F0",
                    thickness=2,
                ),
                marker_color=color,
                showlegend=False,
                hovertemplate=(
                    f"<b>{sc.name}</b><br>"
                    f"Upside (90%): ${sc.upside_90_final:,.0f}<br>"
                    f"Median: ${sc.expected_final:,.0f}<br>"
                    f"Downside (10%): ${sc.downside_10_final:,.0f}<extra></extra>"
                ),
            ),
            row=1,
            col=2,
        )

    _base_layout(fig, "Saved Scenarios — Side-by-Side Comparison", height=400)
    fig.update_yaxes(title_text="Portfolio Value ($)", row=1, col=1)
    fig.update_yaxes(title_text="Ending Value ($)", row=1, col=2)
    return fig


def equity_and_drawdown_chart(
    predictions: pd.DataFrame,
    ticker: str,
    strategy_cfg: StrategyConfig,
    starting_dollars: float = 10_000.0,
) -> go.Figure:
    """Dual-panel historical dollar growth & drawdown chart for walk-forward validation."""
    sub = predictions[predictions["ticker"] == ticker]
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.68, 0.32],
        subplot_titles=(
            f"{ticker} — Value of ${starting_dollars:,.0f} Invested (Net of {strategy_cfg.transaction_cost_bps:.0f} bps Fee)",
            "Temporary Drop From Peak (%)",
        ),
    )
    label_map = {
        "timesfm_2p5": "TimesFM 2.5 Signal",
        "zero_return": "Cash Benchmark (0%)",
        "ma_drift_20d": "20-Day Trend Baseline",
    }
    bh_added = False
    for idx, (model_name, grp) in enumerate(sub.groupby("model", sort=False)):
        bt = run_signal_backtest(grp, strategy_cfg)
        dates = pd.to_datetime(bt.daily["target_date"])
        color = _color_for(str(model_name), idx)
        pretty = label_map.get(str(model_name), str(model_name))

        if not bh_added:
            bh_eq = bt.daily["bh_equity"] * starting_dollars
            bh_peak = np.maximum.accumulate(np.maximum(bh_eq, 1e-12))
            bh_dd = ((bh_eq - bh_peak) / bh_peak) * 100.0
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=bh_eq,
                    mode="lines",
                    line=dict(color="#E2E8F0", width=1.7, dash="dot"),
                    name=f"Buy & Hold (${bh_eq.iloc[-1]:,.0f})",
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(x=dates, y=bh_dd, mode="lines", line=dict(color="#E2E8F0", width=1.1, dash="dot"), showlegend=False),
                row=2,
                col=1,
            )
            bh_added = True

        strat_val = bt.daily["equity"] * starting_dollars
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=strat_val,
                mode="lines",
                line=dict(color=color, width=2.2),
                name=f"{pretty} (${strat_val.iloc[-1]:,.0f})",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=dates, y=bt.daily["drawdown"] * 100.0, mode="lines", line=dict(color=color, width=1.4), showlegend=False),
            row=2,
            col=1,
        )

    _base_layout(fig, f"{ticker} — 11-Year Walk-Forward Validation", height=520)
    fig.update_yaxes(title_text="Portfolio Value ($)", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown %", row=2, col=1)
    return fig


def quantile_calibration_chart(overall_summary: pd.DataFrame, ticker: str) -> go.Figure:
    sub = overall_summary[overall_summary["ticker"] == ticker]
    taus = list(QUANTILE_LEVELS)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#64748B", dash="dash", width=1.4), name="Perfect Calibration")
    )
    for idx, (_, row) in enumerate(sub.iterrows()):
        emp = [float(row[f"cov_q{int(round(t * 100)):02d}"]) for t in taus]
        model_name = str(row["model"])
        fig.add_trace(
            go.Scatter(
                x=taus,
                y=emp,
                mode="lines+markers",
                line=dict(color=_color_for(model_name, idx), width=2.2),
                marker=dict(size=7),
                name=f"{model_name} (80% Range Hit: {row['interval_80_coverage']:.1%})",
            )
        )
    _base_layout(fig, f"{ticker} — Forecast Range Honesty (Quantile Calibration)", height=380)
    fig.update_xaxes(title_text="Predicted Probability Level", range=[0, 1])
    fig.update_yaxes(title_text="Observed Reality Frequency", range=[0, 1])
    return fig


def regime_comparison_chart(regime_summary: pd.DataFrame, metric_col: str, title: str) -> go.Figure:
    regime_labels = {
        "pre_covid_bull": "2016–2019 Steady Bull",
        "covid_shock_and_rebound": "2020–2021 COVID Shock",
        "rate_hike_bear_2022": "2022 Rate-Hike Bear",
        "ai_cycle_2023_plus": "2023–2026 AI Cycle",
    }
    agg = regime_summary.groupby(["regime", "model"], sort=False)[metric_col].mean().reset_index()
    agg["regime_label"] = agg["regime"].map(lambda r: regime_labels.get(str(r), str(r)))
    fig = go.Figure()
    for idx, (model_name, grp) in enumerate(agg.groupby("model", sort=False)):
        fig.add_trace(
            go.Bar(x=grp["regime_label"], y=grp[metric_col], name=str(model_name), marker_color=_color_for(str(model_name), idx))
        )
    _base_layout(fig, title, height=380)
    fig.update_layout(barmode="group", hovermode="x")
    fig.update_xaxes(title_text="Historical Market Regime")
    fig.update_yaxes(title_text=metric_col)
    return fig
