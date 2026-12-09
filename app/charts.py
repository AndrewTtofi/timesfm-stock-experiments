from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.backtest.strategy import run_signal_backtest
from src.config import StrategyConfig
from src.models.base import QUANTILE_LEVELS

MODEL_COLORS: dict[str, str] = {
    "timesfm_2p5": "#00D4AA",
    "timesfm_3p0": "#38BDF8",
    "zero_return": "#94A3B8",
    "random_walk": "#94A3B8",
    "ma_drift_20d": "#F59E0B",
    "buy_and_hold": "#E2E8F0",
}


def _color_for(model_name: str, fallback_idx: int = 0) -> str:
    palette = ["#00D4AA", "#F59E0B", "#38BDF8", "#A78BFA", "#FB7185"]
    if model_name in MODEL_COLORS:
        return MODEL_COLORS[model_name]
    return palette[fallback_idx % len(palette)]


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


def compute_implied_price_cone(
    last_price: float,
    point_log_ret: np.ndarray,
    quantiles_log_ret: np.ndarray,
) -> dict[str, np.ndarray]:
    """Convert TimesFM log-return forecasts into intuitive dollar price paths & ranges."""
    q10 = quantiles_log_ret[:, 0]
    q20 = quantiles_log_ret[:, 1]
    q50 = quantiles_log_ret[:, 4]
    q80 = quantiles_log_ret[:, 7]
    q90 = quantiles_log_ret[:, 8]

    cum_point = np.cumsum(point_log_ret)
    up90 = np.sqrt(np.cumsum(np.maximum(q90 - q50, 0.0) ** 2))
    dn10 = np.sqrt(np.cumsum(np.maximum(q50 - q10, 0.0) ** 2))
    up80 = np.sqrt(np.cumsum(np.maximum(q80 - q50, 0.0) ** 2))
    dn20 = np.sqrt(np.cumsum(np.maximum(q50 - q20, 0.0) ** 2))

    return {
        "mid": last_price * np.exp(cum_point),
        "hi90": last_price * np.exp(cum_point + up90),
        "lo10": last_price * np.exp(cum_point - dn10),
        "hi80": last_price * np.exp(cum_point + up80),
        "lo20": last_price * np.exp(cum_point - dn20),
    }


def risk_reward_scatter_chart(scan_df: pd.DataFrame, horizon_label: str) -> go.Figure:
    """Visual map: X = Risk/Bumpiness (Annualized Volatility %), Y = Projected Move (%)."""
    trend_colors = {
        "Strong Uptrend": "#00D4AA",
        "Mild Uptrend": "#38BDF8",
        "Sideways / Choppy": "#F59E0B",
        "Downtrend": "#FB7185",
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
                textfont=dict(size=12, color="#E6EDF3"),
                marker=dict(
                    size=16,
                    color=trend_colors.get(str(trend), "#94A3B8"),
                    line=dict(width=1.5, color="#0E1117"),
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
                    "<b>%{text}</b> (%{customdata[0]})<br>"
                    "Price: $%{customdata[1]:,.2f}<br>"
                    f"Projected ({horizon_label}): %{{y:+.2f}}%<br>"
                    "80% Range: $%{customdata[3]:,.2f} – $%{customdata[4]:,.2f}<br>"
                    "6M Trend: %{customdata[2]:+.1f}%<br>"
                    "Risk / Bumpiness: %{x:.1f}%/yr"
                    "<extra></extra>"
                ),
            )
        )

    fig.add_hline(y=0.0, line_width=1, line_dash="dash", line_color="#64748B")
    fig.update_layout(
        template="plotly_dark",
        title=f"Market Map: Risk vs. Projected Move ({horizon_label})",
        xaxis_title="How Bumpy Is the Ride? (Annualized Volatility % — Left is Calmer)",
        yaxis_title=f"TimesFM Projected Move ({horizon_label}, %)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=50, r=30, t=65, b=50),
        height=430,
    )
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
    """Easy-to-read price history + 50/200 trend lines + TimesFM future cone."""
    df = ohlcv.copy()
    close = df["close"].astype(float)
    ma50 = close.rolling(50).mean()
    ma200 = close.rolling(200).mean()

    hist = df.tail(history_bars)
    ma50_tail = ma50.tail(history_bars)
    ma200_tail = ma200.tail(history_bars)

    last_ts = hist.index[-1]
    last_price = float(hist["close"].iloc[-1])
    fut_idx = _future_timestamps(last_ts, len(point_log_ret), interval)
    cone = compute_implied_price_cone(last_price, point_log_ret, quantiles_log_ret)

    x_fc = [last_ts, *fut_idx]

    fig = go.Figure()
    # 80% outer cone
    fig.add_trace(
        go.Scatter(x=x_fc, y=[last_price, *cone["hi90"]], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
    )
    fig.add_trace(
        go.Scatter(
            x=x_fc,
            y=[last_price, *cone["lo10"]],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(0, 212, 170, 0.14)",
            name="Wide Range (80% of outcomes)",
            hovertemplate="Date: %{x}<br>Lower Bound: $%{y:,.2f}<extra></extra>",
        )
    )
    # 60% inner cone
    fig.add_trace(
        go.Scatter(x=x_fc, y=[last_price, *cone["hi80"]], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
    )
    fig.add_trace(
        go.Scatter(
            x=x_fc,
            y=[last_price, *cone["lo20"]],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(0, 212, 170, 0.28)",
            name="Likely Range (60% of outcomes)",
            hovertemplate="Date: %{x}<br>Inner Lower: $%{y:,.2f}<extra></extra>",
        )
    )

    if show_trend_lines and interval == "1d":
        if ma50_tail.notna().sum() > 5:
            fig.add_trace(
                go.Scatter(
                    x=hist.index,
                    y=ma50_tail,
                    mode="lines",
                    line=dict(color="#38BDF8", width=1.5, dash="dot"),
                    name="50-Day Trend (Medium-Term)",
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
                    name="200-Day Trend (Long-Term)",
                    hovertemplate="200-Day Avg: $%{y:,.2f}<extra></extra>",
                )
            )

    fig.add_trace(
        go.Scatter(
            x=hist.index,
            y=hist["close"],
            mode="lines",
            line=dict(color="#E6EDF3", width=2.2),
            name=f"{ticker} Actual Price",
            hovertemplate="Date: %{x}<br>Price: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_fc,
            y=[last_price, *cone["mid"]],
            mode="lines+markers",
            line=dict(color="#00D4AA", width=2.8, dash="dash"),
            marker=dict(size=5),
            name="TimesFM Most Likely Path",
            hovertemplate="Forecast: %{x}<br>Projected: $%{y:,.2f}<extra></extra>",
        )
    )

    fig.add_vline(x=last_ts, line_width=1.2, line_dash="dot", line_color="#94A3B8")
    fig.add_annotation(
        x=last_ts,
        y=1.0,
        yref="paper",
        text=" TODAY ",
        showarrow=False,
        font=dict(size=11, color="#E6EDF3"),
        bgcolor="#1E293B",
    )

    fig.update_layout(
        template="plotly_dark",
        title=f"{ticker} — Price Trend & TimesFM Future Range",
        xaxis_title="Date",
        yaxis_title="Price ($)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=45, r=20, t=65, b=40),
        height=460,
    )
    return fig


def behavior_volatility_and_dip_chart(ohlcv: pd.DataFrame, ticker: str, lookback_days: int = 500) -> go.Figure:
    """Two intuitive charts: (1) How bumpy is the market? (2) How far below its peak is it?"""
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
            "How Bumpy Is It? (20-Day Annualized Swing %)",
            "Distance From Peak / Dips (%)",
        ),
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=rolling_vol,
            mode="lines",
            fill="tozeroy",
            fillcolor="rgba(245, 158, 11, 0.18)",
            line=dict(color="#F59E0B", width=2),
            name="Risk / Volatility %",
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
            fillcolor="rgba(251, 113, 133, 0.22)",
            line=dict(color="#FB7185", width=2),
            name="Drop From Peak %",
            hovertemplate="Date: %{x}<br>Below Peak: %{y:.1f}%<extra></extra>",
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        template="plotly_dark",
        showlegend=False,
        margin=dict(l=40, r=20, t=55, b=40),
        height=320,
    )
    fig.update_yaxes(title_text="Volatility %", row=1, col=1)
    fig.update_yaxes(title_text="Pullback %", row=1, col=2)
    return fig


def dollar_growth_chart(
    ohlcv: pd.DataFrame,
    ticker: str,
    investment_dollars: float,
    years: int = 5,
) -> go.Figure:
    """Plain-dollar growth chart: 'What would $10,000 invested have grown to?'"""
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
            fillcolor="rgba(0, 212, 170, 0.14)",
            line=dict(color="#00D4AA", width=2.4),
            name=f"{ticker} Value",
            hovertemplate="Date: %{x}<br>Portfolio Value: $%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_hline(
        y=investment_dollars,
        line_width=1,
        line_dash="dash",
        line_color="#94A3B8",
        annotation_text=f"Starting ${investment_dollars:,.0f}",
    )
    fig.update_layout(
        template="plotly_dark",
        title=f"If You Invested ${investment_dollars:,.0f} in {ticker} ({years}Y Lookback)",
        xaxis_title="Date",
        yaxis_title="Portfolio Value ($)",
        margin=dict(l=50, r=20, t=55, b=40),
        height=330,
    )
    return fig


def equity_and_drawdown_chart(
    predictions: pd.DataFrame,
    ticker: str,
    strategy_cfg: StrategyConfig,
    starting_dollars: float = 10_000.0,
) -> go.Figure:
    """Dual-panel dollar portfolio growth & worst-dip chart for backtests."""
    sub = predictions[predictions["ticker"] == ticker]
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.68, 0.32],
        subplot_titles=(
            f"{ticker} — Value of ${starting_dollars:,.0f} Invested (Net of {strategy_cfg.transaction_cost_bps:.0f} bps trading cost)",
            "Temporary Drop From Peak (%)",
        ),
    )

    label_map = {
        "timesfm_2p5": "TimesFM 2.5 Signal",
        "zero_return": "Stay in Cash (0%)",
        "ma_drift_20d": "Simple 20-Day Trend",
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
                    line=dict(color="#E2E8F0", width=1.8, dash="dot"),
                    name=f"Buy & Hold (Final ${bh_eq.iloc[-1]:,.0f})",
                    hovertemplate="Date: %{x}<br>Buy & Hold: $%{y:,.0f}<extra></extra>",
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=bh_dd,
                    mode="lines",
                    line=dict(color="#E2E8F0", width=1.2, dash="dot"),
                    showlegend=False,
                ),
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
                name=f"{pretty} (Final ${strat_val.iloc[-1]:,.0f})",
                hovertemplate=f"Date: %{{x}}<br>{pretty}: $%{{y:,.0f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=bt.daily["drawdown"] * 100.0,
                mode="lines",
                line=dict(color=color, width=1.5),
                showlegend=False,
            ),
            row=2,
            col=1,
        )

    fig.update_layout(
        template="plotly_dark",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1),
        margin=dict(l=50, r=20, t=75, b=40),
        height=520,
    )
    fig.update_yaxes(title_text="Portfolio Value ($)", row=1, col=1)
    fig.update_yaxes(title_text="Drop %", row=2, col=1)
    return fig


def quantile_calibration_chart(overall_summary: pd.DataFrame, ticker: str) -> go.Figure:
    """Interactive range-honesty diagram: do predicted ranges match reality?"""
    sub = overall_summary[overall_summary["ticker"] == ticker]
    taus = list(QUANTILE_LEVELS)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line=dict(color="#94A3B8", dash="dash", width=1.4),
            name="Perfect Honesty Line",
        )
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
    fig.update_layout(
        template="plotly_dark",
        title=f"{ticker} — How Honest Are the Forecast Ranges?",
        xaxis_title="Predicted Probability Level",
        yaxis_title="Actual Reality Frequency",
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1]),
        margin=dict(l=40, r=20, t=55, b=40),
        height=380,
    )
    return fig


def regime_comparison_chart(regime_summary: pd.DataFrame, metric_col: str, title: str) -> go.Figure:
    """Grouped bar chart comparing models across historical market periods."""
    regime_labels = {
        "pre_covid_bull": "2016–2019 Steady Bull",
        "covid_shock_and_rebound": "2020–2021 COVID Crash & Boom",
        "rate_hike_bear_2022": "2022 Rate-Hike Bear Market",
        "ai_cycle_2023_plus": "2023–2026 AI Bull Cycle",
    }
    agg = (
        regime_summary.groupby(["regime", "model"], sort=False)[metric_col]
        .mean()
        .reset_index()
    )
    agg["regime_label"] = agg["regime"].map(lambda r: regime_labels.get(str(r), str(r)))
    fig = go.Figure()
    for idx, (model_name, grp) in enumerate(agg.groupby("model", sort=False)):
        fig.add_trace(
            go.Bar(
                x=grp["regime_label"],
                y=grp[metric_col],
                name=str(model_name),
                marker_color=_color_for(str(model_name), idx),
            )
        )
    fig.update_layout(
        template="plotly_dark",
        barmode="group",
        title=title,
        xaxis_title="Historical Market Period",
        yaxis_title=metric_col,
        margin=dict(l=40, r=20, t=55, b=50),
        height=370,
    )
    return fig
