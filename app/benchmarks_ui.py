from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from app.analytics import DEFAULT_UNIVERSE, compute_implied_price_cone, get_full_asset_directory
from app.charts import BG_PAPER, BG_PLOT, GRID_COLOR, TEXT_PRIMARY
from src.backtest.portfolio_backtest import PortfolioBacktestResult, run_trade_desk_portfolio_backtest
from src.data.loader import fetch_live_ohlcv
from src.evaluation.prediction_ledger import LivePredictionLedger
from src.evaluation.significance import run_significance_suite
from src.models.timesfm_2p5 import TimesFM2p5Forecaster

PORTFOLIO_BENCHMARKS_DIR = Path("outputs/portfolio_benchmarks")


def _portfolio_curves_chart(curves: pd.DataFrame, starting_dollars: float = 10_000.0) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.68, 0.32],
        subplot_titles=(
            f"Multi-Asset Portfolio Benchmark — Value of ${starting_dollars:,.0f} Invested",
            "Peak-to-Trough Drawdown (%)",
        ),
    )
    colors = {
        "TimesFM Trade Desk": "#10B981",
        "100% SPY (Buy & Hold)": "#E2E8F0",
        "60/40 Balanced (SPY/TLT)": "#38BDF8",
        "Equal-Weight Basket": "#F59E0B",
    }
    dashes = {
        "TimesFM Trade Desk": "solid",
        "100% SPY (Buy & Hold)": "dot",
        "60/40 Balanced (SPY/TLT)": "dash",
        "Equal-Weight Basket": "dashdot",
    }

    dates = pd.to_datetime(curves["date"])
    for col in [c for c in curves.columns if c != "date"]:
        vals = curves[col].to_numpy(dtype=np.float64) * starting_dollars
        peak = np.maximum.accumulate(np.maximum(vals, 1e-12))
        dd = ((vals - peak) / peak) * 100.0
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=vals,
                mode="lines",
                line=dict(color=colors.get(col, "#A78BFA"), width=2.4 if col == "TimesFM Trade Desk" else 1.8, dash=dashes.get(col, "solid")),
                name=f"{col} (${vals[-1]:,.0f})",
                hovertemplate=f"<b>{col}</b><br>Date: %{{x}}<br>Value: $%{{y:,.0f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=dd,
                mode="lines",
                line=dict(color=colors.get(col, "#A78BFA"), width=1.4, dash=dashes.get(col, "solid")),
                showlegend=False,
            ),
            row=2,
            col=1,
        )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=BG_PAPER,
        plot_bgcolor=BG_PLOT,
        font=dict(color=TEXT_PRIMARY, size=12),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1),
        margin=dict(l=52, r=24, t=72, b=40),
        height=520,
    )
    fig.update_xaxes(gridcolor=GRID_COLOR)
    fig.update_yaxes(gridcolor=GRID_COLOR)
    fig.update_yaxes(title_text="Portfolio Value ($)", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown %", row=2, col=1)
    return fig


def _weights_area_chart(weights_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    dates = pd.to_datetime(weights_df["date"])
    cols = [c for c in weights_df.columns if c != "date"]
    palette = ["#64748B", "#10B981", "#38BDF8", "#F59E0B", "#A78BFA", "#F43F5E", "#2DD4BF", "#EAB308"]
    for idx, col in enumerate(cols):
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=weights_df[col],
                mode="lines",
                stackgroup="one",
                name="Cash %" if col == "cash_pct" else col,
                line=dict(width=0.6, color=palette[idx % len(palette)]),
            )
        )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=BG_PAPER,
        plot_bgcolor=BG_PLOT,
        font=dict(color=TEXT_PRIMARY, size=12),
        title=dict(text="Historical Portfolio Allocation & Cash Cushion Over Time (%)", font=dict(size=14), x=0.01),
        yaxis_title="Allocation (%)",
        yaxis=dict(range=[0, 100]),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=48, r=20, t=60, b=36),
        height=320,
    )
    fig.update_xaxes(gridcolor=GRID_COLOR)
    fig.update_yaxes(gridcolor=GRID_COLOR)
    return fig


def render_significance_section(
    predictions: pd.DataFrame,
    section_title_fn: Callable[[str, str], None],
) -> None:
    section_title_fn(
        "Statistical Significance Audit (Diebold-Mariano Test vs. Institutional EWMA & Baselines)",
        "Tests mathematically whether TimesFM 2.5's lower Pinball Loss is genuinely better than Zero-Return, 20-Day Trend, and RiskMetrics EWMA(0.94) volatility (p < 0.05) or just random luck.",
    )
    sig_df = run_significance_suite(predictions, primary_model="timesfm_2p5")
    if sig_df.empty:
        st.info("No significance results available for this run.")
        return

    sig_cfg = {
        "Ticker": st.column_config.Column("Ticker", help="Asset evaluated over the full walk-forward period."),
        "Baseline Compared": st.column_config.Column("Baseline Compared", help="Benchmark model TimesFM 2.5 is tested against (ewma_94 = RiskMetrics institutional volatility benchmark)."),
        "Days": st.column_config.Column("Days", help="Number of strictly out-of-sample aligned trading days."),
        "Pinball Improvement (%)": st.column_config.NumberColumn("Pinball Improvement (%)", format="%+.2f%%", help="Percentage reduction in mean pinball loss vs. baseline (positive = TimesFM is more accurate)."),
        "Pinball DM Stat": st.column_config.NumberColumn("Pinball DM Stat", format="%.2f", help="Diebold-Mariano t-statistic with Newey-West autocorrelation adjustment (above +1.96 = statistically better at 95% confidence)."),
        "Pinball p-value": st.column_config.NumberColumn("Pinball p-value", format="%.4f", help="Probability that this difference occurred by chance alone (below 0.05 = statistically significant)."),
        "Uncertainty Verdict": st.column_config.Column("Uncertainty Verdict", help="Plain-English statistical verdict on probabilistic range accuracy (10%–90% quantiles)."),
        "Point RMSE Verdict": st.column_config.Column("Point RMSE Verdict", help="Plain-English statistical verdict on point-return forecast error."),
    }
    st.dataframe(sig_df, use_container_width=True, hide_index=True, column_config=sig_cfg)


def render_portfolio_benchmark_section(
    get_forecaster_fn: Callable[[], TimesFM2p5Forecaster],
    section_title_fn: Callable[[str, str], None],
) -> None:
    st.divider()
    section_title_fn(
        "Multi-Asset Trade Desk Historical Backtest (vs. SPY, 60/40 & Equal-Weight)",
        "Replays the exact Trade Desk strategy (confluence scoring + TimesFM volatility-targeted sizing + cash cushion + trading fees) strictly forward with zero look-ahead bias.",
    )

    full_dir = get_full_asset_directory()
    all_syms = list(full_dir.keys())
    default_basket = [s for s in ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "GLD", "TLT"] if s in all_syms]

    p1, p2, p3, p4 = st.columns([2.2, 1.1, 1.1, 1.1])
    with p1:
        basket = st.multiselect(
            "Backtest Asset Basket",
            options=all_syms,
            default=default_basket,
            format_func=lambda s: f"{s} — {full_dir[s]['name']}",
            key="pb_basket",
            help="Assets eligible for weekly rotation by the Trade Desk engine.",
        )
    with p2:
        start_dt = st.text_input("Start Date", value="2019-01-01", key="pb_start", help="Historical start date (requires ~1 year warm-up for 256-day context & 200-day average).")
        rebal_days = st.selectbox("Rebalance Frequency", [5, 10, 20], index=0, format_func=lambda d: f"Every {d} trading days", key="pb_rebal", help="How often the portfolio recomputes TimesFM forecasts and rebalances weights.")
    with p3:
        tgt_vol = st.slider("Target Vol (%)", 8.0, 25.0, 15.0, step=1.0, key="pb_vol", help="Annualized volatility target used to size positions from TimesFM's 80% uncertainty width.")
        max_pos = st.slider("Max Weight / Asset (%)", 10.0, 40.0, 25.0, step=5.0, key="pb_maxw", help="Maximum allocation allowed in any single asset.")
    with p4:
        min_cash = st.slider("Min Cash Reserve (%)", 0.0, 40.0, 10.0, step=5.0, key="pb_cash", help="Minimum cash buffer held during all market conditions.")
        cost_bps = st.number_input("Trading Fee (bps)", 0.0, 30.0, 5.0, step=1.0, key="pb_cost", help="Realistic transaction cost applied to every rebalance trade.")

    if st.button(
        "Run Multi-Asset Trade Desk Benchmark on GPU",
        type="primary",
        key="pb_run_btn",
        help="Runs strictly causal walk-forward GPU forecasts across your basket and benchmarks against 100% SPY, 60/40 Balanced, and Equal-Weight.",
    ):
        if not basket:
            st.warning("Select at least one asset.")
        else:
            status_box = st.empty()
            pbar = st.progress(0.0)
            forecaster = get_forecaster_fn()

            def _prog(frac: float, msg: str) -> None:
                pbar.progress(min(max(frac, 0.0), 1.0))
                status_box.info(msg)

            try:
                res = run_trade_desk_portfolio_backtest(
                    tickers=basket,
                    forecaster=forecaster,
                    start_date=start_dt,
                    rebalance_days=int(rebal_days),
                    target_annual_vol_pct=float(tgt_vol),
                    max_position_pct=float(max_pos),
                    min_cash_reserve_pct=float(min_cash),
                    cost_bps=float(cost_bps),
                    on_progress=_prog,
                )
                st.session_state["pb_last_result"] = res

                # Save to outputs/portfolio_benchmarks/
                ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                out_dir = PORTFOLIO_BENCHMARKS_DIR / f"trade_desk_{ts_tag}"
                out_dir.mkdir(parents=True, exist_ok=True)
                res.summary.to_csv(out_dir / "summary.csv", index=False)
                res.daily_curves.to_parquet(out_dir / "curves.parquet", index=False)
                res.weights_history.to_parquet(out_dir / "weights.parquet", index=False)
                status_box.success(f"Multi-asset benchmark complete ({res.start_date} → {res.end_date}) — saved to `{out_dir}`.")
            except Exception as exc:
                status_box.error(f"Portfolio benchmark failed: {exc}")

    # Load latest saved portfolio benchmark if not in session yet
    if "pb_last_result" not in st.session_state and PORTFOLIO_BENCHMARKS_DIR.exists():
        saved_dirs = sorted([p for p in PORTFOLIO_BENCHMARKS_DIR.iterdir() if p.is_dir() and (p / "summary.csv").exists()], key=lambda p: p.stat().st_mtime, reverse=True)
        if saved_dirs:
            d0 = saved_dirs[0]
            curves = pd.read_parquet(d0 / "curves.parquet")
            st.session_state["pb_last_result"] = PortfolioBacktestResult(
                daily_curves=curves,
                summary=pd.read_csv(d0 / "summary.csv"),
                weights_history=pd.read_parquet(d0 / "weights.parquet"),
                tickers=[],
                start_date=str(pd.Timestamp(curves["date"].iloc[0]).date()),
                end_date=str(pd.Timestamp(curves["date"].iloc[-1]).date()),
            )

    if "pb_last_result" in st.session_state:
        pb_res: PortfolioBacktestResult = st.session_state["pb_last_result"]
        st.caption(f"Out-of-sample evaluation window: **{pb_res.start_date} → {pb_res.end_date}**")
        pb_cfg = {
            "Portfolio": st.column_config.Column("Portfolio", help="Strategy or benchmark compared over identical dates."),
            "Cum. Return (%)": st.column_config.NumberColumn("Cum. Return (%)", format="%+.1f%%", help="Total cumulative percentage return net of fees."),
            "CAGR (%)": st.column_config.NumberColumn("CAGR (%)", format="%+.2f%%", help="Compound Annual Growth Rate per year."),
            "Annual Vol (%)": st.column_config.NumberColumn("Annual Vol (%)", format="%.2f%%", help="Annualized portfolio volatility (lower = smoother ride)."),
            "Sharpe": st.column_config.NumberColumn("Sharpe", format="%.2f", help="Return per unit of total volatility (higher is better)."),
            "Sortino": st.column_config.NumberColumn("Sortino", format="%.2f", help="Return per unit of downside-only volatility (higher is better)."),
            "Max Drawdown (%)": st.column_config.NumberColumn("Max Drawdown (%)", format="%.1f%%", help="Worst peak-to-trough percentage drop endured."),
            "Calmar": st.column_config.NumberColumn("Calmar", format="%.2f", help="CAGR divided by Max Drawdown — measures return earned per unit of crash pain."),
            "Avg Cash (%)": st.column_config.NumberColumn("Avg Cash (%)", format="%.1f%%", help="Average percentage of portfolio held safely in cash."),
            "Annual Turnover": st.column_config.NumberColumn("Annual Turnover", format="%.2fx", help="Total annual portfolio traded relative to account value."),
            "Sharpe Diff vs SPY": st.column_config.NumberColumn("Sharpe Diff vs SPY", format="%+.3f", help="Portfolio Sharpe minus 100% SPY Sharpe."),
            "Sharpe p-value": st.column_config.NumberColumn("Sharpe p-value", format="%.4f", help="Block-bootstrap p-value testing if Sharpe differs significantly from SPY (p < 0.05 = statistically significant)."),
        }
        st.dataframe(pb_res.summary, use_container_width=True, hide_index=True, column_config=pb_cfg)
        st.plotly_chart(_portfolio_curves_chart(pb_res.daily_curves, starting_dollars=10_000.0), use_container_width=True)
        if not pb_res.weights_history.empty:
            st.plotly_chart(_weights_area_chart(pb_res.weights_history), use_container_width=True)


def render_live_prediction_ledger_section(
    get_forecaster_fn: Callable[[], TimesFM2p5Forecaster],
    section_title_fn: Callable[[str, str], None],
) -> None:
    st.divider()
    section_title_fn(
        "Live Forward Prediction Ledger ('Did It Actually Come True?')",
        "Logs live TimesFM predictions BEFORE future prices occur and automatically grades them against real closing prices once the horizon matures — the ultimate cheat-proof accuracy test.",
    )

    ledger = LivePredictionLedger()
    sc = ledger.get_scorecard()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Logged Forecasts", f"{sc['total']}", f"{sc['pending']} pending · {sc['graded']} graded", help="Total live predictions timestamped before outcomes occurred.")
    c2.metric("Live Direction Hit Rate", f"{sc['hit_rate_pct']:.1f}%" if sc["hit_rate_pct"] is not None else "Pending", "Target: >52%", help="Actual percentage of matured live predictions where TimesFM got the up/down direction right.")
    c3.metric("Live 80% Range Honesty", f"{sc['band_80_pct']:.1f}%" if sc["band_80_pct"] is not None else "Pending", "Target: ~80%", help="Actual percentage of matured live prices that landed inside TimesFM's predicted 10%–90% range.")
    c4.metric("Live Mean Price Error", f"{sc['mean_abs_err_pct']:.2f}%" if sc["mean_abs_err_pct"] is not None else "Pending", "Lower is better", help="Average percentage gap between predicted middle price and real closing price at maturity.")
    with c5:
        st.write("")
        if st.button(
            "Grade Matured Predictions",
            use_container_width=True,
            help="Checks every PENDING forecast whose target date has arrived and grades it against actual Yahoo Finance prices.",
        ):
            n_g = ledger.grade_due_predictions()
            st.success(f"Graded {n_g} matured prediction(s).")
            st.rerun()

    l1, l2, l3 = st.columns([2.4, 1.2, 1.2])
    with l1:
        log_syms = st.text_input(
            "Log Live Forward Predictions Now (tickers)",
            value=", ".join(DEFAULT_UNIVERSE[:6]),
            key="ledger_syms",
            help="Record today's live GPU TimesFM forecasts into SQLite so they can be graded objectively when the horizon ends.",
        )
    with l2:
        log_h = st.selectbox("Horizon to Log", [1, 5, 20], index=1, format_func=lambda d: f"{d} trading day(s)", key="ledger_h", help="How many trading days ahead to lock in the forecast target date.")
    with l3:
        st.write("")
        st.write("")
        if st.button("Log Live Predictions Now", type="primary", use_container_width=True, help="Runs TimesFM 2.5 on your GPU and timestamps irreversible forward forecasts in data/prediction_ledger.db."):
            syms = [s.strip().upper() for s in log_syms.split(",") if s.strip()]
            forecaster = get_forecaster_fn()
            logged = 0
            with st.spinner(f"Running GPU forecasts & logging {len(syms)} predictions..."):
                for sym in syms:
                    try:
                        df = fetch_live_ohlcv(sym, interval="1d", period="5y", auto_adjust=True)
                        close = df["close"].astype(float)
                        lr = np.log(close / close.shift(1)).dropna()
                        if len(lr) < 60:
                            continue
                        fc = forecaster.predict_batch(contexts=[lr.to_numpy(dtype=np.float32)[-512:]], horizon=int(log_h))
                        last_p = float(close.iloc[-1])
                        cone = compute_implied_price_cone(last_p, fc.point[0], fc.quantiles[0])
                        ledger.log_prediction(
                            ticker=sym,
                            origin_date=df.index[-1],
                            horizon_days=int(log_h),
                            spot_price=last_p,
                            pred_mid=float(cone["mid"][-1]),
                            pred_lo10=float(cone["lo10"][-1]),
                            pred_hi90=float(cone["hi90"][-1]),
                            source="ui_manual",
                        )
                        logged += 1
                    except Exception:
                        pass
            st.success(f"Logged {logged} live forward prediction(s) into your ledger!")
            st.rerun()

    df_ledger = ledger.get_all(limit=100)
    if not df_ledger.empty:
        l_cfg = {
            "origin_date": st.column_config.Column("Made On", help="Date the forecast was locked in (strictly before target_date)."),
            "target_date": st.column_config.Column("Grades On", help="Future trading date when this forecast will be graded against reality."),
            "ticker": st.column_config.Column("Ticker", help="Asset predicted."),
            "horizon_days": st.column_config.Column("Horizon (d)", help="Number of trading days ahead."),
            "spot_price": st.column_config.NumberColumn("Spot ($)", format="$%.2f", help="Price when the forecast was made."),
            "pred_mid": st.column_config.NumberColumn("Pred Mid ($)", format="$%.2f", help="TimesFM middle price prediction."),
            "pred_lo10": st.column_config.NumberColumn("Pred Low 10% ($)", format="$%.2f", help="Lower bound of TimesFM's 80% range."),
            "pred_hi90": st.column_config.NumberColumn("Pred High 90% ($)", format="$%.2f", help="Upper bound of TimesFM's 80% range."),
            "status": st.column_config.Column("Status", help="PENDING = waiting for target date; GRADED = scored against actual close."),
            "actual_price": st.column_config.NumberColumn("Actual ($)", format="$%.2f", help="Realized market closing price on target date."),
            "abs_error_pct": st.column_config.NumberColumn("Error (%)", format="%.2f%%", help="Percentage difference between predicted mid and actual price."),
            "direction_correct": st.column_config.CheckboxColumn("Dir OK", help="Checked if predicted up/down direction matched reality."),
            "inside_80_band": st.column_config.CheckboxColumn("In 80% Band", help="Checked if actual price landed inside TimesFM's 10%–90% band."),
        }
        st.dataframe(df_ledger, use_container_width=True, hide_index=True, column_config=l_cfg)
    else:
        st.info("No live predictions logged yet — click **Log Live Predictions Now** above (or run the scheduler) to start tracking real-world forward accuracy.")
