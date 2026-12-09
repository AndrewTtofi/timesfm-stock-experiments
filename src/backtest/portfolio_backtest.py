from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data.loader import fetch_ohlcv
from src.evaluation.significance import block_bootstrap_sharpe_diff
from src.models.timesfm_2p5 import TimesFM2p5Forecaster


@dataclass
class PortfolioBacktestResult:
    daily_curves: pd.DataFrame
    summary: pd.DataFrame
    weights_history: pd.DataFrame
    tickers: list[str]
    start_date: str
    end_date: str


def _portfolio_metrics(
    name: str,
    net_returns: np.ndarray,
    benchmark_returns: np.ndarray,
    avg_cash_pct: float = 0.0,
    annual_turnover: float = 0.0,
) -> dict[str, object]:
    r = np.asarray(net_returns, dtype=np.float64)
    eq = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.maximum(eq, 1e-12))
    dd = (eq - peak) / peak
    max_dd = float(np.min(dd))

    n_years = max(len(r) / 252.0, 1.0 / 252.0)
    cum_ret = float(eq[-1] - 1.0)
    cagr = float((eq[-1] ** (1.0 / n_years)) - 1.0)
    ann_vol = float(np.std(r, ddof=1) * np.sqrt(252.0)) if len(r) > 1 else 0.0
    sharpe = float((np.mean(r) / np.std(r, ddof=1)) * np.sqrt(252.0)) if (len(r) > 1 and np.std(r, ddof=1) > 1e-12) else 0.0

    downside = r[r < 0.0]
    down_std = float(np.std(downside, ddof=1) * np.sqrt(252.0)) if len(downside) > 2 else ann_vol
    sortino = float((np.mean(r) * 252.0) / down_std) if down_std > 1e-12 else 0.0
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-6 else 0.0

    boot = block_bootstrap_sharpe_diff(r, benchmark_returns, block_size=20, n_boot=600)
    return {
        "Portfolio": name,
        "Cum. Return (%)": round(cum_ret * 100.0, 1),
        "CAGR (%)": round(cagr * 100.0, 2),
        "Annual Vol (%)": round(ann_vol * 100.0, 2),
        "Sharpe": round(sharpe, 2),
        "Sortino": round(sortino, 2),
        "Max Drawdown (%)": round(max_dd * 100.0, 1),
        "Calmar": round(calmar, 2),
        "Avg Cash (%)": round(avg_cash_pct, 1),
        "Annual Turnover": round(annual_turnover, 2),
        "Sharpe Diff vs SPY": boot["sharpe_diff"],
        "Sharpe p-value": boot["p_value"],
    }


def run_trade_desk_portfolio_backtest(
    tickers: list[str],
    forecaster: TimesFM2p5Forecaster,
    start_date: str = "2018-01-01",
    end_date: str | None = None,
    rebalance_days: int = 5,
    forecast_horizon: int = 20,
    context_length: int = 256,
    target_annual_vol_pct: float = 15.0,
    max_position_pct: float = 25.0,
    min_cash_reserve_pct: float = 10.0,
    cost_bps: float = 5.0,
    cache_dir: str = "data",
    on_progress: Callable[[float, str], None] | None = None,
) -> PortfolioBacktestResult:
    """Strict zero-lookahead multi-asset backtest of the Trade Desk strategy vs SPY, 60/40, and Equal-Weight."""
    unique = list(dict.fromkeys([t.strip().upper() for t in tickers if t.strip()]))
    # Ensure SPY and TLT are fetched for 100% SPY and 60/40 benchmarks
    fetch_syms = list(dict.fromkeys([*unique, "SPY", "TLT"]))

    closes: dict[str, pd.Series] = {}
    for idx, sym in enumerate(fetch_syms):
        if on_progress:
            on_progress(0.05 + 0.10 * (idx / max(len(fetch_syms), 1)), f"Fetching historical data for {sym}...")
        df = fetch_ohlcv(sym, start_date=start_date, end_date=end_date, cache_dir=cache_dir, use_cache=True)
        closes[sym] = df["close"].astype(float)

    close_df = pd.DataFrame(closes).dropna()
    if len(close_df) < max(context_length, 210) + rebalance_days + 20:
        raise ValueError(f"Insufficient overlapping history across {unique} ({len(close_df)} rows).")

    log_ret_df = np.log(close_df / close_df.shift(1)).dropna()
    close_df = close_df.loc[log_ret_df.index]
    simple_ret_df = close_df.pct_change().fillna(0.0)
    dates = close_df.index
    n_days = len(dates)

    # Strictly causal rebalance origin indices (requires >= max(context_length, 200) days of history)
    first_origin = max(context_length, 200)
    rebalance_indices = list(range(first_origin, n_days - 1, max(1, int(rebalance_days))))
    if not rebalance_indices:
        raise ValueError("Not enough dates to generate rebalance origins.")

    # Precompute strictly causal TimesFM forecasts for each asset in unique basket
    z90 = 1.2815515655446004
    pred_proj_pct: dict[str, np.ndarray] = {}
    pred_rr: dict[str, np.ndarray] = {}
    pred_vol_pct: dict[str, np.ndarray] = {}

    for a_i, sym in enumerate(unique):
        if on_progress:
            on_progress(0.15 + 0.70 * (a_i / max(len(unique), 1)), f"Running zero-lookahead TimesFM GPU forecasts on {sym}...")
        lr_vals = log_ret_df[sym].to_numpy(dtype=np.float64)
        contexts = [lr_vals[t_idx - context_length + 1 : t_idx + 1].copy() for t_idx in rebalance_indices]
        fc = forecaster.predict_batch(contexts=contexts, horizon=forecast_horizon)

        cum_pt = np.sum(fc.point, axis=1)
        up90 = np.sqrt(np.sum(np.maximum(fc.quantiles[:, :, 8] - fc.quantiles[:, :, 4], 0.0) ** 2, axis=1))
        dn10 = np.sqrt(np.sum(np.maximum(fc.quantiles[:, :, 4] - fc.quantiles[:, :, 0], 0.0) ** 2, axis=1))
        proj = (np.exp(cum_pt) - 1.0) * 100.0
        hi_p = (np.exp(cum_pt + up90) - 1.0) * 100.0
        lo_p = (np.exp(cum_pt - dn10) - 1.0) * 100.0
        rr = np.maximum(hi_p, 0.01) / np.maximum(np.abs(np.minimum(lo_p, -0.01)), 0.01)
        step_sig = np.mean((fc.quantiles[:, :, 8] - fc.quantiles[:, :, 0]) / (2.0 * z90), axis=1)
        ann_vol = np.maximum(step_sig * np.sqrt(252.0) * 100.0, 4.0)

        pred_proj_pct[sym] = proj
        pred_rr[sym] = rr
        pred_vol_pct[sym] = ann_vol

    if on_progress:
        on_progress(0.88, "Simulating strict walk-forward portfolio & benchmarks...")

    # Precompute strictly causal moving averages & 6M momentum
    ma50_df = close_df[unique].rolling(50).mean()
    ma200_df = close_df[unique].rolling(200).mean()
    ret6m_df = close_df[unique].pct_change(126)

    # Simulate day-by-day strictly forward from first_origin + 1 to n_days - 1
    eval_start = first_origin + 1
    eval_dates = dates[eval_start:]
    n_eval = len(eval_dates)

    rebal_lookup = {idx: pos for pos, idx in enumerate(rebalance_indices)}
    n_assets = len(unique)
    curr_weights = np.zeros(n_assets, dtype=np.float64)
    max_invested = max(0.0, 1.0 - min_cash_reserve_pct / 100.0)
    max_pos = max_position_pct / 100.0
    fee_rate = cost_bps / 10_000.0

    td_net_rets = np.zeros(n_eval, dtype=np.float64)
    cash_hist = np.zeros(n_eval, dtype=np.float64)
    turnovers = np.zeros(n_eval, dtype=np.float64)
    weight_records: list[dict[str, object]] = []

    for d_i, t_day in enumerate(range(eval_start, n_days)):
        origin = t_day - 1  # Decision made strictly at close of day t_day - 1 BEFORE t_day return occurs
        cost_today = 0.0
        if origin in rebal_lookup:
            r_pos = rebal_lookup[origin]
            raw_w = np.zeros(n_assets, dtype=np.float64)
            for a_i, sym in enumerate(unique):
                p = float(close_df[sym].iloc[origin])
                m50 = float(ma50_df[sym].iloc[origin])
                m200 = float(ma200_df[sym].iloc[origin])
                r6m = float(ret6m_df[sym].iloc[origin])
                proj = float(pred_proj_pct[sym][r_pos])
                rr = float(pred_rr[sym][r_pos])
                pvol = float(pred_vol_pct[sym][r_pos])

                # Exact causal Trade Desk confluence logic
                is_downtrend = p < m50 and m50 < m200
                if p > m50 and m50 > m200 and r6m > 0:
                    trend_pts = 40.0
                elif p > m200:
                    trend_pts = 28.0
                elif is_downtrend:
                    trend_pts = 0.0
                else:
                    trend_pts = 14.0

                tfm_pts = (min(20.0, 8.0 + proj * 3.0) if proj > 0 else max(0.0, 8.0 + proj * 2.5))
                tfm_pts += 15.0 if rr >= 1.15 else (9.0 if rr >= 0.95 else 3.0)
                mom_pts = 15.0 if r6m > 0 else 5.0
                vol_pts = 10.0 if pvol < 25.0 else (5.0 if pvol < 40.0 else 0.0)
                score = min(100.0, max(0.0, trend_pts + tfm_pts + mom_pts + vol_pts))

                if score >= 55.0 and not is_downtrend:
                    w = (target_annual_vol_pct / pvol) * (score / 100.0) * 0.18
                    raw_w[a_i] = min(w, max_pos)

            s_raw = float(np.sum(raw_w))
            target_w = raw_w * (max_invested / s_raw) if (s_raw > max_invested and s_raw > 0) else raw_w
            target_w = np.minimum(target_w, max_pos)

            turnover = float(np.sum(np.abs(target_w - curr_weights)))
            cost_today = turnover * fee_rate
            turnovers[d_i] = turnover
            curr_weights = target_w

            rec: dict[str, object] = {"date": dates[origin], "cash_pct": round((1.0 - float(np.sum(curr_weights))) * 100.0, 1)}
            for a_i, sym in enumerate(unique):
                rec[sym] = round(float(curr_weights[a_i]) * 100.0, 1)
            weight_records.append(rec)

        day_asset_rets = simple_ret_df[unique].iloc[t_day].to_numpy(dtype=np.float64)
        port_ret = float(np.dot(curr_weights, day_asset_rets)) - cost_today
        td_net_rets[d_i] = port_ret
        cash_hist[d_i] = (1.0 - float(np.sum(curr_weights))) * 100.0

        # Drift weights organically between rebalances
        gross_growth = 1.0 + port_ret
        if gross_growth > 1e-6:
            curr_weights = curr_weights * (1.0 + day_asset_rets) / gross_growth

    # Benchmarks over exact same eval_dates
    spy_rets = simple_ret_df["SPY"].iloc[eval_start:].to_numpy(dtype=np.float64)
    tlt_rets = simple_ret_df["TLT"].iloc[eval_start:].to_numpy(dtype=np.float64)
    b6040_rets = 0.60 * spy_rets + 0.40 * tlt_rets
    eq_basket_rets = simple_ret_df[unique].iloc[eval_start:].mean(axis=1).to_numpy(dtype=np.float64)

    curves = pd.DataFrame(
        {
            "date": eval_dates,
            "TimesFM Trade Desk": np.cumprod(1.0 + td_net_rets),
            "100% SPY (Buy & Hold)": np.cumprod(1.0 + spy_rets),
            "60/40 Balanced (SPY/TLT)": np.cumprod(1.0 + b6040_rets),
            "Equal-Weight Basket": np.cumprod(1.0 + eq_basket_rets),
        }
    )

    ann_turnover = float(np.sum(turnovers) / max(n_eval / 252.0, 1.0 / 252.0))
    summary_rows = [
        _portfolio_metrics("TimesFM Trade Desk", td_net_rets, spy_rets, avg_cash_pct=float(np.mean(cash_hist)), annual_turnover=ann_turnover),
        _portfolio_metrics("100% SPY (Buy & Hold)", spy_rets, spy_rets, avg_cash_pct=0.0, annual_turnover=0.0),
        _portfolio_metrics("60/40 Balanced (SPY/TLT)", b6040_rets, spy_rets, avg_cash_pct=0.0, annual_turnover=0.2),
        _portfolio_metrics("Equal-Weight Basket", eq_basket_rets, spy_rets, avg_cash_pct=0.0, annual_turnover=0.3),
    ]

    if on_progress:
        on_progress(1.0, "Portfolio benchmark complete.")

    return PortfolioBacktestResult(
        daily_curves=curves,
        summary=pd.DataFrame(summary_rows),
        weights_history=pd.DataFrame(weight_records),
        tickers=unique,
        start_date=str(eval_dates[0].date()),
        end_date=str(eval_dates[-1].date()),
    )
