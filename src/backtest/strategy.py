from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import StrategyConfig


@dataclass
class StrategyBacktestResult:
    daily: pd.DataFrame
    metrics: dict[str, float]


def _select_causal_daily_predictions(preds: pd.DataFrame) -> pd.DataFrame:
    """Select one strictly causal forecast per target_date (most recent origin_date < target_date)."""
    df = preds.copy()
    if (df["origin_date"] >= df["target_date"]).any():
        raise AssertionError("Detected non-causal prediction with origin_date >= target_date")

    df = df.sort_values(["target_date", "origin_date"]).drop_duplicates(
        subset=["target_date"], keep="last"
    )
    return df.sort_values("target_date").reset_index(drop=True)


def _compute_signal(df: pd.DataFrame, target_type: str) -> np.ndarray:
    if target_type == "log_return":
        return df["y_pred"].to_numpy(dtype=np.float64)
    if target_type == "close":
        pred = np.maximum(df["y_pred"].to_numpy(dtype=np.float64), 1e-12)
        last = np.maximum(df["last_observed"].to_numpy(dtype=np.float64), 1e-12)
        return np.log(pred / last)
    # Realized volatility is non-directional; stay flat by default.
    return np.zeros(len(df), dtype=np.float64)


def run_signal_backtest(
    preds: pd.DataFrame,
    strategy_cfg: StrategyConfig,
) -> StrategyBacktestResult:
    """Run a simple long/flat or long/short signal backtest with transaction costs."""
    daily = _select_causal_daily_predictions(preds)
    target_type = str(daily["target_type"].iloc[0])

    signal = _compute_signal(daily, target_type)
    thr = float(strategy_cfg.signal_threshold)

    if strategy_cfg.mode == "long_flat":
        position = np.where(signal > thr, 1.0, 0.0)
    elif strategy_cfg.mode == "long_short":
        position = np.where(signal > thr, 1.0, np.where(signal < -thr, -1.0, 0.0))
    else:
        raise ValueError(f"Unsupported strategy mode={strategy_cfg.mode!r}")

    prev_position = np.concatenate(([0.0], position[:-1]))
    turnover = np.abs(position - prev_position)
    cost = turnover * (float(strategy_cfg.transaction_cost_bps) / 10_000.0)

    simple_ret = np.expm1(daily["realized_log_return"].to_numpy(dtype=np.float64))
    gross_ret = position * simple_ret
    net_ret = gross_ret - cost

    equity = np.cumprod(1.0 + net_ret)
    running_peak = np.maximum.accumulate(np.maximum(equity, 1e-12))
    drawdown = (equity - running_peak) / running_peak

    bh_equity = np.cumprod(1.0 + simple_ret)
    bh_peak = np.maximum.accumulate(np.maximum(bh_equity, 1e-12))
    bh_drawdown = (bh_equity - bh_peak) / bh_peak

    ann = float(strategy_cfg.annualization_factor)
    std_net = float(np.std(net_ret, ddof=1)) if len(net_ret) > 1 else 0.0
    ann_sharpe = float((np.mean(net_ret) / std_net) * np.sqrt(ann)) if std_net > 0 else 0.0

    std_bh = float(np.std(simple_ret, ddof=1)) if len(simple_ret) > 1 else 0.0
    bh_sharpe = float((np.mean(simple_ret) / std_bh) * np.sqrt(ann)) if std_bh > 0 else 0.0

    out = daily[["target_date", "origin_date", "regime", "realized_log_return"]].copy()
    out["signal"] = signal
    out["position"] = position
    out["turnover"] = turnover
    out["cost"] = cost
    out["simple_return"] = simple_ret
    out["gross_return"] = gross_ret
    out["net_return"] = net_ret
    out["equity"] = equity
    out["drawdown"] = drawdown
    out["bh_equity"] = bh_equity

    metrics = {
        "n_days": float(len(out)),
        "cum_return": float(equity[-1] - 1.0) if len(equity) > 0 else 0.0,
        "ann_sharpe": ann_sharpe,
        "max_drawdown": float(np.min(drawdown)) if len(drawdown) > 0 else 0.0,
        "avg_daily_turnover": float(np.mean(turnover)) if len(turnover) > 0 else 0.0,
        "pct_time_in_market": float(np.mean(position != 0.0)) if len(position) > 0 else 0.0,
        "bh_cum_return": float(bh_equity[-1] - 1.0) if len(bh_equity) > 0 else 0.0,
        "bh_ann_sharpe": bh_sharpe,
        "bh_max_drawdown": float(np.min(bh_drawdown)) if len(bh_drawdown) > 0 else 0.0,
    }
    return StrategyBacktestResult(daily=out, metrics=metrics)
