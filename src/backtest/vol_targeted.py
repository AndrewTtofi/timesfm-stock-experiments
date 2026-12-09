from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.strategy import StrategyBacktestResult, _select_causal_daily_predictions
from src.config import StrategyConfig


def run_vol_targeted_backtest(
    preds: pd.DataFrame,
    strategy_cfg: StrategyConfig,
    target_annual_vol: float = 0.12,
    max_leverage: float = 1.0,
    min_weight: float = 0.0,
) -> StrategyBacktestResult:
    """Strictly causal volatility-targeted strategy using TimesFM's calibrated q10-q90 range.

    Instead of binary 0/1 flips on noisy point return forecasts, scales exposure inversely
    to TimesFM's predicted uncertainty width: weight_t = clip(target_vol / pred_vol_t, 0, max_lev)
    when TimesFM's predicted upside/downside skew is constructive.
    """
    daily = _select_causal_daily_predictions(preds)
    q10 = daily["q10"].to_numpy(dtype=np.float64)
    q90 = daily["q90"].to_numpy(dtype=np.float64)
    y_pred = daily["y_pred"].to_numpy(dtype=np.float64)

    # Predicted daily sigma from TimesFM's 80% interval (z_0.90 = 1.28155)
    z90 = 1.2815515655446004
    pred_daily_vol = np.maximum((q90 - q10) / (2.0 * z90), 1e-4)
    pred_ann_vol = pred_daily_vol * np.sqrt(float(strategy_cfg.annualization_factor))

    # Inverse-volatility position sizing with soft directional tilt
    raw_weight = np.clip(target_annual_vol / pred_ann_vol, min_weight, max_leverage)
    # Reduce size by 50% when both point forecast and interval midpoint lean negative
    mid_skew = 0.5 * (q10 + q90)
    bearish_flag = (y_pred < 0.0) & (mid_skew < 0.0)
    position = np.where(bearish_flag, raw_weight * 0.4, raw_weight)

    prev_position = np.concatenate(([0.0], position[:-1]))
    turnover = np.abs(position - prev_position)
    cost = turnover * (float(strategy_cfg.transaction_cost_bps) / 10_000.0)

    simple_ret = np.expm1(daily["realized_log_return"].to_numpy(dtype=np.float64))
    net_ret = position * simple_ret - cost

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
    out["pred_ann_vol"] = pred_ann_vol
    out["position"] = position
    out["turnover"] = turnover
    out["cost"] = cost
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
        "avg_exposure": float(np.mean(position)) if len(position) > 0 else 0.0,
        "bh_cum_return": float(bh_equity[-1] - 1.0) if len(bh_equity) > 0 else 0.0,
        "bh_ann_sharpe": bh_sharpe,
        "bh_max_drawdown": float(np.min(bh_drawdown)) if len(bh_drawdown) > 0 else 0.0,
    }
    return StrategyBacktestResult(daily=out, metrics=metrics)
