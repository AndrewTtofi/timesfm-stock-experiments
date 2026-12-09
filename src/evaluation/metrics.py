from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.backtest.strategy import run_signal_backtest
from src.config import StrategyConfig
from src.models.base import QUANTILE_LEVELS


def pinball_loss(y_true: np.ndarray, y_q: np.ndarray, tau: float) -> float:
    diff = y_true - y_q
    return float(np.mean(np.maximum(tau * diff, (tau - 1.0) * diff)))


def compute_forecast_metrics(df: pd.DataFrame) -> dict[str, float]:
    """Compute point accuracy, directional hit rate, Spearman IC, pinball loss, and quantile calibration."""
    y_true = df["y_true"].to_numpy(dtype=np.float64)
    y_pred = df["y_pred"].to_numpy(dtype=np.float64)
    target_type = str(df["target_type"].iloc[0])

    errors = y_true - y_pred
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors**2)))

    if target_type == "log_return":
        true_dir = y_true
        pred_dir = y_pred
    else:
        last_obs = df["last_observed"].to_numpy(dtype=np.float64)
        true_dir = y_true - last_obs
        pred_dir = y_pred - last_obs

    non_zero_true = true_dir != 0.0
    if np.any(non_zero_true):
        # Strictly compares directional agreement; zero prediction counts as incorrect on non-zero moves
        hit_rate = float(
            np.mean(np.sign(pred_dir[non_zero_true]) == np.sign(true_dir[non_zero_true]))
        )
    else:
        hit_rate = float("nan")

    if len(y_true) >= 3 and np.std(y_pred) > 1e-12 and np.std(y_true) > 1e-12:
        ic_res = spearmanr(y_pred, y_true)
        spearman_ic = float(ic_res.statistic)
    else:
        spearman_ic = float("nan")

    pinball_losses: list[float] = []
    cal_errors: list[float] = []
    coverage_map: dict[str, float] = {}

    for tau in QUANTILE_LEVELS:
        col = f"q{int(round(tau * 100)):02d}"
        y_q = df[col].to_numpy(dtype=np.float64)
        pinball_losses.append(pinball_loss(y_true, y_q, tau))
        emp_cov = float(np.mean(y_true <= y_q))
        coverage_map[f"cov_{col}"] = emp_cov
        cal_errors.append(abs(emp_cov - tau))

    q10 = df["q10"].to_numpy(dtype=np.float64)
    q90 = df["q90"].to_numpy(dtype=np.float64)
    interval_80_coverage = float(np.mean((y_true >= q10) & (y_true <= q90)))

    metrics = {
        "n_forecasts": float(len(df)),
        "mae": mae,
        "rmse": rmse,
        "directional_accuracy": hit_rate,
        "spearman_ic": spearman_ic,
        "mean_pinball_loss": float(np.mean(pinball_losses)),
        "quantile_calibration_mae": float(np.mean(cal_errors)),
        "interval_80_coverage": interval_80_coverage,
    }
    metrics.update(coverage_map)
    return metrics


def summarize_results(
    predictions: pd.DataFrame,
    strategy_cfg: StrategyConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build overall and per-regime summary tables combining forecast and strategy metrics."""
    overall_rows: list[dict[str, object]] = []
    regime_rows: list[dict[str, object]] = []

    for (ticker, model_name), grp in predictions.groupby(["ticker", "model"], sort=False):
        f_metrics = compute_forecast_metrics(grp)
        s_res = run_signal_backtest(grp, strategy_cfg)
        overall_rows.append(
            {
                "ticker": ticker,
                "model": model_name,
                **f_metrics,
                **s_res.metrics,
            }
        )

        for regime_name, r_grp in grp.groupby("regime", sort=False):
            if len(r_grp) < 5:
                continue
            rf_metrics = compute_forecast_metrics(r_grp)
            rs_res = run_signal_backtest(r_grp, strategy_cfg)
            regime_rows.append(
                {
                    "ticker": ticker,
                    "model": model_name,
                    "regime": regime_name,
                    **rf_metrics,
                    **rs_res.metrics,
                }
            )

    return pd.DataFrame(overall_rows), pd.DataFrame(regime_rows)
