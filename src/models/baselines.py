from __future__ import annotations

import numpy as np
from scipy.stats import norm

from src.models.base import QUANTILE_LEVELS, BaseForecaster, ForecastOutput


class RandomWalkBaseline(BaseForecaster):
    """Strictly causal Random Walk / Zero-Return baseline.

    - For `log_return`: predicts 0.0 point return and causal trailing empirical quantiles.
    - For level targets (`close`, `realized_vol`): predicts last observed level with
      causal random-walk diffusion quantiles `last + z_q * sigma_diff * sqrt(h)`.
    """

    def __init__(self, target_type: str, volatility_window: int = 60) -> None:
        self.target_type = target_type
        self.volatility_window = volatility_window
        self.name = "zero_return" if target_type == "log_return" else "random_walk"

    def predict_batch(
        self,
        contexts: list[np.ndarray],
        horizon: int,
        past_covariates: list[dict[str, np.ndarray]] | None = None,
        future_covariates: list[dict[str, np.ndarray]] | None = None,
    ) -> ForecastOutput:
        n = len(contexts)
        q_levels = np.asarray(QUANTILE_LEVELS, dtype=np.float64)
        z_scores = norm.ppf(q_levels)

        point = np.zeros((n, horizon), dtype=np.float64)
        quantiles = np.zeros((n, horizon, len(QUANTILE_LEVELS)), dtype=np.float64)
        h_sqrt = np.sqrt(np.arange(1, horizon + 1, dtype=np.float64))[:, None]

        for i, ctx in enumerate(contexts):
            arr = np.asarray(ctx, dtype=np.float64)
            tail = arr[-self.volatility_window :] if len(arr) >= 5 else arr

            if self.target_type == "log_return":
                point[i, :] = 0.0
                emp_q = np.quantile(tail, q_levels)
                quantiles[i, :, :] = emp_q[None, :]
            else:
                last_val = arr[-1]
                point[i, :] = last_val
                diffs = np.diff(tail)
                sigma = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
                quantiles[i, :, :] = last_val + h_sqrt * sigma * z_scores[None, :]

        return ForecastOutput(point=point, quantiles=quantiles, quantile_levels=QUANTILE_LEVELS)


class MovingAverageDriftBaseline(BaseForecaster):
    """Strictly causal Trailing Moving-Average / Drift baseline.

    - For `log_return`: predicts the trailing `ma_window` mean return, with causal
      centered empirical quantiles around that drift.
    - For level targets (`close`, `realized_vol`): extrapolates the trailing `ma_window`
      average step difference `last + h * mean_diff`, with causal residual diffusion quantiles.
    """

    def __init__(
        self,
        target_type: str,
        moving_average_window: int = 20,
        volatility_window: int = 60,
    ) -> None:
        self.target_type = target_type
        self.moving_average_window = moving_average_window
        self.volatility_window = volatility_window
        self.name = f"ma_drift_{moving_average_window}d"

    def predict_batch(
        self,
        contexts: list[np.ndarray],
        horizon: int,
        past_covariates: list[dict[str, np.ndarray]] | None = None,
        future_covariates: list[dict[str, np.ndarray]] | None = None,
    ) -> ForecastOutput:
        n = len(contexts)
        q_levels = np.asarray(QUANTILE_LEVELS, dtype=np.float64)
        z_scores = norm.ppf(q_levels)

        point = np.zeros((n, horizon), dtype=np.float64)
        quantiles = np.zeros((n, horizon, len(QUANTILE_LEVELS)), dtype=np.float64)
        h_steps = np.arange(1, horizon + 1, dtype=np.float64)
        h_sqrt = np.sqrt(h_steps)[:, None]

        for i, ctx in enumerate(contexts):
            arr = np.asarray(ctx, dtype=np.float64)
            ma_slice = arr[-self.moving_average_window :]
            vol_slice = arr[-self.volatility_window :] if len(arr) >= 5 else arr

            if self.target_type == "log_return":
                mu = float(np.mean(ma_slice))
                point[i, :] = mu
                centered = vol_slice - float(np.mean(vol_slice))
                emp_q = mu + np.quantile(centered, q_levels)
                quantiles[i, :, :] = emp_q[None, :]
            else:
                last_val = arr[-1]
                ma_diffs = np.diff(ma_slice)
                drift = float(np.mean(ma_diffs)) if len(ma_diffs) > 0 else 0.0
                vol_diffs = np.diff(vol_slice)
                sigma = float(np.std(vol_diffs, ddof=1)) if len(vol_diffs) > 1 else 0.0
                mean_path = last_val + h_steps * drift
                point[i, :] = mean_path
                quantiles[i, :, :] = mean_path[:, None] + h_sqrt * sigma * z_scores[None, :]

        return ForecastOutput(point=point, quantiles=quantiles, quantile_levels=QUANTILE_LEVELS)
