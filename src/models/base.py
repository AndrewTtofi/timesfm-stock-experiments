from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

QUANTILE_LEVELS: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


@dataclass
class ForecastOutput:
    """Standardized forecast output shared across TimesFM versions and baselines.

    Attributes:
        point: Shape (batch_size, horizon) point forecast.
        quantiles: Shape (batch_size, horizon, len(quantile_levels)) quantile forecasts.
        quantile_levels: Nominal quantile probabilities corresponding to axis -1 of quantiles.
    """

    point: np.ndarray
    quantiles: np.ndarray
    quantile_levels: tuple[float, ...] = QUANTILE_LEVELS

    def __post_init__(self) -> None:
        if self.point.ndim != 2:
            raise ValueError(f"Expected point shape (B, H), got {self.point.shape}")
        if self.quantiles.ndim != 3:
            raise ValueError(f"Expected quantiles shape (B, H, Q), got {self.quantiles.shape}")
        if self.point.shape != self.quantiles.shape[:2]:
            raise ValueError(
                f"Mismatched batch/horizon shapes: point={self.point.shape}, quantiles={self.quantiles.shape}"
            )
        if self.quantiles.shape[2] != len(self.quantile_levels):
            raise ValueError(
                f"Expected {len(self.quantile_levels)} quantiles, got {self.quantiles.shape[2]}"
            )


class BaseForecaster(ABC):
    """Pluggable forecasting interface supporting univariate and future multivariate/covariate models."""

    name: str

    @abstractmethod
    def predict_batch(
        self,
        contexts: list[np.ndarray],
        horizon: int,
        past_covariates: list[dict[str, np.ndarray]] | None = None,
        future_covariates: list[dict[str, np.ndarray]] | None = None,
    ) -> ForecastOutput:
        """Generate forecasts strictly from each context's historical observations."""
        raise NotImplementedError
