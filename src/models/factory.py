from __future__ import annotations

from src.config import AppConfig
from src.models.base import BaseForecaster
from src.models.baselines import MovingAverageDriftBaseline, RandomWalkBaseline
from src.models.timesfm_2p5 import TimesFM2p5Forecaster
from src.models.timesfm_3p0 import TimesFM3p0Forecaster


def build_primary_model(cfg: AppConfig) -> BaseForecaster:
    infer_is_positive = cfg.model.infer_is_positive
    if cfg.target.type == "log_return":
        # Log returns can be negative; never clamp predictions to non-negative values.
        infer_is_positive = False

    if cfg.model.name == "timesfm_2p5":
        return TimesFM2p5Forecaster(cfg.model, infer_is_positive=infer_is_positive)
    if cfg.model.name == "timesfm_3p0":
        return TimesFM3p0Forecaster(cfg.model)
    raise ValueError(f"Unsupported model.name={cfg.model.name!r}")


def build_baselines(cfg: AppConfig) -> list[BaseForecaster]:
    return [
        RandomWalkBaseline(
            target_type=cfg.target.type,
            volatility_window=cfg.baselines.volatility_window,
        ),
        MovingAverageDriftBaseline(
            target_type=cfg.target.type,
            moving_average_window=cfg.baselines.moving_average_window,
            volatility_window=cfg.baselines.volatility_window,
        ),
    ]
