from __future__ import annotations

import numpy as np

from src.config import ModelConfig
from src.models.base import BaseForecaster, ForecastOutput


class TimesFM3p0Forecaster(BaseForecaster):
    """Adapter slot for google/timesfm-3.0-pytorch (multivariate + covariate forecasting).

    Note: google/timesfm-3.0-pytorch weights are distributed under the TimesFM Non-Commercial
    License v1.0 and may require accepting the Hugging Face license and setting HF_TOKEN in .env.
    Plug in the TimesFM 3.0 inference API here when moving to multivariate / covariate experiments
    (macro indicators, sector ETFs, volume/volatility features).
    """

    def __init__(self, cfg: ModelConfig) -> None:
        self.cfg = cfg
        self.name = "timesfm_3p0"

    def predict_batch(
        self,
        contexts: list[np.ndarray],
        horizon: int,
        past_covariates: list[dict[str, np.ndarray]] | None = None,
        future_covariates: list[dict[str, np.ndarray]] | None = None,
    ) -> ForecastOutput:
        raise NotImplementedError(
            "TimesFM 3.0 adapter is a structured placeholder for future multivariate/covariate "
            "experiments with google/timesfm-3.0-pytorch. Use model.name='timesfm_2p5' for the "
            "Apache-2.0 baseline."
        )
