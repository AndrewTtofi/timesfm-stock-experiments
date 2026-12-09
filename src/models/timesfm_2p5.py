from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch

from src.config import ModelConfig
from src.models.base import QUANTILE_LEVELS, BaseForecaster, ForecastOutput


class TimesFM2p5Forecaster(BaseForecaster):
    """Wrapper for google/timesfm-2.5-200m-pytorch (Apache-2.0)."""

    def __init__(self, cfg: ModelConfig, infer_is_positive: bool | None = None) -> None:
        self.cfg = cfg
        self.name = "timesfm_2p5"
        self.infer_is_positive = (
            cfg.infer_is_positive if infer_is_positive is None else infer_is_positive
        )
        self._model = None
        self._compiled_horizon: int | None = None
        self.on_batch_progress: Callable[[int, int], None] | None = None

    def _ensure_loaded(self, horizon: int) -> None:
        import timesfm

        if horizon > self.cfg.max_horizon:
            raise ValueError(
                f"Requested horizon={horizon} exceeds configured max_horizon={self.cfg.max_horizon}"
            )

        if self._model is None:
            if torch.cuda.is_available():
                torch.set_float32_matmul_precision("high")

            self._model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
                self.cfg.repo_id,
                torch_compile=self.cfg.torch_compile,
            )

        if self._compiled_horizon is None:
            forecast_cfg = timesfm.ForecastConfig(
                max_context=self.cfg.max_context,
                max_horizon=self.cfg.max_horizon,
                normalize_inputs=self.cfg.normalize_inputs,
                use_continuous_quantile_head=self.cfg.use_continuous_quantile_head,
                force_flip_invariance=self.cfg.force_flip_invariance,
                infer_is_positive=self.infer_is_positive,
                fix_quantile_crossing=self.cfg.fix_quantile_crossing,
            )
            self._model.compile(forecast_cfg)
            self._compiled_horizon = self.cfg.max_horizon

    def predict_batch(
        self,
        contexts: list[np.ndarray],
        horizon: int,
        past_covariates: list[dict[str, np.ndarray]] | None = None,
        future_covariates: list[dict[str, np.ndarray]] | None = None,
    ) -> ForecastOutput:
        if past_covariates is not None or future_covariates is not None:
            raise NotImplementedError(
                "TimesFM 2.5 baseline wrapper is univariate; use TimesFM 3.0 for multivariate/covariate inputs."
            )
        if not contexts:
            raise ValueError("contexts must be non-empty")

        self._ensure_loaded(horizon)
        assert self._model is not None

        point_chunks: list[np.ndarray] = []
        quantile_chunks: list[np.ndarray] = []
        batch_size = max(1, int(self.cfg.batch_size))

        for start in range(0, len(contexts), batch_size):
            batch_inputs = [
                np.asarray(arr[-self.cfg.max_context :], dtype=np.float32)
                for arr in contexts[start : start + batch_size]
            ]
            point_fc, quantile_fc = self._model.forecast(
                horizon=horizon,
                inputs=batch_inputs,
            )
            point_arr = np.asarray(point_fc, dtype=np.float64)[:, :horizon]
            q_arr = np.asarray(quantile_fc, dtype=np.float64)[:, :horizon, :]

            # TimesFM 2.5 returns 10 quantile slots: index 0 = mean, indices 1..9 = 0.1..0.9 quantiles
            if q_arr.shape[-1] == 10:
                q_arr = q_arr[:, :, 1:10]
            elif q_arr.shape[-1] != len(QUANTILE_LEVELS):
                raise RuntimeError(
                    f"Unexpected quantile_forecast shape {q_arr.shape}; expected last dim 10 or {len(QUANTILE_LEVELS)}"
                )

            point_chunks.append(point_arr)
            quantile_chunks.append(q_arr)
            if self.on_batch_progress is not None:
                done = min(start + batch_size, len(contexts))
                self.on_batch_progress(done, len(contexts))

        return ForecastOutput(
            point=np.concatenate(point_chunks, axis=0),
            quantiles=np.concatenate(quantile_chunks, axis=0),
            quantile_levels=QUANTILE_LEVELS,
        )
