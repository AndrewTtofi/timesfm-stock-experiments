from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import RegimeSpec, WalkForwardConfig
from src.data.targets import PreparedSeries
from src.models.base import QUANTILE_LEVELS, BaseForecaster


@dataclass(frozen=True)
class WalkForwardOrigin:
    """Single walk-forward origin containing strictly causal history (<= origin_idx)."""

    origin_idx: int
    origin_date: pd.Timestamp
    context: np.ndarray
    last_observed: float


def assign_regime(ts: pd.Timestamp, regimes: list[RegimeSpec]) -> str:
    for r in regimes:
        if pd.Timestamp(r.start) <= ts <= pd.Timestamp(r.end):
            return r.name
    return "other"


def generate_causal_origins(
    series: pd.Series,
    wf_cfg: WalkForwardConfig,
    max_context: int,
) -> list[WalkForwardOrigin]:
    """Generate walk-forward origins where every context slice strictly ends at origin_idx."""
    values = series.to_numpy(dtype=np.float64, copy=True)
    dates = series.index
    n = len(values)

    first_origin = max(wf_cfg.min_train_length, wf_cfg.context_length) - 1
    if wf_cfg.window_mode == "expanding":
        first_origin = max(wf_cfg.min_train_length, 1) - 1

    origins: list[WalkForwardOrigin] = []
    origin_idx = first_origin
    while origin_idx + wf_cfg.horizon < n:
        if wf_cfg.window_mode == "rolling":
            win_len = min(wf_cfg.context_length, max_context)
            start_idx = max(0, origin_idx - win_len + 1)
        else:
            start_idx = max(0, origin_idx - max_context + 1)

        # Strictly causal copy: indices [start_idx .. origin_idx] inclusive; zero access to > origin_idx
        ctx = values[start_idx : origin_idx + 1].copy()
        origins.append(
            WalkForwardOrigin(
                origin_idx=origin_idx,
                origin_date=dates[origin_idx],
                context=ctx,
                last_observed=float(ctx[-1]),
            )
        )
        origin_idx += wf_cfg.step_size

    return origins


def run_walk_forward(
    prepared: PreparedSeries,
    models: list[BaseForecaster],
    wf_cfg: WalkForwardConfig,
    max_context: int,
) -> pd.DataFrame:
    """Execute strict zero-lookahead walk-forward evaluation across one or more forecasters."""
    origins = generate_causal_origins(prepared.target, wf_cfg, max_context=max_context)
    if not origins:
        raise ValueError(
            f"No walk-forward origins generated for {prepared.ticker} "
            f"(len={len(prepared.target)}, context={wf_cfg.context_length}, horizon={wf_cfg.horizon})"
        )

    contexts = [o.context for o in origins]
    target_vals = prepared.target.to_numpy(dtype=np.float64)
    log_ret_vals = prepared.daily_log_return.to_numpy(dtype=np.float64)
    dates = prepared.target.index

    records: list[dict[str, object]] = []
    q_col_names = [f"q{int(round(q * 100)):02d}" for q in QUANTILE_LEVELS]

    for model in models:
        forecast = model.predict_batch(contexts=contexts, horizon=wf_cfg.horizon)

        for i, origin in enumerate(origins):
            for h_idx in range(wf_cfg.horizon):
                tgt_idx = origin.origin_idx + 1 + h_idx
                tgt_date = dates[tgt_idx]
                assert origin.origin_date < tgt_date, "Look-ahead violation detected!"

                row: dict[str, object] = {
                    "ticker": prepared.ticker,
                    "target_type": prepared.target_type,
                    "model": model.name,
                    "origin_date": origin.origin_date,
                    "target_date": tgt_date,
                    "horizon_step": h_idx + 1,
                    "regime": assign_regime(tgt_date, wf_cfg.regimes),
                    "last_observed": origin.last_observed,
                    "y_true": float(target_vals[tgt_idx]),
                    "realized_log_return": float(log_ret_vals[tgt_idx]),
                    "y_pred": float(forecast.point[i, h_idx]),
                }
                for q_i, col in enumerate(q_col_names):
                    row[col] = float(forecast.quantiles[i, h_idx, q_i])
                records.append(row)

    return pd.DataFrame.from_records(records)
