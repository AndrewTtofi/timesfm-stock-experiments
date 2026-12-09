from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ExperimentMetaConfig:
    name: str = "timesfm_2p5_daily_log_returns"
    seed: int = 42
    output_dir: str = "outputs"


@dataclass
class DataConfig:
    tickers: list[str] = field(default_factory=lambda: ["SPY", "QQQ", "AAPL"])
    start_date: str = "2015-01-01"
    end_date: str | None = None
    cache_dir: str = "data"
    use_cache: bool = True
    auto_adjust: bool = True


@dataclass
class TargetConfig:
    type: str = "log_return"  # "log_return" | "close" | "realized_vol"
    realized_vol_window: int = 20


@dataclass
class ModelConfig:
    name: str = "timesfm_2p5"  # "timesfm_2p5" | "timesfm_3p0"
    repo_id: str = "google/timesfm-2.5-200m-pytorch"
    max_context: int = 512
    max_horizon: int = 32
    normalize_inputs: bool = True
    use_continuous_quantile_head: bool = True
    force_flip_invariance: bool = True
    infer_is_positive: bool = False
    fix_quantile_crossing: bool = True
    torch_compile: bool = False
    batch_size: int = 32


@dataclass
class BaselinesConfig:
    moving_average_window: int = 20
    volatility_window: int = 60


@dataclass
class RegimeSpec:
    name: str
    start: str
    end: str


@dataclass
class WalkForwardConfig:
    window_mode: str = "rolling"  # "rolling" | "expanding"
    context_length: int = 256
    horizon: int = 5
    step_size: int = 5
    min_train_length: int = 256
    regimes: list[RegimeSpec] = field(default_factory=list)


@dataclass
class StrategyConfig:
    mode: str = "long_flat"  # "long_flat" | "long_short"
    signal_threshold: float = 0.0
    transaction_cost_bps: float = 5.0
    annualization_factor: int = 252


@dataclass
class AppConfig:
    experiment: ExperimentMetaConfig
    data: DataConfig
    target: TargetConfig
    model: ModelConfig
    baselines: BaselinesConfig
    walk_forward: WalkForwardConfig
    strategy: StrategyConfig


def _from_dict(cls: type, data: dict[str, Any] | None) -> Any:
    return cls(**(data or {}))


def load_config(path: str | Path) -> AppConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    wf_raw = dict(raw.get("walk_forward") or {})
    regimes = [RegimeSpec(**r) for r in wf_raw.pop("regimes", [])]
    wf_cfg = WalkForwardConfig(**wf_raw, regimes=regimes)

    cfg = AppConfig(
        experiment=_from_dict(ExperimentMetaConfig, raw.get("experiment")),
        data=_from_dict(DataConfig, raw.get("data")),
        target=_from_dict(TargetConfig, raw.get("target")),
        model=_from_dict(ModelConfig, raw.get("model")),
        baselines=_from_dict(BaselinesConfig, raw.get("baselines")),
        walk_forward=wf_cfg,
        strategy=_from_dict(StrategyConfig, raw.get("strategy")),
    )

    valid_targets = {"log_return", "close", "realized_vol"}
    if cfg.target.type not in valid_targets:
        raise ValueError(f"Unsupported target.type={cfg.target.type!r}; choose from {valid_targets}")
    if cfg.walk_forward.window_mode not in {"rolling", "expanding"}:
        raise ValueError(f"Unsupported window_mode={cfg.walk_forward.window_mode!r}")
    if cfg.strategy.mode not in {"long_flat", "long_short"}:
        raise ValueError(f"Unsupported strategy.mode={cfg.strategy.mode!r}")

    return cfg
