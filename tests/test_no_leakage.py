from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.strategy import run_signal_backtest
from src.backtest.walk_forward import generate_causal_origins, run_walk_forward
from src.config import RegimeSpec, StrategyConfig, WalkForwardConfig
from src.data.targets import build_target_series
from src.evaluation.metrics import compute_forecast_metrics, pinball_loss
from src.models.baselines import MovingAverageDriftBaseline, RandomWalkBaseline


def _synthetic_ohlcv(n: int = 350, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    log_rets = rng.normal(0.0004, 0.012, size=n)
    close = 100.0 * np.exp(np.cumsum(log_rets))
    return pd.DataFrame(
        {
            "open": close * (1.0 - 0.001),
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": rng.integers(1_000_000, 5_000_000, size=n),
        },
        index=dates,
    )


def test_walk_forward_strictly_zero_lookahead() -> None:
    """Mutating any prices AFTER an origin date must produce bit-identical contexts & forecasts."""
    ohlcv_orig = _synthetic_ohlcv(n=320, seed=42)
    ohlcv_mut = ohlcv_orig.copy()

    # Corrupt everything after index 280 with extreme values
    ohlcv_mut.iloc[281:, ohlcv_mut.columns.get_loc("close")] *= 50.0

    wf_cfg = WalkForwardConfig(
        window_mode="rolling",
        context_length=100,
        horizon=5,
        step_size=5,
        min_train_length=100,
        regimes=[RegimeSpec(name="all", start="2019-01-01", end="2030-01-01")],
    )

    prep_orig = build_target_series(ohlcv_orig, ticker="TEST", target_type="log_return")
    prep_mut = build_target_series(ohlcv_mut, ticker="TEST", target_type="log_return")

    cutoff_date = ohlcv_orig.index[280]
    origins_orig = generate_causal_origins(prep_orig.target, wf_cfg, max_context=256)
    origins_mut = generate_causal_origins(prep_mut.target, wf_cfg, max_context=256)

    for o1, o2 in zip(origins_orig, origins_mut):
        if o1.origin_date <= cutoff_date:
            assert o1.origin_date == o2.origin_date
            np.testing.assert_array_equal(o1.context, o2.context)

    models = [
        RandomWalkBaseline("log_return", volatility_window=40),
        MovingAverageDriftBaseline("log_return", moving_average_window=20, volatility_window=40),
    ]
    preds_orig = run_walk_forward(prep_orig, models, wf_cfg, max_context=256)
    preds_mut = run_walk_forward(prep_mut, models, wf_cfg, max_context=256)

    # Every forecast whose origin_date <= cutoff_date must be identical regardless of future corruption
    p1 = preds_orig[preds_orig["origin_date"] <= cutoff_date].reset_index(drop=True)
    p2 = preds_mut[preds_mut["origin_date"] <= cutoff_date].reset_index(drop=True)
    assert len(p1) > 0
    assert (p1["origin_date"] < p1["target_date"]).all()
    np.testing.assert_allclose(p1["y_pred"].to_numpy(), p2["y_pred"].to_numpy(), rtol=0, atol=0)
    for q in ("q10", "q50", "q90"):
        np.testing.assert_allclose(p1[q].to_numpy(), p2[q].to_numpy(), rtol=0, atol=0)


def test_metrics_and_strategy_transaction_costs() -> None:
    ohlcv = _synthetic_ohlcv(n=260, seed=99)
    prep = build_target_series(ohlcv, ticker="TEST", target_type="log_return")
    wf_cfg = WalkForwardConfig(
        window_mode="expanding",
        context_length=80,
        horizon=5,
        step_size=5,
        min_train_length=80,
    )
    models = [MovingAverageDriftBaseline("log_return", moving_average_window=10, volatility_window=40)]
    preds = run_walk_forward(prep, models, wf_cfg, max_context=256)

    m = compute_forecast_metrics(preds)
    assert m["mae"] >= 0.0
    assert m["rmse"] >= m["mae"]
    assert 0.0 <= m["directional_accuracy"] <= 1.0
    assert 0.0 <= m["quantile_calibration_mae"] <= 1.0
    assert pinball_loss(np.array([1.0, 2.0]), np.array([1.0, 2.0]), 0.5) == 0.0

    bt_zero_cost = run_signal_backtest(
        preds, StrategyConfig(mode="long_short", signal_threshold=0.0, transaction_cost_bps=0.0)
    )
    bt_high_cost = run_signal_backtest(
        preds, StrategyConfig(mode="long_short", signal_threshold=0.0, transaction_cost_bps=25.0)
    )
    assert bt_high_cost.metrics["cum_return"] <= bt_zero_cost.metrics["cum_return"]
    assert bt_zero_cost.metrics["max_drawdown"] <= 0.0
