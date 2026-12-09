from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.prediction_ledger import LivePredictionLedger
from src.evaluation.significance import (
    block_bootstrap_sharpe_diff,
    compute_ewma_baseline_predictions,
    diebold_mariano_test,
)


def test_diebold_mariano_detects_clear_improvement() -> None:
    rng = np.random.default_rng(7)
    loss_base = 0.015 + rng.normal(0.0, 0.002, size=500)
    loss_good = 0.012 + rng.normal(0.0, 0.002, size=500)

    res = diebold_mariano_test(loss_good, loss_base, max_lag=4)
    assert float(res["dm_stat"]) > 5.0
    assert float(res["p_value"]) < 0.001
    assert "Statistically Better" in str(res["verdict"])


def test_ewma_baseline_and_bootstrap_sharpe() -> None:
    n = 150
    dates = pd.bdate_range("2024-01-02", periods=n)
    rng = np.random.default_rng(11)
    y = rng.normal(0.0, 0.012, size=n)

    df = pd.DataFrame(
        {
            "ticker": "SPY",
            "target_type": "log_return",
            "origin_date": dates - pd.offsets.BDay(1),
            "target_date": dates,
            "regime": "all",
            "y_true": y,
            "realized_log_return": y,
        }
    )
    ewma = compute_ewma_baseline_predictions(df, lam=0.94)
    assert len(ewma) == n
    assert (ewma["q10"] < ewma["q50"]).all()
    assert (ewma["q50"] < ewma["q90"]).all()

    boot = block_bootstrap_sharpe_diff(y + 0.001, y, block_size=15, n_boot=300)
    assert np.isfinite(float(boot["sharpe_diff"]))
    assert 0.0 <= float(boot["p_value"]) <= 1.0


def test_live_prediction_ledger_logging_and_grading(tmp_path: Path) -> None:
    db = tmp_path / "ledger.db"
    ledger = LivePredictionLedger(db_path=db)

    # Log a past prediction whose target_date has already matured
    ledger.log_prediction(
        ticker="SPY",
        origin_date="2025-01-02",
        horizon_days=5,
        spot_price=500.0,
        pred_mid=508.0,
        pred_lo10=490.0,
        pred_hi90=520.0,
        source="unit_test",
    )

    def _fake_prices(_sym: str) -> pd.Series:
        idx = pd.bdate_range("2025-01-02", periods=15)
        vals = np.linspace(500.0, 514.0, len(idx))
        return pd.Series(vals, index=idx)

    graded = ledger.grade_due_predictions(price_fetcher=_fake_prices)
    assert graded == 1
    sc = ledger.get_scorecard()
    assert sc["total"] == 1
    assert sc["graded"] == 1
    assert sc["hit_rate_pct"] == 100.0
    assert sc["band_80_pct"] == 100.0
