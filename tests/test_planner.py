from __future__ import annotations

from src.trading.planner import PlannerInputs, _build_holdings, _candidate_buckets


def test_planner_candidate_buckets_respect_toggles() -> None:
    etf_only = _candidate_buckets(PlannerInputs(etfs_only=True, include_crypto=False, include_defensive=True))
    assert "AAPL" not in etf_only["growth"]
    assert etf_only["crypto"] == []
    assert "GLD" in etf_only["defensive"]

    with_crypto = _candidate_buckets(PlannerInputs(etfs_only=False, include_crypto=True, include_defensive=False))
    assert "BTC-USD" in with_crypto["crypto"]
    assert with_crypto["defensive"] == ["SGOV"]


def test_build_holdings_allocates_exact_budget() -> None:
    fake_scored = {
        "SPY": {"price": 500.0, "stop_loss": 475.0, "target_price": 540.0, "trend": "Strong Uptrend", "proj_pct": 3.0},
        "GLD": {"price": 250.0, "stop_loss": 238.0, "target_price": 270.0, "trend": "Mild Uptrend", "proj_pct": 2.0},
        "SGOV": {"price": 100.0, "stop_loss": 99.5, "target_price": 101.0, "trend": "Sideways / Choppy", "proj_pct": 0.4},
    }
    holdings = _build_holdings({"SPY": 50.0, "GLD": 30.0, "SGOV": 20.0}, amount=1_000.0, scored=fake_scored)
    assert len(holdings) == 3
    assert abs(sum(h.dollars for h in holdings) - 1_000.0) < 0.05
    assert abs(sum(h.weight_pct for h in holdings) - 100.0) < 0.2
    spy_h = next(h for h in holdings if h.ticker == "SPY")
    assert spy_h.dollars == 500.0
    assert spy_h.shares == 1.0
