from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.vol_targeted import run_vol_targeted_backtest
from src.config import StrategyConfig
from src.trading.alerts import build_discord_suggestions_payload
from src.trading.paper_broker import LocalPaperBroker
from src.trading.signals import TradeSuggestion


def test_local_paper_broker_lifecycle_and_stops(tmp_path: Path) -> None:
    db = tmp_path / "test_paper.db"
    broker = LocalPaperBroker(db_path=db, default_cash=10_000.0)

    # Buy $2,000 of SPY at $500
    fill = broker.execute_order(
        ticker="SPY",
        side="BUY",
        notional_dollars=2_000.0,
        price=500.0,
        fee_bps=5.0,
        stop_loss=475.0,
        take_profit=540.0,
        source="approved",
        rationale="Unit test buy",
    )
    assert fill["shares"] == 4.0
    assert fill["fee"] == 1.0

    # Price rises to $525 -> +$100 unrealized gain
    snap = broker.get_snapshot({"SPY": 525.0}, record_history=True)
    assert abs(snap.cash - 7_999.0) < 1e-6
    assert abs(snap.invested_value - 2_100.0) < 1e-6
    assert abs(snap.total_equity - 10_099.0) < 1e-6

    # Price crashes below stop-loss ($470 <= $475) -> auto-exit triggers!
    hits = broker.check_and_execute_stops({"SPY": 470.0}, fee_bps=5.0)
    assert len(hits) == 1
    assert hits[0]["side"] == "SELL"
    assert broker.get_positions_raw() == {}

    orders = broker.get_order_history()
    assert len(orders) == 2
    assert set(orders["source"]) == {"approved", "stop_loss"}


def test_vol_targeted_backtest_is_causal_and_bounded() -> None:
    n = 120
    dates = pd.bdate_range("2024-01-02", periods=n)
    origins = dates - pd.offsets.BDay(1)
    rng = np.random.default_rng(123)
    log_rets = rng.normal(0.0005, 0.01, size=n)

    preds = pd.DataFrame(
        {
            "ticker": "SPY",
            "target_type": "log_return",
            "model": "timesfm_2p5",
            "origin_date": origins,
            "target_date": dates,
            "regime": "all",
            "y_pred": rng.normal(0.0002, 0.002, size=n),
            "q10": -0.015 * np.ones(n),
            "q90": 0.015 * np.ones(n),
            "realized_log_return": log_rets,
        }
    )

    res = run_vol_targeted_backtest(
        preds,
        StrategyConfig(mode="long_flat", transaction_cost_bps=5.0),
        target_annual_vol=0.12,
        max_leverage=1.0,
    )
    assert (res.daily["position"] >= 0.0).all()
    assert (res.daily["position"] <= 1.0 + 1e-9).all()
    assert res.metrics["max_drawdown"] <= 0.0
    assert np.isfinite(res.metrics["ann_sharpe"])


def test_discord_rich_embed_payload_structure() -> None:
    sample = TradeSuggestion(
        ticker="SPY",
        name="SPDR S&P 500 ETF",
        action="BUY",
        current_price=724.36,
        current_weight_pct=0.0,
        target_weight_pct=14.0,
        suggested_dollars=1400.0,
        suggested_shares=1.9327,
        estimated_fee=0.70,
        stop_loss_price=698.99,
        take_profit_price=767.28,
        confluence_score=72.0,
        trend="Mild Uptrend",
        predicted_vol_pct=13.5,
        projected_move_pct=0.85,
        reward_risk_ratio=1.25,
        earnings_warning="None",
        guardrail_status="PASS",
        can_execute=True,
        rationale="Score 72/100.",
        what_it_is="Tracks the 500 largest US public companies.",
        yahoo_url="https://finance.yahoo.com/quote/SPY/",
    )
    payload = build_discord_suggestions_payload(
        suggestions=[sample],
        equity=10_000.0,
        cash=10_000.0,
        drawdown_pct=0.0,
        mode_label="Paper Advisory",
    )
    assert payload["username"] == "Sentinel AI · Trade Desk"
    assert len(payload["embeds"]) == 1
    embed = payload["embeds"][0]
    assert embed["color"] == 0x10B981
    assert len(embed["fields"]) == 2
    assert "finance.yahoo.com/quote/SPY/" in embed["fields"][1]["value"]
