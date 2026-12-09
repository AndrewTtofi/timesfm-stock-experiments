from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.trading.autopilot_state import AutopilotConfig, AutopilotStore
from src.trading.derivatives_paper import DerivativesPaperJournal
from src.trading.paper_broker import LocalPaperBroker
from src.trading.stop_simulator import replay_missed_stops_and_targets


def _make_bars(rows: list[tuple[str, float, float, float, float]]) -> pd.DataFrame:
    idx = pd.to_datetime([r[0] for r in rows], utc=True)
    return pd.DataFrame(
        {
            "open": [r[1] for r in rows],
            "high": [r[2] for r in rows],
            "low": [r[3] for r in rows],
            "close": [r[4] for r in rows],
        },
        index=idx,
    )


def test_offline_stop_replay_catches_intraday_dip_and_gap_down(tmp_path: Path) -> None:
    broker = LocalPaperBroker(db_path=tmp_path / "paper.db", default_cash=2_000.0)
    broker.execute_order("AAPL", "BUY", 1_000.0, price=100.0, fee_bps=0.0, stop_loss=95.0, take_profit=120.0, source="test", rationale="test")
    broker.execute_order("MSFT", "BUY", 1_000.0, price=200.0, fee_bps=0.0, stop_loss=190.0, take_profit=230.0, source="test", rationale="test")

    def fake_fetcher(sym: str, opened_ts: pd.Timestamp) -> pd.DataFrame:
        t1 = (opened_ts + pd.Timedelta(hours=2)).isoformat()
        t2 = (opened_ts + pd.Timedelta(hours=4)).isoformat()
        if sym == "AAPL":
            # Intraday dip hits 94.0 (below 95.0 stop) even though bar closes back at 99.0!
            return _make_bars([(t1, 99.0, 100.5, 94.0, 99.0), (t2, 99.5, 104.0, 99.0, 103.0)])
        # MSFT gaps down at open to 184.0 (below 190.0 stop) -> must fill realistically at 184.0!
        return _make_bars([(t1, 184.0, 186.0, 183.0, 185.0)])

    cfg = AutopilotConfig(trailing_stop_pct=0.0, fee_bps=0.0, slippage_bps=0.0)
    res = replay_missed_stops_and_targets(
        cfg,
        broker=broker,
        journal=DerivativesPaperJournal(db_path=tmp_path / "deriv.db"),
        store=AutopilotStore(db_path=tmp_path / "ap.db"),
        bars_fetcher=fake_fetcher,
    )
    assert res.stock_stops_filled == 2
    assert broker.get_positions_raw() == {}

    orders = broker.get_order_history(limit=20)
    aapl_sell = orders[(orders["ticker"] == "AAPL") & (orders["side"] == "SELL")].iloc[0]
    msft_sell = orders[(orders["ticker"] == "MSFT") & (orders["side"] == "SELL")].iloc[0]
    assert abs(float(aapl_sell["price"]) - 95.0) < 1e-6
    assert abs(float(msft_sell["price"]) - 184.0) < 1e-6  # Gap-down fill!


def test_offline_trailing_stop_ratchets_up_then_triggers(tmp_path: Path) -> None:
    broker = LocalPaperBroker(db_path=tmp_path / "paper.db", default_cash=1_000.0)
    broker.execute_order("NVDA", "BUY", 1_000.0, price=100.0, fee_bps=0.0, stop_loss=92.0, take_profit=150.0, source="test", rationale="test")

    def fake_fetcher(sym: str, opened_ts: pd.Timestamp) -> pd.DataFrame:
        t1 = (opened_ts + pd.Timedelta(days=1)).isoformat()
        t2 = (opened_ts + pd.Timedelta(days=2)).isoformat()
        # Day 1 rallies to 120 -> 5% trailing stop ratchets up from 92 to 114!
        # Day 2 dips to 112 -> triggers the ratcheted 114 trailing stop and locks in +14% profit!
        return _make_bars([(t1, 102.0, 120.0, 101.0, 118.0), (t2, 117.0, 118.0, 112.0, 113.0)])

    cfg = AutopilotConfig(trailing_stop_pct=5.0, fee_bps=0.0, slippage_bps=0.0)
    res = replay_missed_stops_and_targets(
        cfg,
        broker=broker,
        journal=DerivativesPaperJournal(db_path=tmp_path / "deriv.db"),
        store=AutopilotStore(db_path=tmp_path / "ap.db"),
        bars_fetcher=fake_fetcher,
    )
    assert res.stock_stops_filled == 1
    sell_row = broker.get_order_history(limit=10).iloc[0]
    assert sell_row["side"] == "SELL"
    assert abs(float(sell_row["price"]) - 114.0) < 1e-6


def test_offline_futures_short_stop_replay(tmp_path: Path) -> None:
    journal = DerivativesPaperJournal(db_path=tmp_path / "deriv.db")
    journal.open_position(
        asset_type="Futures",
        plan_title="Plan C",
        ticker="MCL=F",
        strategy="Micro Futures",
        direction="SHORT",
        legs_summary="SHORT MCL=F @ $70.00",
        expiration="Front-Month",
        contracts=1.0,
        entry_spot=70.0,
        capital_reserved=750.0,
        max_profit=500.0,
        max_loss=300.0,
        stop_level=73.0,
        target_level=65.0,
        management_rule="Stop 73.00",
    )

    def fake_fetcher(sym: str, opened_ts: pd.Timestamp) -> pd.DataFrame:
        t1 = (opened_ts + pd.Timedelta(hours=3)).isoformat()
        # Spike hits 74.0 (breaches 73.0 SHORT stop) -> closed @ 73.0 = -$300 (100 bbl * -$3)
        return _make_bars([(t1, 71.0, 74.0, 70.5, 71.5)])

    cfg = AutopilotConfig(fee_bps=0.0, slippage_bps=0.0)
    res = replay_missed_stops_and_targets(
        cfg,
        broker=LocalPaperBroker(db_path=tmp_path / "paper.db"),
        journal=journal,
        store=AutopilotStore(db_path=tmp_path / "ap.db"),
        bars_fetcher=fake_fetcher,
    )
    assert res.deriv_closed == 1
    closed = journal.list_positions(status="CLOSED").iloc[0]
    assert abs(float(closed["exit_spot"]) - 73.0) < 1e-6
    assert abs(float(closed["realized_pnl"]) - (-300.0)) < 1e-6
