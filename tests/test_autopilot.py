from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from src.evaluation.prediction_ledger import LivePredictionLedger
from src.trading.autopilot_engine import (
    _manage_open_derivatives_positions,
    trigger_master_kill_switch,
)
from src.trading.autopilot_state import (
    AutopilotConfig,
    AutopilotStore,
    load_autopilot_config,
    save_autopilot_config,
)
from src.trading.derivatives_paper import DerivativesPaperJournal
from src.trading.market_shields import (
    evaluate_macro_calendar_shield,
    evaluate_model_drift_guard,
)
from src.trading.paper_broker import LocalPaperBroker


def test_autopilot_config_and_proposal_queue(tmp_path: Path) -> None:
    cfg_path = tmp_path / "ap_cfg.json"
    cfg = AutopilotConfig(mode="FULL_AUTO_PAPER", trailing_stop_pct=5.5, slippage_bps=10.0)
    save_autopilot_config(cfg, cfg_path)
    loaded = load_autopilot_config(cfg_path)
    assert loaded.mode == "FULL_AUTO_PAPER"
    assert loaded.trailing_stop_pct == 5.5
    assert loaded.slippage_bps == 10.0

    store = AutopilotStore(db_path=tmp_path / "ap.db")
    pid = store.queue_proposal(
        ticker="SPY",
        action="BUY",
        notional_dollars=250.0,
        price=550.0,
        stop_loss=525.0,
        take_profit=590.0,
        confluence_score=78.0,
        news_status="CLEAR",
        eli5_summary="Buy $250 of SPY.",
        rationale="Uptrend + TimesFM positive.",
    )
    pending = store.list_proposals("PENDING")
    assert len(pending) == 1
    assert int(pending.iloc[0]["id"]) == pid

    store.mark_proposal(pid, "APPROVED")
    assert store.list_proposals("PENDING").empty


def test_requeued_proposal_is_not_reported_as_new(tmp_path: Path) -> None:
    """Re-scans refresh a pending proposal; only the first queue (or one after a decision) is new."""
    store = AutopilotStore(db_path=tmp_path / "ap.db")
    args = ("AAPL", "BUY", 200.0, 200.0, 190.0, 220.0, 75.0, "CLEAR", "eli5", "test")

    assert store.has_pending_proposal("aapl", "buy") is False
    store.queue_proposal(*args)
    assert store.has_pending_proposal("AAPL", "BUY") is True

    # A re-scan supersedes the old row but the idea was already pending -> not new
    store.queue_proposal(*args)
    assert store.has_pending_proposal("AAPL", "BUY") is True
    assert len(store.list_proposals("PENDING")) == 1

    # Different action on same ticker is a separate idea
    assert store.has_pending_proposal("AAPL", "SELL") is False

    # Once decided, a fresh signal counts as new again
    pid = int(store.list_proposals("PENDING").iloc[0]["id"])
    store.mark_proposal(pid, "REJECTED")
    assert store.has_pending_proposal("AAPL", "BUY") is False


def test_macro_calendar_shield_detects_fomc_and_clear_days() -> None:
    fomc_rep = evaluate_macro_calendar_shield(ref_date=date(2026, 12, 9))
    assert fomc_rep.status == "HIGH_IMPACT"
    assert fomc_rep.size_multiplier == 0.50
    assert any("FOMC" in e for e in fomc_rep.upcoming_events)

    quiet_rep = evaluate_macro_calendar_shield(ref_date=date(2026, 11, 20))
    assert quiet_rep.status == "CLEAR"
    assert quiet_rep.size_multiplier == 1.0


def test_model_drift_guard_triggers_on_low_accuracy(tmp_path: Path) -> None:
    ledger = LivePredictionLedger(db_path=tmp_path / "led.db")
    # Warming up (<10 graded)
    warm = evaluate_model_drift_guard(ledger)
    assert warm.status == "WARMING_UP"
    assert warm.size_multiplier == 1.0

    # Insert 12 poor graded predictions (25% hit rate) directly to verify drift throttle
    with ledger._connect() as conn:
        for i in range(12):
            conn.execute(
                """
                INSERT INTO predictions (
                    created_at, ticker, origin_date, horizon_days, target_date,
                    spot_price, pred_mid, pred_lo10, pred_hi90, pred_return_pct,
                    source, status, actual_price, actual_return_pct, abs_error_pct,
                    direction_correct, inside_80_band
                ) VALUES ('2026-01-01', 'SPY', ?, 5, '2026-01-10', 500, 510, 495, 520, 2.0,
                          'test', 'GRADED', 490, -2.0, 4.0, ?, ?)
                """,
                (f"2026-01-{i+1:02d}", 1 if i < 3 else 0, 1 if i < 5 else 0),
            )
    drift = evaluate_model_drift_guard(ledger)
    assert drift.status == "DRIFT_WARNING"
    assert drift.size_multiplier == 0.50


def test_options_21dte_and_futures_stop_auto_exit(tmp_path: Path) -> None:
    cfg = AutopilotConfig(options_close_dte=21, fee_bps=0.0, slippage_bps=0.0)
    journal = DerivativesPaperJournal(db_path=tmp_path / "deriv.db")
    store = AutopilotStore(db_path=tmp_path / "ap.db")

    near_exp = (datetime.now(timezone.utc).date() + timedelta(days=14)).strftime("%Y-%m-%d")
    journal.open_position(
        asset_type="Options",
        plan_title="Plan A",
        ticker="SPY",
        strategy="Bull Put Spread (Credit)",
        direction="Bullish",
        legs_summary="Short $550P / Long $545P (Credit $1.20)",
        expiration=near_exp,
        contracts=1,
        entry_spot=570.0,
        capital_reserved=380.0,
        max_profit=120.0,
        max_loss=380.0,
        stop_level=548.0,
        target_level=585.0,
        management_rule="Close at 21 DTE.",
    )
    journal.open_position(
        asset_type="Futures",
        plan_title="Plan B",
        ticker="MES=F",
        strategy="Micro Futures",
        direction="LONG",
        legs_summary="LONG MES=F",
        expiration="Front-Month",
        contracts=1,
        entry_spot=5800.0,
        capital_reserved=1500.0,
        max_profit=1000.0,
        max_loss=500.0,
        stop_level=5700.0,
        target_level=6000.0,
        management_rule="Stop 5700.",
    )

    exits, notes = _manage_open_derivatives_positions(
        cfg, journal, store, price_cache={"SPY": 570.0, "MES=F": 5650.0}
    )
    assert exits == 2
    assert journal.list_positions(status="OPEN").empty
    assert len(journal.list_positions(status="CLOSED")) == 2
    assert any("21-DTE" in n for n in notes)
    assert any("Stop-Loss" in n for n in notes)


def test_master_kill_switch_pauses_cancels_and_flattens(tmp_path: Path) -> None:
    cfg_path = tmp_path / "ap_cfg.json"
    save_autopilot_config(AutopilotConfig(mode="FULL_AUTO_PAPER", send_discord_alerts=False), cfg_path)
    broker = LocalPaperBroker(db_path=tmp_path / "paper.db", default_cash=1_000.0)
    broker.execute_order("SPY", "BUY", 500.0, price=500.0, fee_bps=0.0, source="test", rationale="test")
    journal = DerivativesPaperJournal(db_path=tmp_path / "deriv.db")
    store = AutopilotStore(db_path=tmp_path / "ap.db")
    store.queue_proposal("AAPL", "BUY", 200.0, 200.0, 190.0, 220.0, 75.0, "CLEAR", "eli5", "test")

    acts = trigger_master_kill_switch(
        flatten_all_positions=True,
        reason="Unit test emergency stop",
        cfg_path=cfg_path,
        broker=broker,
        journal=journal,
        store=store,
    )
    after_cfg = load_autopilot_config(cfg_path)
    assert after_cfg.kill_switch_active is True
    assert after_cfg.mode == "PAUSED"
    assert store.list_proposals("PENDING").empty
    assert broker.get_positions_raw() == {}
    assert any("KILL-SWITCH ACTIVE" in a for a in acts)


def test_live_safety_locks_block_unarmed_overcap_and_daily_limit(tmp_path: Path) -> None:
    import pytest
    from src.trading.autopilot_engine import validate_live_order_safety

    store = AutopilotStore(db_path=tmp_path / "ap_live.db")

    # Lock 1: DEMO mode cannot pass LIVE validation
    with pytest.raises(RuntimeError, match="not LIVE"):
        validate_live_order_safety(AutopilotConfig(account_mode="DEMO", live_trading_armed=True), 100.0, store)

    # Lock 2: Disarmed LIVE blocks order
    with pytest.raises(RuntimeError, match="DISARMED"):
        validate_live_order_safety(AutopilotConfig(account_mode="LIVE", live_trading_armed=False), 100.0, store)

    # Lock 3: Per-order cap blocks oversized order
    cfg_armed = AutopilotConfig(
        account_mode="LIVE",
        live_trading_armed=True,
        max_live_order_dollars=250.0,
        max_live_daily_dollars=400.0,
    )
    with pytest.raises(RuntimeError, match="per-order LIVE cap"):
        validate_live_order_safety(cfg_armed, 300.0, store)

    # Valid order within caps passes
    validate_live_order_safety(cfg_armed, 250.0, store)

    # Lock 4: Daily spend cap blocks cumulative excess
    store.record_broker_execution("LIVE", "SPY", "BUY", 250.0, "ord-1")
    with pytest.raises(RuntimeError, match="Daily LIVE spend cap"):
        validate_live_order_safety(cfg_armed, 200.0, store)


def test_broker_keys_keep_demo_and_live_strictly_separated(tmp_path: Path) -> None:
    from src.trading.broker_bridge import (
        ALPACA_LIVE_URL,
        ALPACA_PAPER_URL,
        _alpaca_endpoint_and_headers,
        load_broker_keys,
        save_broker_keys,
    )

    kp = tmp_path / "keys.json"
    save_broker_keys(
        alpaca_demo_api_key="PK_DEMO",
        alpaca_demo_secret_key="SK_DEMO",
        alpaca_live_api_key="AK_LIVE",
        alpaca_live_secret_key="SK_LIVE",
        path=kp,
    )
    loaded = load_broker_keys(kp)
    assert loaded["alpaca_demo_api_key"] == "PK_DEMO"
    assert loaded["alpaca_live_api_key"] == "AK_LIVE"

    demo_url, demo_h = _alpaca_endpoint_and_headers("DEMO", kp)
    live_url, live_h = _alpaca_endpoint_and_headers("LIVE", kp)
    assert demo_url == ALPACA_PAPER_URL
    assert demo_h["APCA-API-KEY-ID"] == "PK_DEMO"
    assert live_url == ALPACA_LIVE_URL
    assert live_h["APCA-API-KEY-ID"] == "AK_LIVE"


def test_challenge_tracker_computes_days_return_and_alpha() -> None:
    from src.trading.challenge import ChallengeConfig, compute_live_challenge_status

    cfg = ChallengeConfig(
        start_date="2026-12-09",
        duration_days=30,
        end_date="2027-01-08",
        initial_capital=100_000.0,
        benchmark_ticker="SPY",
        benchmark_start_price=700.0,
    )
    st = compute_live_challenge_status(
        cfg=cfg,
        today_override=date(2026, 12, 19),
        equity_override=(104_000.0, 70_000.0),
        benchmark_price_override=714.0,
    )
    assert st.day_number == 11
    assert st.days_remaining == 20
    assert abs(st.return_pct - 4.0) < 1e-6
    assert abs(st.benchmark_return_pct - 2.0) < 1e-6
    assert abs(st.alpha_vs_benchmark_pct - 2.0) < 1e-6
    assert "BEATING" in st.verdict_plain


def test_parallel_challenges_multi_asset_evaluation(tmp_path: Path) -> None:
    from src.trading.parallel_challenges import ParallelChallengeStore, evaluate_all_challenges

    store = ParallelChallengeStore(db_path=tmp_path / "par.db")
    journal = DerivativesPaperJournal(db_path=tmp_path / "deriv.db")

    # 1. Stock basket challenge ($1,000 -> +10%)
    store.create_challenge(
        name="Stocks $1k",
        asset_class="STOCKS",
        tracking_mode="BASKET",
        discord_channel="stock_plans",
        duration_days=30,
        initial_capital=1_000.0,
        benchmark_ticker="SPY",
        benchmark_start_price=500.0,
        holdings=[{"ticker": "AAPL", "dollars": 1_000.0, "entry_price": 100.0, "shares": 10.0}],
        start_date_override="2026-12-09",
    )
    # 2. Options challenge ($1,000 -> +$150 realized = +15%)
    oid = journal.open_position("Options", "Opt", "NVDA", "Bear Put Spread", "Bearish", "Long $130P/Short $120P", "2027-01-15", 1, 130.0, 400.0, 600.0, 400.0, 135.0, 120.0, "rule")
    journal.close_position(oid, exit_spot=124.0, realized_pnl=150.0)
    store.create_challenge(
        name="Options $1k",
        asset_class="OPTIONS",
        tracking_mode="DERIV_IDS",
        discord_channel="options",
        duration_days=45,
        initial_capital=1_000.0,
        cash_reserve=600.0,
        benchmark_ticker="SPY",
        benchmark_start_price=500.0,
        deriv_ids=[oid],
        start_date_override="2026-12-09",
    )

    evals = evaluate_all_challenges(
        store=store,
        journal=journal,
        today_override=date(2026, 12, 14),
        price_cache={"SPY": 510.0, "AAPL": 110.0, "NVDA": 124.0},
    )
    assert len(evals) == 2
    by_name = {e.name: e for e in evals}
    assert abs(by_name["Stocks $1k"].return_pct - 10.0) < 1e-6
    assert abs(by_name["Stocks $1k"].alpha_vs_benchmark_pct - 8.0) < 1e-6  # SPY +2%
    assert abs(by_name["Options $1k"].return_pct - 15.0) < 1e-6
    assert by_name["Options $1k"].discord_channel == "options"
