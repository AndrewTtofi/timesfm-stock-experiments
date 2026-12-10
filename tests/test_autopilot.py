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


def test_options_21dte_and_futures_stop_auto_exit(tmp_path: Path, monkeypatch) -> None:
    import src.trading.live_tracker as lt

    # Keep unit test deterministic offline (avoid live Yahoo option chains overriding synthetic strikes)
    monkeypatch.setattr(lt.yf, "Ticker", lambda _t: (_ for _ in ()).throw(RuntimeError("offline test")))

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


def test_extract_pending_order_symbols_distinguishes_entries_from_bracket_exits() -> None:
    from src.trading.broker_bridge import extract_pending_order_symbols

    open_orders = [
        {"symbol": "AAPL", "side": "buy", "type": "market", "status": "accepted"},
        {"symbol": "sgov", "side": "buy", "type": "limit", "status": "new"},
        # Protective bracket exit legs on existing holdings must NOT block future SELL signals
        {"symbol": "AAPL", "side": "sell", "type": "limit", "status": "new"},
        {"symbol": "AAPL", "side": "sell", "type": "stop", "status": "held"},
        # Active pending market SELL must block duplicate SELL
        {"symbol": "QQQ", "side": "sell", "type": "market", "status": "accepted"},
    ]
    buys, sells = extract_pending_order_symbols(open_orders)
    assert buys == {"AAPL", "SGOV"}
    assert sells == {"QQQ"}


def test_us_equity_market_hours_fallback() -> None:
    from src.trading.autopilot_engine import _is_us_equity_market_open_fallback

    # Thursday 2026-12-10 06:22 UTC = 01:22 ET (closed)
    assert _is_us_equity_market_open_fallback(datetime(2026, 12, 10, 6, 22, tzinfo=timezone.utc)) is False
    # Thursday 2026-12-10 15:00 UTC = 10:00 ET (open)
    assert _is_us_equity_market_open_fallback(datetime(2026, 12, 10, 15, 0, tzinfo=timezone.utc)) is True
    # Thursday 2026-12-10 21:05 UTC = 16:05 ET (closed)
    assert _is_us_equity_market_open_fallback(datetime(2026, 12, 10, 21, 5, tzinfo=timezone.utc)) is False
    # Saturday 2026-12-12 16:00 UTC = 11:00 ET (weekend closed)
    assert _is_us_equity_market_open_fallback(datetime(2026, 12, 12, 16, 0, tzinfo=timezone.utc)) is False


def test_autopilot_blocks_off_hours_and_duplicate_pending_alpaca_orders(tmp_path: Path, monkeypatch) -> None:
    import src.trading.autopilot_engine as ae
    from src.trading.market_shields import DriftGuardReport, MacroShieldReport, VixRegimeReport
    from src.trading.signals import TradeSuggestion

    broker = LocalPaperBroker(db_path=tmp_path / "paper.db", default_cash=100_000.0)
    journal = DerivativesPaperJournal(db_path=tmp_path / "deriv.db")
    ledger = LivePredictionLedger(db_path=tmp_path / "led.db")
    store = AutopilotStore(db_path=tmp_path / "ap.db")

    cfg = AutopilotConfig(
        account_mode="DEMO",
        mode="FULL_AUTO_PAPER",
        use_alpaca_paper=True,
        send_discord_alerts=False,
        enable_news_shield=False,
        enable_macro_shield=False,
        enable_drift_guard=False,
        universe=["AAPL", "SPY"],
    )

    monkeypatch.setattr(ae, "evaluate_vix_regime", lambda: VixRegimeReport(15.0, 4.0, "CALM_BULL", 1.0, "calm"))
    monkeypatch.setattr(ae, "evaluate_macro_calendar_shield", lambda: MacroShieldReport("CLEAR", 1.0, [], "clear"))
    monkeypatch.setattr(ae, "evaluate_model_drift_guard", lambda _led: DriftGuardReport("HEALTHY", 20, 60.0, 80.0, 1.0, "ok"))
    monkeypatch.setattr(ae, "replay_missed_stops_and_targets", lambda *a, **kw: type("R", (), {"trailing_stops_ratcheted": 0, "stock_stops_filled": 0, "stock_targets_filled": 0, "deriv_closed": 0, "events": []})())
    monkeypatch.setattr(
        ae,
        "get_alpaca_account_info",
        lambda _mode: {"equity": 100_000.0, "day_pnl_pct": 0.0, "positions": []},
    )

    fake_sigs = [
        TradeSuggestion(
            ticker="AAPL", name="Apple", action="BUY", current_price=200.0,
            current_weight_pct=0.0, target_weight_pct=10.0, suggested_dollars=3_000.0,
            suggested_shares=15.0, estimated_fee=1.5, stop_loss_price=190.0,
            take_profit_price=220.0, confluence_score=90.0, trend="Uptrend",
            predicted_vol_pct=20.0, projected_move_pct=5.0, reward_risk_ratio=2.0,
            earnings_warning="", guardrail_status="PASS", can_execute=True,
            rationale="test", what_it_is="Apple", yahoo_url="",
        ),
        TradeSuggestion(
            ticker="SPY", name="S&P 500", action="BUY", current_price=500.0,
            current_weight_pct=0.0, target_weight_pct=10.0, suggested_dollars=3_000.0,
            suggested_shares=6.0, estimated_fee=1.5, stop_loss_price=485.0,
            take_profit_price=530.0, confluence_score=85.0, trend="Uptrend",
            predicted_vol_pct=15.0, projected_move_pct=4.0, reward_risk_ratio=2.0,
            earnings_warning="", guardrail_status="PASS", can_execute=True,
            rationale="test", what_it_is="SPY", yahoo_url="",
        ),
    ]
    monkeypatch.setattr(ae, "generate_trade_suggestions", lambda **kw: (fake_sigs, {}))

    submitted: list[tuple[str, str]] = []
    monkeypatch.setattr(
        ae,
        "submit_alpaca_order",
        lambda **kw: (submitted.append((kw["ticker"], kw["side"])), {"id": f"ord-{kw['ticker']}"})[1],
    )

    # 1. Market CLOSED -> zero orders submitted
    monkeypatch.setattr(ae, "get_alpaca_market_clock", lambda _mode: {"is_open": False, "next_open": "2026-12-10T09:30:00-05:00"})
    res_closed = ae.run_autopilot_cycle(forecaster=None, cfg=cfg, broker=broker, journal=journal, ledger=ledger, store=store)
    assert res_closed.market_open is False
    assert res_closed.auto_trades_executed == 0
    assert submitted == []

    # 2. Market OPEN + AAPL already has a pending BUY order -> skip AAPL, submit only SPY
    monkeypatch.setattr(ae, "get_alpaca_market_clock", lambda _mode: {"is_open": True, "next_open": ""})
    monkeypatch.setattr(
        ae,
        "get_alpaca_open_orders",
        lambda _mode: [{"symbol": "AAPL", "side": "buy", "type": "market", "status": "accepted"}],
    )
    res_open = ae.run_autopilot_cycle(forecaster=None, cfg=cfg, broker=broker, journal=journal, ledger=ledger, store=store)
    assert res_open.market_open is True
    assert res_open.skipped_pending_orders == 1
    assert res_open.auto_trades_executed == 1
    assert submitted == [("SPY", "BUY")]

    # 3. Fail-closed if Alpaca open-orders endpoint errors -> submit nothing & record error
    submitted.clear()
    monkeypatch.setattr(ae, "get_alpaca_open_orders", lambda _mode: (_ for _ in ()).throw(RuntimeError("network down")))
    res_err = ae.run_autopilot_cycle(forecaster=None, cfg=cfg, broker=broker, journal=journal, ledger=ledger, store=store)
    assert res_err.auto_trades_executed == 0
    assert res_err.skipped_pending_orders == 2
    assert res_err.execution_errors == 1
    assert "1 errors" in res_err.summary
    assert submitted == []


def test_autopilot_cycle_outputs_for_every_scenario(tmp_path: Path, monkeypatch) -> None:
    """Verify summary, SQLite CYCLE log, counters, and Discord embeds across all cycle scenarios."""
    import src.trading.autopilot_engine as ae
    from src.trading.market_shields import DriftGuardReport, MacroShieldReport, VixRegimeReport
    from src.trading.signals import TradeSuggestion

    def _make_sig(ticker: str, action: str = "BUY", dollars: float = 3_000.0) -> TradeSuggestion:
        return TradeSuggestion(
            ticker=ticker, name=ticker, action=action, current_price=200.0,
            current_weight_pct=0.0, target_weight_pct=10.0, suggested_dollars=dollars,
            suggested_shares=dollars / 200.0, estimated_fee=1.5, stop_loss_price=190.0,
            take_profit_price=220.0, confluence_score=88.0, trend="Uptrend",
            predicted_vol_pct=18.0, projected_move_pct=5.0, reward_risk_ratio=2.0,
            earnings_warning="", guardrail_status="PASS", can_execute=True,
            rationale="test", what_it_is=ticker, yahoo_url="",
        )

    discord_calls: list[dict] = []

    def _fake_send(plain: str, channel: str = "autopilot", discord_payload: dict | None = None):
        discord_calls.append({"plain": plain, "channel": channel, "payload": discord_payload})
        return ["ok"]

    monkeypatch.setattr(ae, "send_alert_message", _fake_send)
    monkeypatch.setattr(ae, "evaluate_vix_regime", lambda: VixRegimeReport(15.0, 4.0, "CALM_BULL", 1.0, "calm"))
    monkeypatch.setattr(ae, "evaluate_macro_calendar_shield", lambda: MacroShieldReport("CLEAR", 1.0, [], "clear"))
    monkeypatch.setattr(ae, "evaluate_model_drift_guard", lambda _led: DriftGuardReport("HEALTHY", 20, 60.0, 80.0, 1.0, "ok"))
    monkeypatch.setattr(ae, "save_autopilot_config", lambda _c: None)
    monkeypatch.setattr(ae, "get_alpaca_account_info", lambda _m: {"equity": 100_000.0, "day_pnl_pct": 0.0, "positions": []})
    monkeypatch.setattr(ae, "get_alpaca_open_orders", lambda _m: [])

    def _empty_replay(*a, **kw):
        return type("R", (), {"trailing_stops_ratcheted": 0, "stock_stops_filled": 0, "stock_targets_filled": 0, "deriv_closed": 0, "events": []})()

    monkeypatch.setattr(ae, "replay_missed_stops_and_targets", _empty_replay)
    monkeypatch.setattr(ae, "_manage_open_derivatives_positions", lambda *a, **kw: (0, []))

    def _fresh_env(name: str):
        d = tmp_path / name
        d.mkdir()
        return (
            LocalPaperBroker(db_path=d / "paper.db", default_cash=100_000.0),
            DerivativesPaperJournal(db_path=d / "deriv.db"),
            LivePredictionLedger(db_path=d / "led.db"),
            AutopilotStore(db_path=d / "ap.db"),
        )

    # --- Scenario 1: Daily-loss circuit-breaker trips -> critical Discord alert on BOTH autopilot & market_alerts ---
    discord_calls.clear()
    bk, dj, led, st = _fresh_env("s1")
    monkeypatch.setattr(ae, "get_alpaca_market_clock", lambda _m: {"is_open": True, "next_open": ""})
    monkeypatch.setattr(
        bk,
        "get_snapshot",
        lambda *_a, **_kw: type("S", (), {"total_equity": 95_000.0, "positions": {}, "daily_pnl_pct": -5.0, "drawdown_pct": -5.0})(),
    )
    cfg = AutopilotConfig(mode="FULL_AUTO_PAPER", use_alpaca_paper=True, send_discord_alerts=True, daily_loss_limit_pct=2.5)
    r1 = ae.run_autopilot_cycle(forecaster=None, cfg=cfg, broker=bk, journal=dj, ledger=led, store=st)
    assert r1.circuit_breaker_tripped is True
    assert r1.kill_switch_active is True
    assert r1.mode == "PAUSED"
    assert "CIRCUIT-BREAKER TRIPPED" in r1.summary
    assert {c["channel"] for c in discord_calls} == {"autopilot", "market_alerts"}
    assert discord_calls[0]["payload"]["embeds"][0]["color"] == 0xEF4444

    # --- Scenario 2: PAUSED + Market CLOSED + offline AND live deriv exits accumulate (+=) & alert Discord ---
    discord_calls.clear()
    bk, dj, led, st = _fresh_env("s2")
    monkeypatch.setattr(ae, "get_alpaca_market_clock", lambda _m: {"is_open": False, "next_open": "09:30 ET"})
    monkeypatch.setattr(
        ae,
        "replay_missed_stops_and_targets",
        lambda *a, **kw: type("R", (), {"trailing_stops_ratcheted": 1, "stock_stops_filled": 1, "stock_targets_filled": 0, "deriv_closed": 2, "events": ["OFFLINE EXIT SPY"]})(),
    )
    monkeypatch.setattr(ae, "_manage_open_derivatives_positions", lambda *a, **kw: (1, ["LIVE DERIV EXIT QQQ"]))
    cfg2 = AutopilotConfig(mode="PAUSED", use_alpaca_paper=True, send_discord_alerts=True)
    r2 = ae.run_autopilot_cycle(forecaster=None, cfg=cfg2, broker=bk, journal=dj, ledger=led, store=st)
    assert r2.market_open is False
    assert r2.stock_exits_triggered == 1
    assert r2.deriv_exits_triggered == 3  # 2 offline + 1 live (must accumulate, not overwrite!)
    assert "4 exits" in r2.summary
    assert "Market CLOSED" in r2.summary
    assert len(discord_calls) == 1
    assert "OFFLINE EXIT SPY" in discord_calls[0]["payload"]["embeds"][0]["description"]
    assert "LIVE DERIV EXIT QQQ" in discord_calls[0]["payload"]["embeds"][0]["description"]

    # Reset replay/deriv mocks for remaining scenarios
    monkeypatch.setattr(ae, "replay_missed_stops_and_targets", _empty_replay)
    monkeypatch.setattr(ae, "_manage_open_derivatives_positions", lambda *a, **kw: (0, []))

    # --- Scenario 3: FULL_AUTO_PAPER + Market CLOSED + 0 exits -> quiet on Discord, accurate summary ---
    discord_calls.clear()
    bk, dj, led, st = _fresh_env("s3")
    cfg3 = AutopilotConfig(mode="FULL_AUTO_PAPER", use_alpaca_paper=True, send_discord_alerts=True)
    r3 = ae.run_autopilot_cycle(forecaster=None, cfg=cfg3, broker=bk, journal=dj, ledger=led, store=st)
    assert r3.market_open is False
    assert r3.auto_trades_executed == 0
    assert "Market CLOSED" in r3.summary
    assert "skipping auto-execution" in r3.summary
    assert discord_calls == []

    # --- Scenario 4: FULL_AUTO_PAPER + Market OPEN + Order rejection -> error counted & Discord alerted ---
    discord_calls.clear()
    bk, dj, led, st = _fresh_env("s4")
    monkeypatch.setattr(ae, "get_alpaca_market_clock", lambda _m: {"is_open": True, "next_open": ""})
    monkeypatch.setattr(ae, "generate_trade_suggestions", lambda **kw: ([_make_sig("NVDA")], {}))
    monkeypatch.setattr(ae, "submit_alpaca_order", lambda **kw: (_ for _ in ()).throw(RuntimeError("insufficient buying power")))
    cfg4 = AutopilotConfig(mode="FULL_AUTO_PAPER", use_alpaca_paper=True, send_discord_alerts=True, enable_news_shield=False)
    r4 = ae.run_autopilot_cycle(forecaster=None, cfg=cfg4, broker=bk, journal=dj, ledger=led, store=st)
    assert r4.auto_trades_executed == 0
    assert r4.execution_errors == 1
    assert "1 errors" in r4.summary
    assert any("AUTO-EXEC ERROR BUY NVDA" in a for a in r4.actions_taken)
    assert len(discord_calls) == 1
    assert discord_calls[0]["payload"]["embeds"][0]["color"] == 0xEF4444

    # --- Scenario 5: CO_PILOT queues new proposal (alerts Discord), then re-scan stays quiet ---
    discord_calls.clear()
    bk, dj, led, st = _fresh_env("s5")
    monkeypatch.setattr(ae, "generate_trade_suggestions", lambda **kw: ([_make_sig("AAPL")], {}))
    cfg5 = AutopilotConfig(mode="CO_PILOT", use_alpaca_paper=True, send_discord_alerts=True, enable_news_shield=False)
    r5a = ae.run_autopilot_cycle(forecaster=None, cfg=cfg5, broker=bk, journal=dj, ledger=led, store=st)
    assert r5a.proposals_queued == 1 and r5a.new_proposals == 1
    assert "1 queued (1 new)" in r5a.summary
    assert len(discord_calls) == 1

    discord_calls.clear()
    r5b = ae.run_autopilot_cycle(forecaster=None, cfg=cfg5, broker=bk, journal=dj, ledger=led, store=st)
    assert r5b.proposals_queued == 1 and r5b.new_proposals == 0
    assert "1 queued (0 new)" in r5b.summary
    assert discord_calls == []

    # --- Scenario 6: LIVE account safety lock never auto-executes, plus >8 actions overflow formatting ---
    discord_calls.clear()
    bk, dj, led, st = _fresh_env("s6")
    many_sigs = [_make_sig(f"T{i}") for i in range(10)]
    monkeypatch.setattr(ae, "generate_trade_suggestions", lambda **kw: (many_sigs, {}))
    cfg6 = AutopilotConfig(account_mode="LIVE", mode="FULL_AUTO_PAPER", use_alpaca_paper=True, send_discord_alerts=True, enable_news_shield=False)
    r6 = ae.run_autopilot_cycle(forecaster=None, cfg=cfg6, broker=bk, journal=dj, ledger=led, store=st)
    assert r6.auto_trades_executed == 0
    assert r6.proposals_queued == 10 and r6.new_proposals == 10
    assert len(discord_calls) == 1
    assert "…and 2 more" in discord_calls[0]["payload"]["embeds"][0]["description"]
