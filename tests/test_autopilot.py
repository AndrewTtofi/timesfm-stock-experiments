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
    monkeypatch.setattr(ae, "save_autopilot_config", lambda *_a, **_kw: None)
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
    assert "🚨 Autopilot Circuit-Breaker Tripped" in discord_calls[0]["payload"]["content"]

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
    assert "OFFLINE EXIT SPY" in discord_calls[0]["payload"]["content"]
    assert "LIVE DERIV EXIT QQQ" in discord_calls[0]["payload"]["content"]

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
    assert "⚠️ Autopilot Execution Error" in discord_calls[0]["payload"]["content"]
    assert "insufficient buying power" in discord_calls[0]["payload"]["content"]
    assert "#INC-1" in discord_calls[0]["payload"]["content"]
    from src.trading.incident_tracker import IncidentTracker
    inc_df = IncidentTracker(db_path=st.db_path, jsonl_path=st.db_path.with_name("incidents.jsonl")).list_incidents("OPEN")
    assert len(inc_df) == 1 and inc_df.iloc[0]["ticker"] == "NVDA"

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
    assert "…and 2 more" in discord_calls[0]["payload"]["content"]


def test_alpaca_sell_prevents_fractional_overshoot_and_accidental_shorts(tmp_path: Path, monkeypatch) -> None:
    import pytest
    import src.trading.broker_bridge as bb

    kp = tmp_path / "keys.json"
    bb.save_broker_keys(alpaca_demo_api_key="PK_TEST", alpaca_demo_secret_key="SK_TEST", path=kp)

    calls: list[tuple[str, str, dict | None, dict | None]] = []

    class _FakeResp:
        def __init__(self, status_code: int = 200, payload=None, text: str = ""):
            self.status_code = status_code
            self.ok = 200 <= status_code < 300
            self._payload = payload if payload is not None else {}
            self.text = text

        def json(self):
            return self._payload

    pos_state: dict[str, tuple[int, dict]] = {}
    open_orders_state: list[dict] = []

    def _fake_get(url: str, headers=None, params=None, timeout=None):
        calls.append(("GET", url, params, None))
        if "/positions/" in url:
            sym = url.rsplit("/", 1)[-1]
            sc, body = pos_state.get(sym, (404, {}))
            return _FakeResp(sc, body)
        if url.endswith("/orders"):
            return _FakeResp(200, list(open_orders_state))
        return _FakeResp(200, {})

    def _fake_delete(url: str, headers=None, params=None, timeout=None):
        calls.append(("DELETE", url, params, None))
        return _FakeResp(200, {"id": "close-ord-1", "symbol": url.rsplit("/", 1)[-1]})

    def _fake_post(url: str, headers=None, json=None, timeout=None):
        calls.append(("POST", url, None, json))
        return _FakeResp(200, {"id": "trim-ord-1", "body": json})

    monkeypatch.setattr(bb.requests, "get", _fake_get)
    monkeypatch.setattr(bb.requests, "delete", _fake_delete)
    monkeypatch.setattr(bb.requests, "post", _fake_post)
    monkeypatch.setattr(bb.time, "sleep", lambda _s: None)

    # 1. Explicit full close (close_position=True) uses atomic DELETE /positions/TLT?cancel_orders=true
    calls.clear()
    res1 = bb.submit_alpaca_order(
        "TLT", "SELL", notional_dollars=9742.53, entry_price=81.87, account_mode="DEMO", keys_path=kp, close_position=True
    )
    assert res1["id"] == "close-ord-1"
    assert len(calls) == 1
    assert calls[0][0] == "DELETE" and calls[0][1].endswith("/positions/TLT") and calls[0][2] == {"cancel_orders": "true"}

    # 2. Exact Dec 11 regression: notional $9742.53 / live $81.865 = 119.007 > 119 held -> auto atomic close!
    calls.clear()
    pos_state["TLT"] = (200, {"symbol": "TLT", "qty": "119", "current_price": "81.865"})
    res2 = bb.submit_alpaca_order(
        "TLT", "SELL", notional_dollars=9742.53, entry_price=81.87, account_mode="DEMO", keys_path=kp, close_position=False
    )
    assert res2["id"] == "close-ord-1"
    assert any(m == "DELETE" and u.endswith("/positions/TLT") and p == {"cancel_orders": "true"} for m, u, p, _ in calls)
    assert not any(m == "POST" for m, *_ in calls)

    # 3. Partial TRIM: hold 9 shares @ $700 ($6,300), trim $3,000 -> cancels child legs and sends exact qty="4"
    calls.clear()
    pos_state["SPY"] = (200, {"symbol": "SPY", "qty": "9", "current_price": "700.00"})
    open_orders_state[:] = [{"id": "child-stop-1", "symbol": "SPY", "side": "sell", "type": "stop"}]
    res3 = bb.submit_alpaca_order(
        "SPY", "SELL", notional_dollars=3000.0, entry_price=700.0, account_mode="DEMO", keys_path=kp, close_position=False
    )
    assert res3["id"] == "trim-ord-1"
    assert any(m == "DELETE" and u.endswith("/orders/child-stop-1") for m, u, *_ in calls)
    post_bodies = [b for m, _u, _p, b in calls if m == "POST"]
    assert len(post_bodies) == 1
    assert post_bodies[0]["qty"] == "4"
    assert "notional" not in post_bodies[0]

    # 4. Already closed position (404) refuses to sell so we never accidentally open a short!
    calls.clear()
    pos_state.pop("NVDA", None)
    with pytest.raises(RuntimeError, match="no open position"):
        bb.submit_alpaca_order(
            "NVDA", "SELL", notional_dollars=1000.0, entry_price=130.0, account_mode="DEMO", keys_path=kp
        )
    assert not any(m == "POST" for m, *_ in calls)


def test_incident_tracker_deduplicates_throttles_redacts_and_resolves(tmp_path: Path) -> None:
    import json
    from src.trading.incident_tracker import IncidentTracker, format_incident_report_for_ai

    db_p = tmp_path / "inc.db"
    jl_p = tmp_path / "incidents.jsonl"
    tracker = IncidentTracker(db_path=db_p, jsonl_path=jl_p)

    sent: list[dict] = []

    def _fake_alert(plain: str, channel: str = "market_alerts", discord_payload: dict | None = None):
        sent.append({"plain": plain, "channel": channel, "payload": discord_payload})
        return ["ok"]

    # First occurrence -> NEW incident, writes JSONL, alerts Discord once, redacts secret keys
    e1 = RuntimeError(
        'Alpaca DEMO order rejected (403): {"available":"119","code":40310000,"message":"insufficient qty available for order (requested: 119.0072, available: 119)"}'
    )
    inc1 = tracker.capture(
        "broker_order",
        e1,
        ticker="TLT",
        context={"notional_dollars": 9742.53, "api_key": "SUPER_SECRET"},
        include_traceback=True,
        send_discord=True,
        cooldown_hours=4.0,
        alert_fn=_fake_alert,
    )
    assert inc1.is_new is True
    assert inc1.occurrences == 1
    assert inc1.notified_discord is True
    assert len(sent) == 1
    assert f"#INC-{inc1.id}" in sent[0]["payload"]["content"]
    assert "40310000" in sent[0]["payload"]["content"]
    assert "SUPER_SECRET" not in inc1.context_json
    assert "[REDACTED]" in inc1.context_json

    # Second occurrence with slightly different numbers -> deduplicated to SAME incident & NO duplicate Discord spam!
    e2 = RuntimeError(
        'Alpaca DEMO order rejected (403): {"available":"119","code":40310000,"message":"insufficient qty available for order (requested: 119.0099, available: 119)"}'
    )
    inc2 = tracker.capture(
        "broker_order",
        e2,
        ticker="TLT",
        context={"notional_dollars": 9744.10},
        send_discord=True,
        cooldown_hours=4.0,
        alert_fn=_fake_alert,
    )
    assert inc2.id == inc1.id
    assert inc2.is_new is False
    assert inc2.occurrences == 2
    assert inc2.notified_discord is False
    assert len(sent) == 1  # cooldown respected!

    # Health summary shows 1 open bug with 2 hits
    h = tracker.get_health_summary(hours=24)
    assert h["status"] == "NEEDS ATTENTION"
    assert h["open_count"] == 1
    assert h["open_occurrences"] == 2

    # JSONL archive contains structured record without secrets
    lines = [json.loads(line) for line in jl_p.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    assert lines[0]["incident_id"] == inc1.id
    assert lines[0]["context"]["api_key"] == "[REDACTED]"

    # Copy-paste AI report contains full untruncated detail
    open_df = tracker.list_incidents(status="OPEN")
    report_md = format_incident_report_for_ai(open_df.iloc[0].to_dict())
    assert f"#INC-{inc1.id}" in report_md
    assert "119.0099" in report_md

    # Resolving flips health back to HEALTHY
    assert tracker.resolve_incident(inc1.id, "Fixed atomic close") is True
    h_after = tracker.get_health_summary(hours=24)
    assert h_after["status"] == "HEALTHY"
    assert h_after["open_count"] == 0


def test_alpaca_circuit_breakers_hwm_trailing_stops_and_kill_switch(tmp_path: Path, monkeypatch) -> None:
    import src.trading.autopilot_engine as ae
    from src.trading.market_shields import DriftGuardReport, MacroShieldReport, VixRegimeReport

    bk = LocalPaperBroker(db_path=tmp_path / "paper.db", default_cash=10_000.0)
    dj = DerivativesPaperJournal(db_path=tmp_path / "deriv.db")
    led = LivePredictionLedger(db_path=tmp_path / "led.db")
    st = AutopilotStore(db_path=tmp_path / "ap.db")

    monkeypatch.setattr(ae, "evaluate_vix_regime", lambda: VixRegimeReport(15.0, 4.0, "CALM_BULL", 1.0, "calm"))
    monkeypatch.setattr(ae, "evaluate_macro_calendar_shield", lambda: MacroShieldReport("CLEAR", 1.0, [], "clear"))
    monkeypatch.setattr(ae, "evaluate_model_drift_guard", lambda _led: DriftGuardReport("HEALTHY", 20, 60.0, 80.0, 1.0, "ok"))
    monkeypatch.setattr(ae, "save_autopilot_config", lambda *_a, **_kw: None)
    monkeypatch.setattr(ae, "get_alpaca_market_clock", lambda _m: {"is_open": True, "next_open": ""})
    monkeypatch.setattr(ae, "get_alpaca_open_orders", lambda _m: [])
    monkeypatch.setattr(ae, "replay_missed_stops_and_targets", lambda *a, **kw: type("R", (), {"trailing_stops_ratcheted": 0, "stock_stops_filled": 0, "stock_targets_filled": 0, "deriv_closed": 0, "events": []})())
    monkeypatch.setattr(ae, "_manage_open_derivatives_positions", lambda *a, **kw: (0, []))
    monkeypatch.setattr(ae, "generate_trade_suggestions", lambda **kw: ([], []))

    # 1. Seed high-water mark at $100k, then drop Alpaca equity to $89k (-11% drawdown -> trips -10% kill-switch!)
    hist_before = len(bk.get_equity_history())
    st.record_broker_equity_drawdown("DEMO", 100_000.0)
    monkeypatch.setattr(
        ae,
        "get_alpaca_account_info",
        lambda _m: {"equity": 89_000.0, "day_pnl_pct": -0.5, "positions": []},
    )
    cfg = AutopilotConfig(mode="FULL_AUTO_PAPER", use_alpaca_paper=True, send_discord_alerts=False, max_drawdown_limit_pct=10.0)
    res_dd = ae.run_autopilot_cycle(forecaster=None, cfg=cfg, broker=bk, journal=dj, ledger=led, store=st)
    assert res_dd.circuit_breaker_tripped is True
    assert "Max drawdown" in res_dd.summary
    # Local Paper must NOT append new flat $10k history rows when Alpaca is active
    assert len(bk.get_equity_history()) == hist_before

    # 2. Winning Alpaca position triggers trailing stop ratchet during market hours
    st2 = AutopilotStore(db_path=tmp_path / "ap2.db")
    monkeypatch.setattr(
        ae,
        "get_alpaca_account_info",
        lambda _m: {
            "equity": 102_000.0,
            "day_pnl_pct": 1.0,
            "positions": [{"symbol": "AAPL", "qty": "10", "avg_entry_price": "200.0", "current_price": "220.0", "market_value": "2200.0"}],
        },
    )
    ratchet_calls: list[tuple[str, float]] = []
    monkeypatch.setattr(
        ae,
        "ratchet_alpaca_trailing_stop",
        lambda **kw: (ratchet_calls.append((kw["ticker"], kw["candidate_stop"])), (True, "Alpaca trailing stop ratcheted UP"))[1],
    )
    cfg2 = AutopilotConfig(mode="FULL_AUTO_PAPER", use_alpaca_paper=True, send_discord_alerts=False, trailing_stop_pct=4.0)
    res_tr = ae.run_autopilot_cycle(forecaster=None, cfg=cfg2, broker=bk, journal=dj, ledger=led, store=st2)
    assert res_tr.trailing_stops_updated == 1
    assert ratchet_calls == [("AAPL", 211.2)]

    # 3. Master Kill-Switch flattens Alpaca Paper (DEMO) when use_alpaca_paper=True
    cfg_path = tmp_path / "ks_cfg.json"
    save_autopilot_config(AutopilotConfig(mode="FULL_AUTO_PAPER", use_alpaca_paper=True, send_discord_alerts=False), cfg_path)
    monkeypatch.setattr(ae, "load_broker_keys", lambda: {"alpaca_demo_api_key": "PK", "alpaca_demo_secret_key": "SK", "alpaca_live_api_key": "", "alpaca_live_secret_key": ""})
    flattened: list[tuple[str, bool]] = []
    monkeypatch.setattr(
        ae,
        "emergency_cancel_and_flatten_alpaca",
        lambda mode, close_positions=True: (flattened.append((mode, close_positions)), [f"Alpaca {mode}: flattened"])[1],
    )
    acts = trigger_master_kill_switch(flatten_all_positions=True, cfg_path=cfg_path, broker=bk, journal=dj, store=st2)
    assert flattened == [("DEMO", True)]
    assert any("Alpaca DEMO" in a for a in acts)


def test_signal_blocks_negative_forecast_buys_and_respects_hysteresis(monkeypatch) -> None:
    import numpy as np
    import pandas as pd
    import src.trading.signals as sig_mod

    # Synthetic steady uptrend series (so trend_pts=40, mom_pts=15, vol_pts=10 -> would have scored >= 65 before fix!)
    dates = pd.bdate_range("2024-01-02", periods=260)
    prices = np.linspace(100.0, 140.0, len(dates))
    df = pd.DataFrame({"open": prices, "high": prices * 1.01, "low": prices * 0.99, "close": prices, "volume": 1e6}, index=dates)
    monkeypatch.setattr(sig_mod, "fetch_live_ohlcv", lambda *_a, **_kw: df)

    class _FakeFC:
        def __init__(self, daily_ret: float) -> None:
            self.daily_ret = daily_ret

        def predict_batch(self, contexts, horizon):
            n = len(contexts)
            pt = np.full((n, horizon), self.daily_ret, dtype=np.float32)
            qs = np.zeros((n, horizon, 9), dtype=np.float32)
            qs[:, :, 0] = self.daily_ret - 0.008
            qs[:, :, 4] = self.daily_ret
            qs[:, :, 8] = self.daily_ret + 0.008
            return type("FC", (), {"point": pt, "quantiles": qs})()

    # 1. Unheld ticker with NEGATIVE TimesFM forecast (-2%) must NOT BUY!
    sigs_neg, _ = sig_mod.generate_trade_suggestions(
        tickers=["AAPL"],
        forecaster=_FakeFC(-0.001),
        portfolio_equity=100_000.0,
        current_positions={},
        horizon_days=20,
        check_earnings=False,
    )
    assert sigs_neg[0].projected_move_pct < 0
    assert sigs_neg[0].action == "HOLD"
    assert sigs_neg[0].target_weight_pct == 0.0

    # 2. Already-held ticker with slightly negative forecast & score >= 45 stays HOLD (no ADD, no whipsaw SELL!)
    sigs_hold, _ = sig_mod.generate_trade_suggestions(
        tickers=["AAPL"],
        forecaster=_FakeFC(-0.0005),
        portfolio_equity=100_000.0,
        current_positions={"AAPL": {"shares": 50.0}},
        horizon_days=20,
        check_earnings=False,
    )
    assert sigs_hold[0].action == "HOLD"
    assert sigs_hold[0].raw_lo10_price > 0
    assert sigs_hold[0].raw_hi90_price > sigs_hold[0].raw_lo10_price


def test_parallel_challenge_closed_derivatives_report_zero_invested(tmp_path: Path) -> None:
    from src.trading.parallel_challenges import ParallelChallengeStore, evaluate_all_challenges

    store = ParallelChallengeStore(db_path=tmp_path / "par_closed.db")
    journal = DerivativesPaperJournal(db_path=tmp_path / "deriv_closed.db")
    oid = journal.open_position("Options", "Opt", "MSFT", "Bear Call Spread (Credit)", "Bearish", "Short $460C/Long $465C", "2027-01-15", 1, 455.0, 317.5, 182.5, 317.5, 490.0, 420.0, "rule")
    journal.close_position(oid, exit_spot=461.0, realized_pnl=-76.59)
    store.create_challenge(
        name="Options All Closed",
        asset_class="OPTIONS",
        tracking_mode="DERIV_IDS",
        discord_channel="options",
        duration_days=45,
        initial_capital=1_000.0,
        cash_reserve=682.5,
        benchmark_ticker="SPY",
        benchmark_start_price=700.0,
        deriv_ids=[oid],
        start_date_override="2026-12-09",
    )
    ev = evaluate_all_challenges(store=store, journal=journal, today_override=date(2026, 12, 15), price_cache={"SPY": 700.0, "MSFT": 461.0})[0]
    assert ev.invested_value == 0.0
    assert abs(ev.current_value - 923.41) < 1e-6
    assert abs(ev.cash_value - 923.41) < 1e-6


def test_scheduler_briefing_catchup_and_overnight_throttle() -> None:
    from zoneinfo import ZoneInfo
    from scripts.trade_scheduler import compute_sleep_seconds, should_send_briefing

    ny = ZoneInfo("America/New_York")
    # Late boot at 10:36 ET on Monday still catches up Morning Briefing if unsent
    late_mon = datetime(2026, 12, 14, 10, 36, tzinfo=ny)
    assert should_send_briefing(late_mon, "", "morning") is True
    # Already sent today -> False (prevents duplicates on restart)
    assert should_send_briefing(late_mon, "2026-12-14", "morning") is False
    # Weekend -> never sends
    sat = datetime(2026, 12, 12, 9, 30, tzinfo=ny)
    assert should_send_briefing(sat, "", "morning") is False
    # Market hours -> 15m; overnight -> 60m; pre-market 08:50 ET -> caps wake before 09:15 ET
    assert compute_sleep_seconds(late_mon, 15) == 900
    assert compute_sleep_seconds(datetime(2026, 12, 14, 22, 0, tzinfo=ny), 15) == 3600
    assert compute_sleep_seconds(datetime(2026, 12, 14, 8, 50, tzinfo=ny), 15) == 25 * 60


def test_incident_health_summary_returns_latest_open_title(tmp_path: Path) -> None:
    from src.trading.incident_tracker import IncidentTracker

    tr = IncidentTracker(db_path=tmp_path / "inc.db", jsonl_path=tmp_path / "inc.jsonl")
    tr.capture("alpaca_sync", RuntimeError("older sync issue"), send_discord=False)
    tr.capture("broker_order", RuntimeError("insufficient buying power"), ticker="NVDA", send_discord=False)
    h = tr.get_health_summary(hours=24)
    assert h["open_count"] == 2
    assert "NVDA" in h["latest_title"]


def test_market_regime_classifier_and_adaptive_weight_waterfill() -> None:
    import numpy as np
    from src.backtest.portfolio_backtest import _cap_and_normalize_weights
    from src.trading.market_shields import classify_market_regime

    bull = classify_market_regime(spy_price=600.0, spy_ma50=580.0, spy_ma200=540.0, spy_ann_vol_20d_pct=12.5, vix_level=14.0)
    assert bull.regime == "BULL_OFFENSE"
    assert bull.max_invested_pct == 95.0
    assert bull.allow_defensive_bonds is False

    bear = classify_market_regime(spy_price=500.0, spy_ma50=530.0, spy_ma200=540.0, spy_ann_vol_20d_pct=28.0, vix_level=29.0)
    assert bear.regime == "BEAR_DEFENSE"
    assert bear.max_invested_pct == 45.0
    assert bear.allow_defensive_bonds is True

    norm = classify_market_regime(spy_price=570.0, spy_ma50=575.0, spy_ma200=540.0, spy_ann_vol_20d_pct=17.0, vix_level=18.0)
    assert norm.regime == "NORMAL_BALANCED"

    # Water-filling respects per-asset 35% cap while still scaling up to 95% total in Bull Offense
    w = _cap_and_normalize_weights(np.array([10.0, 2.0, 2.0, 1.0]), max_invested=0.95, max_pos=0.35, scale_up=True)
    assert np.max(w) <= 0.35 + 1e-9
    assert abs(float(np.sum(w)) - 0.95) < 1e-6


def test_isolated_challenge_5_does_not_touch_other_challenges(tmp_path: Path, monkeypatch) -> None:
    import src.trading.parallel_challenges as pc
    from src.trading.market_shields import MarketRegimeProfile, VixRegimeReport

    store = pc.ParallelChallengeStore(db_path=tmp_path / "par5.db")
    ledger = LivePredictionLedger(db_path=tmp_path / "led5.db")

    # Existing Challenge #2 (control) must remain completely untouched
    c2_id = store.create_challenge(
        name="Challenge #2 · $1,000 Balanced ETF",
        asset_class="STOCKS",
        tracking_mode="BASKET",
        discord_channel="stock_plans",
        duration_days=90,
        initial_capital=1_000.0,
        benchmark_ticker="SPY",
        benchmark_start_price=700.0,
        holdings=[{"ticker": "SPY", "dollars": 1_000.0, "entry_price": 700.0, "shares": 1.428}],
    )

    bull_prof = MarketRegimeProfile("BULL_OFFENSE", 95.0, 35.0, 24.0, False, "Bull")
    monkeypatch.setattr(pc, "fetch_realtime_quote", lambda sym, fallback=0.0: (700.0 if sym == "SPY" else 150.0, "test"))
    monkeypatch.setattr(pc, "evaluate_vix_regime", lambda: VixRegimeReport(14.0, 4.0, "CALM_BULL", 1.0, "calm"))
    monkeypatch.setattr(pc, "evaluate_live_market_regime", lambda vix_level=None: bull_prof)
    monkeypatch.setattr(
        pc,
        "compute_adaptive_bull_bear_allocation",
        lambda forecaster, total_capital, **kw: (
            bull_prof,
            [{"ticker": "NVDA", "name": "NVIDIA", "role": "Bull Leader", "dollars": total_capital * 0.95, "entry_price": 150.0, "shares": (total_capital * 0.95) / 150.0}],
            round(total_capital * 0.05, 2),
            [{"ticker": "NVDA", "spot_price": 150.0, "pred_mid": 160.0, "pred_lo10": 140.0, "pred_hi90": 175.0}],
        ),
    )

    c5_id = pc.launch_adaptive_bull_bear_challenge(forecaster=None, initial_capital=10_000.0, store=store, ledger=ledger)
    assert c5_id != c2_id
    raw_all = {r["id"]: r for r in store.list_raw()}
    assert raw_all[c5_id]["asset_class"] == "GROWTH"
    assert raw_all[c5_id]["cash_reserve"] == 500.0
    # Control Challenge #2 untouched
    assert raw_all[c2_id]["holdings"][0]["ticker"] == "SPY"
    assert store.get_last_rebalance(c2_id) is None
    assert store.get_last_rebalance(c5_id)["regime"] == "BULL_OFFENSE"



