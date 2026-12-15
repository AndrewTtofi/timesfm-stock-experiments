import json
from pathlib import Path

import pytest

from src.trading import alerts

DEFAULT = "https://discord.com/api/webhooks/1/default"
OPTIONS = "https://discord.com/api/webhooks/2/options"


@pytest.fixture
def settings_file(tmp_path, monkeypatch):
    path = tmp_path / "alert_settings.json"
    path.write_text(
        json.dumps({"discord_webhook_url": DEFAULT, "channel_webhooks": {"options": OPTIONS}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(alerts, "ALERT_SETTINGS_PATH", path)
    return path


class _Resp:
    def raise_for_status(self):
        return None


def test_resolve_webhook_routes_and_falls_back(settings_file):
    assert alerts.resolve_webhook("options") == OPTIONS
    assert alerts.resolve_webhook("futures") == DEFAULT  # unmapped -> default
    assert alerts.resolve_webhook(None) == DEFAULT
    # Nested dict must not leak into the flat string settings.
    assert alerts.load_alert_settings()["discord_webhook_url"] == DEFAULT


def test_send_alert_message_posts_to_channel_hook(settings_file, monkeypatch):
    posted = []
    monkeypatch.setattr(alerts.requests, "post", lambda url, **kw: posted.append(url) or _Resp())
    alerts.send_alert_message("hi", channel="options", discord_payload={"content": "x"})
    alerts.send_alert_message("hi")
    assert posted == [OPTIONS, DEFAULT]


def test_save_alert_settings_keeps_channel_map(settings_file):
    alerts.save_alert_settings(discord_webhook_url="https://discord.com/api/webhooks/3/new")
    saved = json.loads(settings_file.read_text(encoding="utf-8"))
    assert saved["channel_webhooks"] == {"options": OPTIONS}
    assert saved["discord_webhook_url"].endswith("/3/new")


def test_send_discord_files_attaches_images(settings_file, monkeypatch, tmp_path):
    img = tmp_path / "plot.png"
    img.write_bytes(b"\x89PNG fake")
    calls = []

    def fake_post(url, data=None, files=None, timeout=None):
        calls.append((url, json.loads(data["payload_json"]), sorted(files or {})))
        return _Resp()

    monkeypatch.setattr(alerts.requests, "post", fake_post)
    out = alerts.send_discord_files({"content": "run"}, files=[img, tmp_path / "missing.png"], channel="options")
    assert calls == [(OPTIONS, {"content": "run"}, ["files[0]"])]
    assert "1 attachment" in out


def test_format_discord_table_and_column_guide():
    tbl = alerts.format_discord_table(
        ["Ticker", "Today%", "Total $"],
        [["AAPL", "+1.2%", "+$120"], ["SPY", "-0.4%", "-$45"]],
        alignments=["l", "r", "r"],
    )
    assert tbl.startswith("```\n") and tbl.endswith("\n```")
    lines = tbl.splitlines()
    assert "Ticker" in lines[1] and "Today%" in lines[1] and "Total $" in lines[1]
    assert set(lines[2]) == {"─"}
    assert "AAPL" in lines[3] and "+$120" in lines[3]

    guide = alerts.format_column_guide([("Today%", "up/down today"), ("Total $", "dollars gained or lost")])
    assert "📖 **Columns:**" in guide
    assert "`Today%` = up/down today" in guide


def test_parallel_challenges_discord_dispatch_uses_tables_and_daily_pnl(tmp_path, monkeypatch):
    from datetime import date

    from src.evaluation.prediction_ledger import LivePredictionLedger
    from src.trading import parallel_challenges as pc
    from src.trading.derivatives_paper import DerivativesPaperJournal

    store = pc.ParallelChallengeStore(db_path=tmp_path / "par.db")
    journal = DerivativesPaperJournal(db_path=tmp_path / "deriv.db")
    ledger = LivePredictionLedger(db_path=tmp_path / "led.db")

    cid = store.create_challenge(
        name="Challenge #2 · $1k Stocks",
        asset_class="STOCKS",
        tracking_mode="BASKET",
        discord_channel="stock_plans",
        duration_days=30,
        initial_capital=1_000.0,
        benchmark_ticker="SPY",
        benchmark_start_price=500.0,
        holdings=[{"ticker": "AAPL", "dollars": 1_000.0, "entry_price": 100.0, "shares": 10.0}],
        start_date_override="2026-12-08",
    )
    # Seed yesterday's snapshot at $1,050 so today at $1,100 shows Today = +$50 (+4.76%) & Total = +$100 (+10%)
    store.record_and_get_prev_value(cid, "2026-12-09", 1_050.0)

    ev_list = pc.evaluate_all_challenges(
        store=store,
        journal=journal,
        today_override=date(2026, 12, 10),
        price_cache={"SPY": 505.0, "AAPL": 110.0},
    )
    assert len(ev_list) == 1
    assert abs(ev_list[0].day_pnl_dollars - 50.0) < 1e-6
    assert abs(ev_list[0].day_pnl_pct - 4.76) < 0.02
    assert abs(ev_list[0].pnl_dollars - 100.0) < 1e-6

    sent: dict[str, dict] = {}

    def _capture(plain: str, channel: str = "autopilot", discord_payload: dict | None = None):
        sent[channel] = discord_payload or {}
        return ["captured"]

    monkeypatch.setattr(pc, "send_alert_message", _capture)
    monkeypatch.setattr(pc, "evaluate_all_challenges", lambda **kw: ev_list)

    pc.dispatch_all_parallel_challenges_to_discord(label="Test Update", store=store, journal=journal, ledger=ledger)

    assert set(sent.keys()) == {"stock_plans", "leaderboard", "prediction_ledger"}
    # Per-channel card is full-width content with aligned table, Today $/%, Total $/%, vs SPY, State, and column legend
    ch_val = sent["stock_plans"]["content"]
    assert "```" in ch_val
    assert "Today ($ / %)" in ch_val
    assert "+$50.00" in ch_val
    assert "📖 **Columns:**" in ch_val
    # Leaderboard is full-width content with table + column legend (every line <= 92 chars)
    lb_desc = sent["leaderboard"]["content"]
    assert "```" in lb_desc and "Today ($ / %)" in lb_desc and "Total ($ / %)" in lb_desc and "📖 **Columns:**" in lb_desc
    for block in lb_desc.split("```")[1::2]:
        for ln in block.strip().splitlines():
            assert len(ln) <= 92, f"Line wrapped (>92 chars): {ln!r}"
    # Prediction ledger is full-width content table
    led_desc = sent["prediction_ledger"]["content"]
    assert "```" in led_desc and "Direction Hit" in led_desc
    # Holdings table explicitly labels OPEN/CLOSED state & never exceeds 92 chars
    assert "State" in ch_val and "OPEN" in ch_val
    for block in ch_val.split("```")[1::2]:
        for ln in block.strip().splitlines():
            assert len(ln) <= 92, f"Line wrapped (>92 chars): {ln!r}"


def test_format_origin_story_handles_gains_and_losses():
    gain_s = alerts.format_origin_story(
        start_date="2026-12-09",
        initial_capital=100_000.0,
        current_value=105_000.0,
        day_number=5,
        duration_days=30,
        today_pnl_dollars=450.0,
        today_pnl_pct=0.43,
        benchmark_ticker="SPY",
        alpha_vs_benchmark_pct=1.25,
    )
    assert "Started on **2026-12-09** with **$100,000** → now worth **$105,000.00**" in gain_s
    assert "up +$5,000 (+5.00%)" in gain_s
    assert "up +$450 (+0.43%)** today" in gain_s
    assert "ahead of SPY by +1.25%" in gain_s

    loss_s = alerts.format_origin_story(
        start_date="2026-12-09",
        initial_capital=100_000.0,
        current_value=85_000.0,
        day_number=10,
        duration_days=30,
        alpha_vs_benchmark_pct=-12.5,
    )
    assert "now worth **$85,000.00**" in loss_s
    assert "down -$15,000 (-15.00%)" in loss_s
    assert "behind SPY by -12.50%" in loss_s


def test_split_discord_content_preserves_code_fences():
    big_rows = "\n".join(f"ROW{i:03d}  AAPL  $3,000  $200.00  Goal +10.0%" for i in range(80))
    msg = f"### Big Report\n```\n{big_rows}\n```\nFooter note"
    chunks = alerts.split_discord_content(msg, limit=600)
    assert len(chunks) >= 3
    for ch in chunks:
        assert len(ch) <= 600
        # Every chunk has balanced ``` code fences
        assert ch.count("```") % 2 == 0


def test_autopilot_discord_clearly_distinguishes_opened_vs_closed_and_ideas(tmp_path, monkeypatch):
    import src.trading.autopilot_engine as ae
    from src.evaluation.prediction_ledger import LivePredictionLedger
    from src.trading.autopilot_state import AutopilotConfig, AutopilotStore
    from src.trading.derivatives_paper import DerivativesPaperJournal
    from src.trading.market_shields import DriftGuardReport, MacroShieldReport, VixRegimeReport
    from src.trading.paper_broker import LocalPaperBroker
    from src.trading.signals import TradeSuggestion

    def _sig(ticker: str, action: str, price: float = 200.0, dollars: float = 3_000.0) -> TradeSuggestion:
        return TradeSuggestion(
            ticker=ticker, name=ticker, action=action, current_price=price,
            current_weight_pct=0.0, target_weight_pct=10.0, suggested_dollars=dollars,
            suggested_shares=dollars / price, estimated_fee=1.5, stop_loss_price=price * 0.95,
            take_profit_price=price * 1.10, confluence_score=85.0, trend="Uptrend",
            predicted_vol_pct=18.0, projected_move_pct=5.0, reward_risk_ratio=2.0,
            earnings_warning="", guardrail_status="PASS", can_execute=True,
            rationale="test", what_it_is=ticker, yahoo_url="",
        )

    sent: list[dict] = []
    monkeypatch.setattr(ae, "send_alert_message", lambda plain, channel="autopilot", discord_payload=None: sent.append(discord_payload or {}) or ["ok"])
    monkeypatch.setattr(ae, "evaluate_vix_regime", lambda: VixRegimeReport(15.0, 4.0, "CALM_BULL", 1.0, "calm"))
    monkeypatch.setattr(ae, "evaluate_macro_calendar_shield", lambda: MacroShieldReport("CLEAR", 1.0, [], "clear"))
    monkeypatch.setattr(ae, "evaluate_model_drift_guard", lambda _l: DriftGuardReport("HEALTHY", 20, 60.0, 80.0, 1.0, "ok"))
    monkeypatch.setattr(ae, "get_alpaca_market_clock", lambda _m: {"is_open": True, "next_open": ""})
    monkeypatch.setattr(ae, "get_alpaca_open_orders", lambda _m: [])
    monkeypatch.setattr(ae, "submit_alpaca_order", lambda **kw: {"id": "ord-1"})
    monkeypatch.setattr(ae, "replay_missed_stops_and_targets", lambda *a, **kw: type("R", (), {"trailing_stops_ratcheted": 0, "stock_stops_filled": 0, "stock_targets_filled": 0, "deriv_closed": 0, "events": []})())
    monkeypatch.setattr(ae, "_manage_open_derivatives_positions", lambda *a, **kw: (0, []))

    # Existing position MSFT bought at $100 -> selling at $120 should show CLOSED + P&L +$500 (+20.0%)
    monkeypatch.setattr(
        ae,
        "get_alpaca_account_info",
        lambda _m: {
            "equity": 100_000.0,
            "day_pnl_pct": 0.0,
            "positions": [{"symbol": "MSFT", "qty": "25", "avg_entry_price": "100.0", "current_price": "120.0", "market_value": "3000.0"}],
        },
    )

    cfg = AutopilotConfig(mode="FULL_AUTO_PAPER", use_alpaca_paper=True, send_discord_alerts=True, enable_news_shield=False)

    # 1. OPENED only
    sent.clear()
    monkeypatch.setattr(ae, "generate_trade_suggestions", lambda **kw: ([_sig("NVDA", "BUY", price=150.0)], {}))
    r_open = ae.run_autopilot_cycle(
        forecaster=None, cfg=cfg,
        broker=LocalPaperBroker(db_path=tmp_path / "p1.db"),
        journal=DerivativesPaperJournal(db_path=tmp_path / "d1.db"),
        ledger=LivePredictionLedger(db_path=tmp_path / "l1.db"),
        store=AutopilotStore(db_path=tmp_path / "a1.db"),
    )
    assert r_open.positions_opened == 1 and r_open.positions_closed == 0
    txt1 = sent[0]["content"]
    assert "Position(s) OPENED (1)" in txt1
    assert "OPENED" in txt1
    assert "…" not in txt1
    for block in txt1.split("```")[1::2]:
        for ln in block.strip().splitlines():
            assert len(ln) <= 92, f"Autopilot table line > 92 chars: {ln!r}"

    # 2. CLOSED only (with realized P&L!)
    sent.clear()
    monkeypatch.setattr(ae, "generate_trade_suggestions", lambda **kw: ([_sig("MSFT", "SELL", price=120.0, dollars=3_000.0)], {}))
    r_close = ae.run_autopilot_cycle(
        forecaster=None, cfg=cfg,
        broker=LocalPaperBroker(db_path=tmp_path / "p2.db"),
        journal=DerivativesPaperJournal(db_path=tmp_path / "d2.db"),
        ledger=LivePredictionLedger(db_path=tmp_path / "l2.db"),
        store=AutopilotStore(db_path=tmp_path / "a2.db"),
    )
    assert r_close.positions_opened == 0 and r_close.positions_closed == 1
    txt2 = sent[0]["content"]
    assert "Position(s) CLOSED (1)" in txt2
    assert "CLOSED" in txt2
    assert "+$500 (+20.0% profit)" in txt2

    # 3. Both OPENED & CLOSED in the same cycle
    sent.clear()
    monkeypatch.setattr(
        ae,
        "generate_trade_suggestions",
        lambda **kw: ([_sig("NVDA", "BUY", price=150.0), _sig("MSFT", "SELL", price=120.0, dollars=3_000.0)], {}),
    )
    r_both = ae.run_autopilot_cycle(
        forecaster=None, cfg=cfg,
        broker=LocalPaperBroker(db_path=tmp_path / "p3.db"),
        journal=DerivativesPaperJournal(db_path=tmp_path / "d3.db"),
        ledger=LivePredictionLedger(db_path=tmp_path / "l3.db"),
        store=AutopilotStore(db_path=tmp_path / "a3.db"),
    )
    assert r_both.positions_opened == 1 and r_both.positions_closed == 1
    assert "OPENED (1) & CLOSED (1)" in sent[0]["content"]

    # 4. CO_PILOT proposal is clearly labelled NOT Opened Yet
    sent.clear()
    cfg_cp = AutopilotConfig(mode="CO_PILOT", use_alpaca_paper=True, send_discord_alerts=True, enable_news_shield=False)
    monkeypatch.setattr(ae, "generate_trade_suggestions", lambda **kw: ([_sig("NVDA", "BUY", price=150.0)], {}))
    ae.run_autopilot_cycle(
        forecaster=None, cfg=cfg_cp,
        broker=LocalPaperBroker(db_path=tmp_path / "p4.db"),
        journal=DerivativesPaperJournal(db_path=tmp_path / "d4.db"),
        ledger=LivePredictionLedger(db_path=tmp_path / "l4.db"),
        store=AutopilotStore(db_path=tmp_path / "a4.db"),
    )
    txt4 = sent[0]["content"]
    assert "NOT Opened Yet" in txt4
    assert "IDEA:OPEN" in txt4


def test_code_updates_and_bug_reports_channel_dispatch(tmp_path: Path, monkeypatch) -> None:
    import src.trading.alerts as alerts

    cfg = tmp_path / "alert_settings.json"
    cfg.write_text(
        json.dumps(
            {
                "discord_webhook_url": "https://discord.com/api/webhooks/default",
                "channel_webhooks": {
                    "code_updates": "https://discord.com/api/webhooks/code_upd",
                    "bug_reports": "https://discord.com/api/webhooks/bug_rep",
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(alerts, "ALERT_SETTINGS_PATH", cfg)

    posted: list[tuple[str, dict]] = []

    class _Resp:
        def raise_for_status(self) -> None:
            return None

    monkeypatch.setattr(alerts.requests, "post", lambda url, json=None, **kw: (posted.append((url, json)), _Resp())[1])

    alerts.send_code_update(
        title="Alpaca Risk Guards",
        summary="Wired live drawdown guards.",
        changes=[("Autopilot", "Alpaca HWM", "Protects live paper equity")],
        commit_sha="abcdef1234",
        tests_note="55/55 pytest passed",
    )
    alerts.send_bug_fix_update(
        title="Signal & Accounting Fixes",
        summary="Fixed negative-forecast buys & closed options cash.",
        fixes=[("HIGH", "Signals", "Bought on negative forecast", "Required proj_pct > 0")],
        commit_sha="abcdef1234",
    )
    assert len(posted) == 2
    assert posted[0][0] == "https://discord.com/api/webhooks/code_upd"
    assert "Code Update · Alpaca Risk Guards" in posted[0][1]["content"]
    assert posted[1][0] == "https://discord.com/api/webhooks/bug_rep"
    assert "Bug Fix Report · Signal & Accounting Fixes" in posted[1][1]["content"]

