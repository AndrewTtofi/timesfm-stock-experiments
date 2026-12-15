from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from app.analytics import asset_category, asset_description, asset_links, asset_name
from src.evaluation.prediction_ledger import LivePredictionLedger
from src.models.timesfm_2p5 import TimesFM2p5Forecaster
from src.trading.alerts import (
    _trim_embed_text,
    fmt_signed_usd,
    format_column_guide,
    format_discord_table,
    format_origin_story,
    send_alert_message,
)
from src.trading.plain_english import explain_autopilot_proposal_layman
from src.trading.autopilot_state import (
    DEFAULT_AUTOPILOT_DB,
    AutopilotConfig,
    AutopilotStore,
    load_autopilot_config,
    save_autopilot_config,
)
from src.trading.incident_tracker import DEFAULT_INCIDENTS_JSONL, IncidentTracker
from src.trading.broker_bridge import (
    emergency_cancel_and_flatten_alpaca,
    extract_pending_order_symbols,
    fetch_realtime_quote,
    get_alpaca_account_info,
    get_alpaca_market_clock,
    get_alpaca_open_orders,
    load_broker_keys,
    ratchet_alpaca_trailing_stop,
    submit_alpaca_order,
)
from src.trading.challenge import compute_live_challenge_status
from src.trading.derivatives_paper import DerivativesPaperJournal
from src.trading.live_tracker import mark_derivatives_position_live
from src.trading.market_shields import (
    DriftGuardReport,
    MacroShieldReport,
    VixRegimeReport,
    check_news_red_flags,
    evaluate_macro_calendar_shield,
    evaluate_model_drift_guard,
    evaluate_vix_regime,
)
from src.trading.paper_broker import LocalPaperBroker
from src.trading.signals import RiskGuardrails, generate_trade_suggestions
from src.trading.stop_simulator import replay_missed_stops_and_targets


@dataclass
class AutopilotCycleResult:
    timestamp: str
    mode: str
    kill_switch_active: bool
    vix_report: VixRegimeReport
    macro_report: MacroShieldReport
    drift_report: DriftGuardReport
    combined_risk_multiplier: float
    trailing_stops_updated: int = 0
    stock_exits_triggered: int = 0
    deriv_exits_triggered: int = 0
    predictions_graded: int = 0
    proposals_queued: int = 0
    new_proposals: int = 0  # queued proposals that were not already PENDING (drives Discord alerts)
    auto_trades_executed: int = 0
    positions_opened: int = 0
    positions_closed: int = 0
    news_blocks: int = 0
    market_open: bool = True
    skipped_pending_orders: int = 0
    execution_errors: int = 0
    circuit_breaker_tripped: bool = False
    summary: str = ""
    actions_taken: list[str] = field(default_factory=list)
    action_rows: list[list[str]] = field(default_factory=list)
    error_details: list[str] = field(default_factory=list)


def _tracker_for_store(store: AutopilotStore) -> IncidentTracker:
    """Create an IncidentTracker sharing the same SQLite DB (and isolated JSONL in tests)."""
    if store.db_path == DEFAULT_AUTOPILOT_DB:
        return IncidentTracker(db_path=store.db_path, jsonl_path=DEFAULT_INCIDENTS_JSONL)
    return IncidentTracker(db_path=store.db_path, jsonl_path=store.db_path.with_name("incidents.jsonl"))


_NY_TZ = ZoneInfo("America/New_York")


def _is_us_equity_market_open_fallback(now_utc: datetime | None = None) -> bool:
    """Fallback regular US stock market hours check (Mon–Fri, 09:30–16:00 ET)."""
    now = now_utc or datetime.now(timezone.utc)
    ny = now.astimezone(_NY_TZ)
    if ny.weekday() >= 5:
        return False
    mins = ny.hour * 60 + ny.minute
    return (9 * 60 + 30) <= mins < (16 * 60)


def _check_market_open_for_execution(cfg: AutopilotConfig) -> tuple[bool, str]:
    """Check whether regular US equity trading is currently open (prefers Alpaca /v2/clock)."""
    if cfg.account_mode.upper() == "LIVE" or cfg.use_alpaca_paper:
        try:
            clk = get_alpaca_market_clock(cfg.account_mode.upper())
            if clk["is_open"]:
                return True, "Alpaca market clock: OPEN"
            nxt = clk.get("next_open") or "next session"
            return False, f"Alpaca market clock: CLOSED (next open: {nxt})"
        except Exception:
            pass
    is_open = _is_us_equity_market_open_fallback()
    return is_open, "US regular hours (ET): OPEN" if is_open else "US regular hours (ET): CLOSED"


def _update_stock_trailing_stop(broker: LocalPaperBroker, ticker: str, new_stop: float) -> None:
    """Ratchet a stock position's stop-loss upward in SQLite LocalPaperBroker."""
    now = datetime.now(timezone.utc).isoformat()
    with broker._connect() as conn:
        conn.execute(
            "UPDATE positions SET stop_loss = ?, updated_at = ? WHERE ticker = ?",
            (float(new_stop), now, ticker.strip().upper()),
        )


def _manage_open_derivatives_positions(
    cfg: AutopilotConfig,
    journal: DerivativesPaperJournal,
    store: AutopilotStore,
    price_cache: dict[str, float],
) -> tuple[int, list[str]]:
    """Enforce OptionsANIMAL 50% profit / 45% stop / 21-DTE exit rules & Futures bracket stops."""
    open_df = journal.list_positions(status="OPEN")
    if open_df.empty:
        return 0, []

    exits = 0
    notes: list[str] = []
    today = datetime.now(timezone.utc).date()

    for _, row in open_df.iterrows():
        r = row.to_dict()
        pid = int(r["id"])
        sym = str(r["ticker"]).upper()
        a_type = str(r["asset_type"])
        out = mark_derivatives_position_live(r, price_cache=price_cache)
        reason = ""

        if a_type == "Options":
            max_p = float(r["max_profit"]) if (r.get("max_profit") is not None and pd.notna(r["max_profit"])) else None
            max_l = float(r["max_loss"]) if (r.get("max_loss") is not None and pd.notna(r["max_loss"])) else out.invested
            exp_s = str(r.get("expiration") or "")
            dte_left: int | None = None
            if len(exp_s) == 10:
                try:
                    dte_left = (datetime.strptime(exp_s, "%Y-%m-%d").date() - today).days
                except Exception:
                    dte_left = None

            if max_p and max_p > 0 and out.pnl_dollars >= max_p * (cfg.options_take_profit_pct / 100.0):
                reason = f"OptionsANIMAL Take-Profit hit (+${out.pnl_dollars:,.2f} ≥ {cfg.options_take_profit_pct:.0f}% of max profit)"
            elif max_l > 0 and out.pnl_dollars <= -(max_l * (cfg.options_stop_loss_pct / 100.0)):
                reason = f"Options Stop-Loss hit (-${abs(out.pnl_dollars):,.2f} ≥ {cfg.options_stop_loss_pct:.0f}% max loss)"
            elif dte_left is not None and dte_left <= int(cfg.options_close_dte):
                reason = f"OptionsANIMAL {cfg.options_close_dte}-DTE Time Exit ({dte_left}d remaining — avoiding gamma/assignment risk)"
        else:
            # Futures / ETF Proxy bracket stop & target
            direction = str(r.get("direction") or "LONG").upper()
            stop_lv = float(r["stop_level"]) if (r.get("stop_level") is not None and pd.notna(r["stop_level"])) else None
            targ_lv = float(r["target_level"]) if (r.get("target_level") is not None and pd.notna(r["target_level"])) else None
            live_p = out.live_underlying_price
            if direction == "SHORT":
                if stop_lv and live_p >= stop_lv:
                    reason = f"Futures SHORT Stop-Loss hit (${live_p:,.2f} ≥ ${stop_lv:,.2f})"
                elif targ_lv and live_p <= targ_lv:
                    reason = f"Futures SHORT Profit Target hit (${live_p:,.2f} ≤ ${targ_lv:,.2f})"
            else:
                if stop_lv and live_p <= stop_lv:
                    reason = f"Futures LONG Stop-Loss hit (${live_p:,.2f} ≤ ${stop_lv:,.2f})"
                elif targ_lv and live_p >= targ_lv:
                    reason = f"Futures LONG Profit Target hit (${live_p:,.2f} ≥ ${targ_lv:,.2f})"

        if reason:
            # Apply realistic friction on exit
            friction = out.invested * ((cfg.fee_bps + cfg.slippage_bps) / 10_000.0)
            net_pnl = round(out.pnl_dollars - friction, 2)
            journal.close_position(pid, exit_spot=out.live_underlying_price, realized_pnl=net_pnl)
            msg = f"AUTO-CLOSED {a_type} #{pid} {sym}: {reason} (Net P&L ${net_pnl:+,.2f})"
            store.log_event("AUTO_EXIT", msg, severity="WARNING" if net_pnl < 0 else "SUCCESS")
            notes.append(msg)
            exits += 1

    return exits, notes


def validate_live_order_safety(
    cfg: AutopilotConfig,
    notional_dollars: float,
    store: AutopilotStore,
) -> None:
    """Hard 4-lock safety check before ANY real-money LIVE order is ever sent to a broker."""
    if cfg.account_mode.upper() != "LIVE":
        raise RuntimeError("Account mode is not LIVE — refusing to touch live broker endpoint.")
    if cfg.kill_switch_active:
        raise RuntimeError(f"Master Kill-Switch is ACTIVE ({cfg.kill_switch_reason}) — all LIVE orders blocked.")
    if not cfg.live_trading_armed:
        raise RuntimeError(
            "LIVE Trading Safety Lock is DISARMED. Open Autopilot → LIVE Account Setup and type 'ENABLE LIVE' to arm."
        )
    if notional_dollars > cfg.max_live_order_dollars:
        raise RuntimeError(
            f"Order size (${notional_dollars:,.2f}) exceeds your hard per-order LIVE cap (${cfg.max_live_order_dollars:,.2f})."
        )
    spent_today = store.get_today_live_notional()
    if spent_today + notional_dollars > cfg.max_live_daily_dollars:
        raise RuntimeError(
            f"Daily LIVE spend cap exceeded: ${spent_today:,.2f} used + ${notional_dollars:,.2f} > ${cfg.max_live_daily_dollars:,.2f} limit."
        )


def approve_proposal(
    prop_id: int,
    cfg: AutopilotConfig | None = None,
    broker: LocalPaperBroker | None = None,
    store: AutopilotStore | None = None,
) -> str:
    """Execute one pending Co-Pilot trade proposal into DEMO (Paper) or LIVE (Real Money) account."""
    c = cfg or load_autopilot_config()
    st_db = store or AutopilotStore()
    bk = broker or LocalPaperBroker()
    prop = st_db.get_proposal(prop_id)
    if not prop or prop["status"] != "PENDING":
        return f"Proposal #{prop_id} is no longer pending."

    sym = str(prop["ticker"]).upper()
    action = str(prop["action"]).upper()
    side = "BUY" if action in ("BUY", "ADD") else "SELL"
    notional = float(prop["notional_dollars"])
    live_p, feed = fetch_realtime_quote(sym, fallback=float(prop["price"]))
    total_friction = c.fee_bps + c.slippage_bps
    acct_mode = c.account_mode.upper()

    tracker = _tracker_for_store(st_db)
    try:
        if acct_mode == "LIVE":
            # Strict 4-lock safety guard before touching real money!
            validate_live_order_safety(c, notional, st_db)
            res = submit_alpaca_order(
                ticker=sym,
                side=side,
                notional_dollars=notional,
                entry_price=live_p,
                account_mode="LIVE",
                stop_loss=prop["stop_loss"],
                take_profit=prop["take_profit"],
                close_position=(action == "SELL"),
            )
            ord_id = str(res.get("id") or "")
            st_db.record_broker_execution("LIVE", sym, side, notional, ord_id)
            msg = f"[LIVE REAL MONEY] Approved #{prop_id} → Alpaca LIVE {side} {sym} ${notional:,.2f} @ ${live_p:,.2f} ({feed}, id={ord_id})"
        elif c.use_alpaca_paper:
            res = submit_alpaca_order(
                ticker=sym,
                side=side,
                notional_dollars=notional,
                entry_price=live_p,
                account_mode="DEMO",
                stop_loss=prop["stop_loss"],
                take_profit=prop["take_profit"],
                close_position=(action == "SELL"),
            )
            ord_id = str(res.get("id") or "")
            st_db.record_broker_execution("DEMO", sym, side, notional, ord_id)
            msg = f"[DEMO PAPER] Approved #{prop_id} → Alpaca Paper {side} {sym} ${notional:,.0f} @ ${live_p:,.2f} ({feed}, id={ord_id})"
        else:
            bk.execute_order(
                ticker=sym,
                side=side,
                notional_dollars=notional,
                price=live_p,
                fee_bps=total_friction,
                stop_loss=prop["stop_loss"] if side == "BUY" else None,
                take_profit=prop["take_profit"] if side == "BUY" else None,
                source="autopilot_approved",
                rationale=f"[DEMO] Co-Pilot Approved #{prop_id}: {prop['rationale']}",
            )
            st_db.record_broker_execution("DEMO", sym, side, notional, "local_sqlite")
            msg = f"[DEMO PAPER] Approved #{prop_id} → Local Paper {side} {sym} ${notional:,.0f} @ ${live_p:,.2f} ({feed}, {total_friction:.0f}bps friction)"
    except Exception as exc:
        inc = tracker.capture(
            "ui_approval",
            exc,
            ticker=sym,
            severity="ERROR",
            context={"proposal_id": prop_id, "action": action, "side": side, "notional_dollars": notional, "account_mode": acct_mode},
            include_traceback=True,
            send_discord=c.send_discord_alerts,
            alert_fn=send_alert_message,
        )
        st_db.log_event("ERROR", f"APPROVAL ERROR (#INC-{inc.id}) {action} {sym}: {exc}", severity="ERROR")
        raise

    st_db.mark_proposal(prop_id, "APPROVED")
    st_db.log_event("EXECUTION", msg, severity="WARNING" if acct_mode == "LIVE" else "SUCCESS")

    # Send plain-English execution confirmation card to Discord
    if c.send_discord_alerts:
        try:
            exp = explain_autopilot_proposal_layman(
                ticker=sym,
                action=action,
                notional_dollars=notional,
                price=live_p,
                stop_loss=prop["stop_loss"],
                take_profit=prop["take_profit"],
                confluence_score=float(prop.get("confluence_score") or 0.0),
                news_status=str(prop.get("news_status") or ""),
                asset_full_name=asset_name(sym),
                asset_plain_desc=asset_description(sym),
                asset_category=asset_category(sym),
            )
            links = asset_links(sym)
            tag_lbl = "🔴 LIVE REAL MONEY" if acct_mode == "LIVE" else ("🔵 ALPACA PAPER" if c.use_alpaca_paper else "🔵 LOCAL PAPER")
            stop_txt = f"${float(prop['stop_loss']):,.2f}" if prop.get("stop_loss") else "None"
            tp_txt = f"${float(prop['take_profit']):,.2f}" if prop.get("take_profit") else "None"
            state_map = {
                "BUY": ("🟢 POSITION OPENED", "OPENED", "Brand-new position opened"),
                "ADD": ("🔵 POSITION ADDED", "ADDED", "Added more to existing position"),
                "TRIM": ("🟠 POSITION TRIMMED", "TRIMMED", "Partially closed position"),
                "SELL": ("🏁 POSITION CLOSED", "CLOSED", "Fully exited position to cash"),
            }
            title_tag, state_lbl, state_plain = state_map.get(action, ("✅ ORDER FILLED", side, f"Order executed ({side})"))
            fill_tbl = format_discord_table(
                ["Metric", "Value", "Plain English"],
                [
                    ["Position Status", state_lbl, state_plain],
                    ["Money Traded", f"${notional:,.0f}", f"~{exp['shares']:.3f} shares @ ${live_p:,.2f}"],
                    ["Profit Goal", tp_txt, f"Could gain +${float(exp['gain_dollars']):,.0f} (+{float(exp['gain_pct']):.1f}%)"],
                    ["Safety Stop", stop_txt, f"Max risk -${float(exp['loss_dollars']):,.0f} (-{float(exp['loss_pct']):.1f}%)"],
                    ["Ride & News", str(exp["bumpiness"])[:18], str(exp["news_plain"])[:38]],
                ],
                alignments=["l", "r", "l"],
                max_col_width=40,
                max_width=92,
            )
            guide = format_column_guide(
                [
                    ("Position Status", "OPENED (new), ADDED (more), TRIMMED (partial sell), CLOSED (full exit)"),
                    ("Profit Goal", "target price & % upside"),
                    ("Safety Stop", "auto-sell price to cap loss"),
                ]
            )
            send_alert_message(
                msg,
                channel="autopilot",
                discord_payload={
                    "username": "Sentinel AI · Execution",
                    "content": (
                        f"### {title_tag} [{tag_lbl}]: {sym} (${notional:,.0f})\n"
                        f"**What is {sym}?** {exp['what_it_is']}\n"
                        f"{fill_tbl}\n{guide}\n"
                        f"🔗 [Yahoo Finance](<{links['yahoo']}>) · [TradingView](<{links['tradingview']}>)"
                    ),
                },
            )
        except Exception:
            pass

    return msg


def trigger_master_kill_switch(
    flatten_all_positions: bool = True,
    reason: str = "Manual Master Kill-Switch activated by user",
    cfg_path=None,
    broker: LocalPaperBroker | None = None,
    journal: DerivativesPaperJournal | None = None,
    store: AutopilotStore | None = None,
) -> list[str]:
    """Emergency safety brake: pause Autopilot, cancel pending queue, and optionally flatten all paper books to cash."""
    cfg = load_autopilot_config(cfg_path) if cfg_path else load_autopilot_config()
    was_live = cfg.account_mode.upper() == "LIVE"
    cfg.kill_switch_active = True
    cfg.kill_switch_reason = reason
    cfg.live_trading_armed = False  # Always disarm LIVE trading on kill-switch!
    cfg.mode = "PAUSED"
    if cfg_path:
        save_autopilot_config(cfg, cfg_path)
    else:
        save_autopilot_config(cfg)

    st_db = store or AutopilotStore()
    bk = broker or LocalPaperBroker()
    dj = journal or DerivativesPaperJournal()

    actions: list[str] = [f"KILL-SWITCH ACTIVE: Autopilot set to PAUSED & LIVE disarmed ({reason})."]
    cancelled = st_db.cancel_all_pending()
    if cancelled:
        actions.append(f"Cancelled {cancelled} pending Co-Pilot proposal(s).")

    # If LIVE or Alpaca Paper keys are active, also cancel open broker orders (and flatten if requested)
    if was_live:
        keys = load_broker_keys()
        if keys["alpaca_live_api_key"] and keys["alpaca_live_secret_key"]:
            try:
                actions.extend(emergency_cancel_and_flatten_alpaca("LIVE", close_positions=flatten_all_positions))
            except Exception as exc:
                actions.append(f"Alpaca LIVE cancel error: {exc}")
    elif cfg.use_alpaca_paper:
        keys = load_broker_keys()
        if keys["alpaca_demo_api_key"] and keys["alpaca_demo_secret_key"]:
            try:
                actions.extend(emergency_cancel_and_flatten_alpaca("DEMO", close_positions=flatten_all_positions))
            except Exception as exc:
                actions.append(f"Alpaca DEMO cancel error: {exc}")

    if flatten_all_positions:
        # 1. Flatten all open Stock/ETF Paper positions
        pos_map = bk.get_positions_raw()
        for sym, pos in pos_map.items():
            live_p, _ = fetch_realtime_quote(sym, fallback=float(pos["avg_cost"]))
            val = float(pos["shares"]) * live_p
            if val > 0.5:
                bk.execute_order(
                    ticker=sym,
                    side="SELL",
                    notional_dollars=val,
                    price=live_p,
                    fee_bps=cfg.fee_bps + cfg.slippage_bps,
                    source="master_kill_switch",
                    rationale=f"Emergency flatten: {reason}",
                )
                actions.append(f"Flattened Stock/ETF {sym} (${val:,.2f} @ ${live_p:,.2f}).")

        # 2. Flatten all open Options & Futures Paper positions
        open_d = dj.list_positions(status="OPEN")
        price_cache: dict[str, float] = {}
        if not open_d.empty:
            for _, row in open_d.iterrows():
                r = row.to_dict()
                out = mark_derivatives_position_live(r, price_cache=price_cache)
                dj.close_position(int(r["id"]), exit_spot=out.live_underlying_price, realized_pnl=out.pnl_dollars)
                actions.append(
                    f"Flattened {r['asset_type']} #{r['id']} {r['ticker']} (Realized P&L ${out.pnl_dollars:+,.2f})."
                )

    summary = " | ".join(actions)
    st_db.log_event("KILL_SWITCH", summary, severity="CRITICAL")
    if cfg.send_discord_alerts:
        try:
            ks_rows = [[f"#{i + 1}", a] for i, a in enumerate(actions[:12])]
            ks_tbl = format_discord_table(
                ["Step", "Emergency Action Taken"],
                ks_rows,
                alignments=["r", "l"],
                max_col_width=82,
                max_width=92,
            )
            ks_guide = format_column_guide(
                [("Step", "order actions ran"), ("Emergency Action Taken", "what was paused, cancelled, or closed")]
            )
            send_alert_message(
                f"🚨 **MASTER KILL-SWITCH TRIGGERED**\n{summary}",
                channel="market_alerts",
                discord_payload={
                    "username": "Sentinel AI · Guard",
                    "content": f"### 🚨 Master Kill-Switch Activated\n{ks_tbl}\n{ks_guide}",
                },
            )
        except Exception:
            pass
    return actions


def send_daily_discord_briefing(
    label: str = "Daily Market & Autopilot Briefing",
    cfg: AutopilotConfig | None = None,
    broker: LocalPaperBroker | None = None,
    journal: DerivativesPaperJournal | None = None,
    ledger: LivePredictionLedger | None = None,
) -> list[str]:
    """Compile and send a rich Morning/Evening briefing embed to Discord."""
    c = cfg or load_autopilot_config()
    bk = broker or LocalPaperBroker()
    dj = journal or DerivativesPaperJournal()
    led = ledger or LivePredictionLedger()

    vix = evaluate_vix_regime()
    macro = evaluate_macro_calendar_shield()
    drift = evaluate_model_drift_guard(led)

    # Pull live Alpaca Paper/Live account if active, else Local SQLite Paper
    alp_info = None
    if c.account_mode.upper() == "LIVE" or c.use_alpaca_paper:
        try:
            alp_info = get_alpaca_account_info(c.account_mode.upper())
        except Exception:
            alp_info = None

    pos_raw = bk.get_positions_raw()
    live_prices = {sym: fetch_realtime_quote(sym, fallback=p["avg_cost"])[0] for sym, p in pos_raw.items()}
    snap = bk.get_snapshot(live_prices, record_history=False)
    spy_live, spy_feed = fetch_realtime_quote("SPY", fallback=0.0)

    deriv_open = dj.list_positions(status="OPEN")
    deriv_pnl = 0.0
    deriv_inv = 0.0
    p_cache: dict[str, float] = dict(live_prices)
    if not deriv_open.empty:
        for _, r in deriv_open.iterrows():
            out = mark_derivatives_position_live(r.to_dict(), price_cache=p_cache)
            deriv_inv += out.invested
            deriv_pnl += out.pnl_dollars

    sc = led.get_scorecard()
    hit_txt = f"{sc['hit_rate_pct']:.1f}%" if sc.get("hit_rate_pct") is not None else "Pending"

    ch = compute_live_challenge_status()
    ch_cfg = ch.config
    today_pnl_d = float(alp_info["day_pnl"]) if alp_info is not None else (snap.total_equity * (snap.daily_pnl_pct / 100.0))
    today_pnl_pct = float(alp_info["day_pnl_pct"]) if alp_info is not None else float(snap.daily_pnl_pct)
    today_word = "Up today" if today_pnl_d >= 0 else "Down today"
    total_word = "Gain since start" if ch.pnl_dollars >= 0 else "Loss since start"
    vs_goal_word = (
        f"Beating {ch_cfg.benchmark_ticker} by +{ch.alpha_vs_benchmark_pct:.2f}%"
        if ch.alpha_vs_benchmark_pct >= 0
        else f"Behind {ch_cfg.benchmark_ticker} by {ch.alpha_vs_benchmark_pct:.2f}%"
    )

    ch_tbl = format_discord_table(
        ["Metric", "Value", "Plain English"],
        [
            ["Started With", f"${ch_cfg.initial_capital:,.2f}", f"Start {ch_cfg.start_date} (Day {ch.day_number}/{ch_cfg.duration_days} · {ch.days_remaining}d left)"],
            ["Worth Now", f"${ch.current_equity:,.2f}", f"Invested ${ch.invested_value:,.0f} · Safe Cash ${ch.current_cash:,.0f}"],
            ["Today ($ / %)", f"{fmt_signed_usd(today_pnl_d)} ({today_pnl_pct:+.2f}%)", today_word],
            ["Total ($ / %)", f"{fmt_signed_usd(ch.pnl_dollars)} ({ch.return_pct:+.2f}%)", total_word],
            [f"Goal vs {ch_cfg.benchmark_ticker}", f"{ch.alpha_vs_benchmark_pct:+.2f}%", vs_goal_word],
            [f"{ch_cfg.benchmark_ticker} Benchmark", f"{ch.benchmark_return_pct:+.2f}%", f"${ch_cfg.benchmark_start_price:,.2f} -> ${ch.benchmark_live_price:,.2f}"],
        ],
        alignments=["l", "r", "l"],
        max_col_width=44,
        max_width=92,
    )
    ch_guide = format_column_guide(
        [
            ("Today ($ / %)", "how much we gained or lost today"),
            ("Total ($ / %)", "total profit or loss since day 1"),
            (f"Goal vs {ch_cfg.benchmark_ticker}", "+% means beating S&P 500 goal, -% means behind"),
        ]
    )

    shield_tbl = format_discord_table(
        ["Safety Shield", "Status", "Size Cap", "Plain English"],
        [
            ["Market Mood (VIX)", vix.regime, f"{vix.size_multiplier:.2f}x", f"VIX {vix.vix_level:.1f}" if vix.vix_level is not None else "VIX unavailable"],
            ["Fed / CPI News", macro.status, f"{macro.size_multiplier:.2f}x", macro.upcoming_events[0][:34] if macro.upcoming_events else "No major Fed/CPI event"],
            ["AI Report Card", drift.status, f"{drift.size_multiplier:.2f}x", f"Direction hit rate: {hit_txt}"],
            ["S&P 500 (SPY)", f"${spy_live:,.2f}", "Benchmark", spy_feed],
        ],
        alignments=["l", "l", "r", "l"],
        max_col_width=36,
        max_width=92,
    )

    story_line = format_origin_story(
        start_date=ch_cfg.start_date,
        initial_capital=ch_cfg.initial_capital,
        current_value=ch.current_equity,
        day_number=ch.day_number,
        duration_days=ch_cfg.duration_days,
        today_pnl_dollars=today_pnl_d,
        today_pnl_pct=today_pnl_pct,
        benchmark_ticker=ch_cfg.benchmark_ticker,
        alpha_vs_benchmark_pct=ch.alpha_vs_benchmark_pct,
    )
    sections: list[str] = [
        f"### 📊 {label} ({c.account_mode} · {c.mode})",
        story_line,
        f"**🏆 Active Challenge: {ch_cfg.name}**",
        ch_tbl,
        ch_guide,
        "**🛡️ Today's Safety Checks**",
        shield_tbl,
        format_column_guide([("Size Cap", "1.00x = full normal trade size, 0.80x = 80% size, 0.50x = half size")]),
    ]

    if alp_info is not None:
        hold_rows = []
        for p in alp_info.get("positions", [])[:12]:
            sym_p = str(p.get("symbol", "")).upper()
            mv = float(p.get("market_value") or 0.0)
            day_u = float(p.get("unrealized_intraday_pl") or 0.0)
            day_upct = float(p.get("unrealized_intraday_plpc") or 0.0) * 100.0
            upl = float(p.get("unrealized_pl") or 0.0)
            upl_pct = float(p.get("unrealized_plpc") or 0.0) * 100.0
            hold_rows.append(
                [
                    sym_p,
                    "OPEN",
                    f"${mv:,.0f}",
                    f"{fmt_signed_usd(day_u, 0)} ({day_upct:+.1f}%)",
                    f"{fmt_signed_usd(upl, 0)} ({upl_pct:+.1f}%)",
                ]
            )
        hold_tbl = format_discord_table(
            ["Ticker", "State", "Worth Now", "Today ($ / %)", "Total ($ / %)"],
            hold_rows,
            alignments=["l", "l", "r", "r", "r"],
            max_col_width=22,
            max_width=92,
            empty_text="100% Cash (no open positions)",
        )
        hold_guide = format_column_guide(
            [
                ("State", "OPEN = currently held live position"),
                ("Worth Now", "current value of shares"),
                ("Today ($ / %)", "profit/loss just today"),
                ("Total ($ / %)", "profit/loss since we bought it"),
            ]
        )
        sections.extend([f"**💼 Alpaca {alp_info['account_mode']} Holdings ({alp_info['positions_count']} OPEN)**", hold_tbl, hold_guide])
    else:
        loc_rows = [
            ["Total Value", f"${snap.total_equity:,.2f}", f"Safe Cash ${snap.cash:,.2f}"],
            ["Today %", f"{snap.daily_pnl_pct:+.2f}%", "Move vs yesterday"],
            ["Total Return", f"{snap.total_return_pct:+.2f}%", f"Drawdown {snap.drawdown_pct:.2f}%"],
        ]
        loc_tbl = format_discord_table(["Metric", "Value", "Plain English"], loc_rows, alignments=["l", "r", "l"], max_col_width=34, max_width=92)
        sections.extend(["**💼 Local Stock/ETF Paper Portfolio**", loc_tbl])

    deriv_ret_pct = (deriv_pnl / deriv_inv * 100.0) if deriv_inv > 0 else 0.0
    deriv_closed = dj.list_positions(status="CLOSED")
    b80_txt = f"{sc['band_80_pct']:.1f}%" if sc.get("band_80_pct") is not None else "Pending"
    health = IncidentTracker().get_health_summary(hours=24)
    health_val = f"{health['open_count']} open" if health["open_count"] else "0 open bugs"
    books_tbl = format_discord_table(
        ["Book / Report", "State", "Value / Score", "Plain English"],
        [
            ["Options & Futures", f"{len(deriv_open)} OPEN / {len(deriv_closed)} CLOSED", f"{fmt_signed_usd(deriv_pnl)} ({deriv_ret_pct:+.1f}%)", f"Reserved ${deriv_inv:,.0f}"],
            ["AI Forecast Ledger", f"{sc['graded']} / {sc['total']} graded", f"{sc['pending']} pending", "Checked against real closes"],
            ["AI Accuracy", f"Dir Hit: {hit_txt}", f"80% Band: {b80_txt}", "Higher = more accurate AI"],
            ["System Health", health["status"], health_val, health["summary_plain"][:34]],
        ],
        alignments=["l", "l", "r", "l"],
        max_col_width=34,
        max_width=92,
    )
    sections.extend(["**📐 Options/Futures, AI Report Card & System Health**", books_tbl])

    payload = {
        "username": "Sentinel AI · Autopilot",
        "content": "\n".join(sections),
    }
    plain = f"{label} ({c.account_mode}/{c.mode}): VIX={vix.regime}, SPY=${spy_live:,.2f}"
    return send_alert_message(plain, discord_payload=payload, channel="daily_briefings")


def _finalize_and_report_cycle(
    res: AutopilotCycleResult,
    cfg: AutopilotConfig,
    store: AutopilotStore,
    note: str = "",
) -> AutopilotCycleResult:
    """Build a uniform summary, log the CYCLE event, and dispatch Discord alerts for any alert-worthy outcome."""
    mkt_tag = "Market OPEN" if res.market_open else "Market CLOSED"
    total_exits = res.stock_exits_triggered + res.deriv_exits_triggered
    parts = [
        f"{res.trailing_stops_updated} trailing stops",
        f"{total_exits} exits",
        f"{res.proposals_queued} queued ({res.new_proposals} new)",
        f"{res.auto_trades_executed} auto-executed",
    ]
    if res.skipped_pending_orders:
        parts.append(f"{res.skipped_pending_orders} pending skipped")
    parts.append(f"{res.news_blocks} news blocks")
    if res.predictions_graded:
        parts.append(f"{res.predictions_graded} graded")
    if res.execution_errors:
        parts.append(f"{res.execution_errors} errors")

    header = f"Cycle done ({res.mode} · {mkt_tag} · Shield {res.combined_risk_multiplier:.2f}x)"
    summary_line = f"{header}: {', '.join(parts)}."
    if note:
        summary_line = f"{summary_line} {note}"

    res.summary = summary_line
    log_sev = "CRITICAL" if res.circuit_breaker_tripped else ("WARNING" if res.execution_errors else "INFO")
    store.log_event("CYCLE", summary_line, severity=log_sev)

    should_alert = bool(
        res.circuit_breaker_tripped
        or res.execution_errors
        or res.auto_trades_executed
        or total_exits
        or res.new_proposals
    )
    if cfg.send_discord_alerts and should_alert:
        total_closed = res.positions_closed + total_exits
        mode_short = {"FULL_AUTO_PAPER": "AUTO PAPER", "CO_PILOT": "CO-PILOT", "PAUSED": "PAUSED"}.get(res.mode, res.mode)
        cyc_rows: list[list[object]] = [
            ["Account Mode", mode_short, "US Market OPEN (live trading active)" if res.market_open else "US Market CLOSED (waiting for 9:30 AM ET)"],
            ["Safety Shield", f"{res.combined_risk_multiplier:.2f}x", f"{int(round(res.combined_risk_multiplier * 100))}% of max position size allowed"],
            ["Positions Opened", f"{res.positions_opened}", "New buys / additions placed this cycle"],
            ["Positions Closed", f"{total_closed}", f"Exits, trims & stops closed ({res.trailing_stops_updated} trails moved)"],
            ["Pending Ideas", f"{res.proposals_queued} ({res.new_proposals} new)", "Waiting for approval (not opened yet)"],
        ]
        if res.skipped_pending_orders:
            cyc_rows.append(["Pending Skipped", f"{res.skipped_pending_orders}", "Skipped because an order is already open"])
        if res.news_blocks:
            cyc_rows.append(["News Blocks", f"{res.news_blocks}", "Buys blocked by red-flag headlines"])
        if res.execution_errors:
            cyc_rows.append(["Errors", f"{res.execution_errors}", "Orders or checks that failed (see below)"])

        cyc_tbl = format_discord_table(
            ["Check", "Result", "Plain English"],
            cyc_rows,
            alignments=["l", "r", "l"],
            max_col_width=46,
            max_width=92,
        )

        # Full-width Actions / Trades table (up to 92 chars — zero abbreviations, zero wrapping!)
        if res.action_rows:
            shown_rows = res.action_rows[:8]
            extra = len(res.action_rows) - len(shown_rows)
            has_trade_cols = any(r[1] != "—" or r[2] != "—" for r in shown_rows)
            if has_trade_cols:
                act_tbl = format_discord_table(
                    ["Status", "Ticker", "Amount", "Price", "Goal / Realized P&L"],
                    shown_rows,
                    alignments=["l", "l", "r", "r", "l"],
                    max_col_width=40,
                    max_width=92,
                )
                act_guide = format_column_guide(
                    [
                        ("Status", "OPENED (new position), ADDED (bought more), TRIMMED (sold part), CLOSED (fully exited), IDEA (waiting for approval — NOT opened yet)"),
                        ("Amount", "dollars traded"),
                        ("Goal / Realized P&L", "target gain & stop risk on opens, or realized profit/loss on closes"),
                    ]
                )
            else:
                compact_rows = [[r[0], r[4]] for r in shown_rows]
                act_tbl = format_discord_table(
                    ["Status", "Event Detail"],
                    compact_rows,
                    alignments=["l", "l"],
                    max_col_width=76,
                    max_width=92,
                )
                act_guide = format_column_guide(
                    [("Status", "CLOSED (exited) or TRAIL UP (stop moved up)"), ("Event Detail", "what triggered this cycle")]
                )
        elif res.actions_taken:
            shown = res.actions_taken[:8]
            extra = len(res.actions_taken) - len(shown)
            act_tbl = format_discord_table(
                ["#", "Event / Outcome"],
                [[f"#{i + 1}", a] for i, a in enumerate(shown)],
                alignments=["r", "l"],
                max_col_width=82,
                max_width=92,
            )
            act_guide = format_column_guide([("Event / Outcome", "exact trade, exit, or safety notice this cycle")])
        else:
            extra = 0
            act_tbl = ""
            act_guide = ""

        if res.circuit_breaker_tripped:
            title = f"🚨 Autopilot Circuit-Breaker Tripped ({res.mode})"
        elif res.execution_errors and not res.auto_trades_executed:
            title = f"⚠️ Autopilot Execution Error ({res.mode})"
        elif res.positions_opened and total_closed:
            title = f"🔄 Positions OPENED ({res.positions_opened}) & CLOSED ({total_closed}) · {res.mode}"
        elif total_closed:
            title = f"🏁 Position(s) CLOSED ({total_closed}) · {res.mode}"
        elif res.positions_opened:
            title = f"🟢 Position(s) OPENED ({res.positions_opened}) · {res.mode}"
        elif res.new_proposals:
            title = f"💡 {res.new_proposals} New Trade Idea(s) — NOT Opened Yet ({res.mode})"
        else:
            title = f"🤖 Autopilot Cycle Report ({res.mode})"

        origin_line = ""
        try:
            ch_live = compute_live_challenge_status()
            origin_line = format_origin_story(
                start_date=ch_live.config.start_date,
                initial_capital=ch_live.config.initial_capital,
                current_value=ch_live.current_equity,
                day_number=ch_live.day_number,
                duration_days=ch_live.config.duration_days,
                benchmark_ticker=ch_live.config.benchmark_ticker,
                alpha_vs_benchmark_pct=ch_live.alpha_vs_benchmark_pct,
                label="Account Story",
            )
        except Exception:
            origin_line = ""

        desc_parts = [f"### {title}"]
        if origin_line:
            desc_parts.append(origin_line)
        desc_parts.append(cyc_tbl)
        if act_tbl:
            desc_parts.append("**Positions & Events This Cycle:**\n" + act_tbl)
            if extra > 0:
                desc_parts.append(f"• …and {extra} more (see Dashboard → Autopilot Log)")
            desc_parts.append(act_guide)
        if res.error_details:
            err_block = "\n".join(res.error_details[:4])
            if len(err_block) > 750:
                err_block = err_block[:747] + "..."
            desc_parts.append(
                f"**🐛 Captured Error Details (saved in Bug Tracker & `data/incidents.jsonl`):**\n```\n{err_block}\n```"
            )
        if note:
            desc_parts.append(f"**Note:** {note}")

        payload = {
            "username": "Sentinel AI · Autopilot",
            "content": "\n".join(desc_parts),
        }
        try:
            send_alert_message(
                f"🤖 **Autopilot Update:** {summary_line}",
                channel="autopilot",
                discord_payload=payload,
            )
            if res.circuit_breaker_tripped:
                send_alert_message(
                    f"🚨 **AUTOPILOT CIRCUIT-BREAKER:** {summary_line}",
                    channel="market_alerts",
                    discord_payload=payload,
                )
        except Exception:
            pass

    return res


def run_autopilot_cycle(
    forecaster: TimesFM2p5Forecaster,
    cfg: AutopilotConfig | None = None,
    broker: LocalPaperBroker | None = None,
    journal: DerivativesPaperJournal | None = None,
    ledger: LivePredictionLedger | None = None,
    store: AutopilotStore | None = None,
    force_scan_even_if_paused: bool = False,
    ignore_market_hours: bool = False,
) -> AutopilotCycleResult:
    """Execute one complete autonomous monitoring, risk-shield, trailing-stop, and signal cycle."""
    c = cfg or load_autopilot_config()
    bk = broker or LocalPaperBroker()
    dj = journal or DerivativesPaperJournal()
    led = ledger or LivePredictionLedger()
    st_db = store or AutopilotStore()
    tracker = _tracker_for_store(st_db)
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # 1. Evaluate all 3 Intelligence Shields
    vix_rep = evaluate_vix_regime()
    macro_rep = evaluate_macro_calendar_shield() if c.enable_macro_shield else MacroShieldReport("DISABLED", 1.0, [], "Macro shield disabled.")
    drift_rep = evaluate_model_drift_guard(led) if c.enable_drift_guard else DriftGuardReport("DISABLED", 0, None, None, 1.0, "Drift guard disabled.")
    combined_mult = round(min(vix_rep.size_multiplier, macro_rep.size_multiplier, drift_rep.size_multiplier), 2)

    # 1b. Evaluate US equity market open/closed status early so every exit path reports it accurately
    market_is_open = True
    market_status_txt = "Market hours check bypassed"
    if not ignore_market_hours:
        market_is_open, market_status_txt = _check_market_open_for_execution(c)

    res = AutopilotCycleResult(
        timestamp=now_str,
        mode=c.mode,
        kill_switch_active=c.kill_switch_active,
        vix_report=vix_rep,
        macro_report=macro_rep,
        drift_report=drift_rep,
        combined_risk_multiplier=combined_mult,
        market_open=market_is_open,
    )

    # 2. Always auto-grade matured predictions in the Prediction Ledger
    try:
        graded = led.grade_due_predictions()
        res.predictions_graded = graded
        if graded > 0:
            msg = f"Auto-graded {graded} matured prediction(s) in Live Prediction Ledger."
            res.actions_taken.append(msg)
            st_db.log_event("LEDGER", msg, severity="INFO")
    except Exception as exc:
        inc = tracker.capture(
            "prediction_ledger",
            exc,
            severity="WARNING",
            include_traceback=True,
            send_discord=c.send_discord_alerts,
            alert_fn=send_alert_message,
        )
        st_db.log_event("ERROR", f"Prediction Ledger grading error (#INC-{inc.id}): {exc}", severity="WARNING")

    # 2b. Offline Stop-Loss / Trailing-Stop / Target Bar-by-Bar Catch-Up (catches hits while PC was off!)
    if c.account_mode.upper() == "DEMO":
        try:
            rep = replay_missed_stops_and_targets(c, broker=bk, journal=dj, store=st_db)
            res.trailing_stops_updated += rep.trailing_stops_ratcheted
            res.stock_exits_triggered += rep.stock_stops_filled + rep.stock_targets_filled
            res.deriv_exits_triggered += rep.deriv_closed
            res.actions_taken.extend(rep.events)
            for ev in rep.events:
                ev_tag = "CLOSED" if ("STOP" in ev.upper() or "TARGET" in ev.upper() or "CLOSED" in ev.upper()) else "TRAIL UP"
                res.action_rows.append([ev_tag, "—", "—", "—", ev])
        except Exception as exc:
            inc = tracker.capture(
                "stop_replay",
                exc,
                severity="WARNING",
                include_traceback=True,
                send_discord=c.send_discord_alerts,
                alert_fn=send_alert_message,
            )
            st_db.log_event("ERROR", f"Offline stop replay error (#INC-{inc.id}): {exc}", severity="WARNING")

    # 3. Sync active broker state (Alpaca Paper/Live OR Local SQLite Paper) + Trailing Stops
    use_alpaca = c.account_mode.upper() == "LIVE" or c.use_alpaca_paper
    alp_info: dict[str, object] | None = None
    alp_open_orders: list[dict[str, object]] = []
    pending_buy_syms: set[str] = set()
    pending_sell_syms: set[str] = set()
    alpaca_open_orders_ok = True

    if use_alpaca:
        try:
            alp_info = get_alpaca_account_info(c.account_mode.upper())
        except Exception as exc:
            inc = tracker.capture(
                "alpaca_sync",
                exc,
                severity="WARNING",
                context={"stage": "account_info", "account_mode": c.account_mode},
                send_discord=c.send_discord_alerts,
                alert_fn=send_alert_message,
            )
            st_db.log_event("ERROR", f"Alpaca account sync error (#INC-{inc.id}): {exc}", severity="WARNING")
        if market_is_open:
            try:
                alp_open_orders = get_alpaca_open_orders(c.account_mode.upper())
                pending_buy_syms, pending_sell_syms = extract_pending_order_symbols(alp_open_orders)
            except Exception as exc:
                # Fail closed on auto-execution if we cannot verify pending broker orders
                alpaca_open_orders_ok = False
                res.execution_errors += 1
                inc = tracker.capture(
                    "alpaca_sync",
                    exc,
                    severity="ERROR",
                    context={"stage": "open_orders", "account_mode": c.account_mode},
                    send_discord=False,
                )
                err_msg = f"Could not read Alpaca open orders (#INC-{inc.id}: {exc}); skipping auto-execution this cycle to prevent duplicate orders."
                res.actions_taken.append(err_msg)
                res.error_details.append(f"[#INC-{inc.id}] {inc.title}: {exc}")
                st_db.log_event("ERROR", err_msg, severity="WARNING")

    # Local SQLite Stock/ETF trailing stops & hard stops (always check if any local positions exist)
    pos_raw = bk.get_positions_raw()
    price_cache: dict[str, float] = {}
    for sym, pos in pos_raw.items():
        live_p, _ = fetch_realtime_quote(sym, fallback=float(pos["avg_cost"]))
        price_cache[sym] = live_p
        # Ratchet trailing stop upward as winners rise!
        if c.trailing_stop_pct > 0 and sym != "SGOV" and live_p > float(pos["avg_cost"]):
            candidate_stop = round(live_p * (1.0 - c.trailing_stop_pct / 100.0), 2)
            cur_stop = float(pos.get("stop_loss") or 0.0)
            if candidate_stop > cur_stop + 0.01:
                _update_stock_trailing_stop(bk, sym, candidate_stop)
                res.trailing_stops_updated += 1
                msg = f"Trailing stop ratcheted UP on {sym}: ${cur_stop:,.2f} → ${candidate_stop:,.2f} (live ${live_p:,.2f})."
                res.actions_taken.append(msg)
                res.action_rows.append(["TRAIL UP", sym, "—", f"${live_p:,.2f}", f"Stop ${cur_stop:,.2f}->${candidate_stop:,.2f}"])
                st_db.log_event("TRAILING_STOP", msg, severity="INFO")

    # Trigger any hit Local Paper stop-losses or take-profits
    if price_cache:
        triggered = bk.check_and_trigger_stops(price_cache, fee_bps=c.fee_bps + c.slippage_bps)
        for t_msg in triggered:
            res.stock_exits_triggered += 1
            res.actions_taken.append(t_msg)
            res.action_rows.append(["CLOSED", "—", "—", "—", t_msg])
            st_db.log_event("AUTO_EXIT", t_msg, severity="WARNING")

    # Ratchet Alpaca server-side trailing stops on winning positions during market hours
    if use_alpaca and alp_info is not None and alpaca_open_orders_ok and market_is_open and c.trailing_stop_pct > 0:
        for p in alp_info.get("positions", []):
            sym = str(p.get("symbol") or "").strip().upper()
            avg_c = float(p.get("avg_entry_price") or 0.0)
            live_p = float(p.get("current_price") or 0.0)
            held_q = float(p.get("qty") or 0.0)
            if not sym or sym == "SGOV" or held_q <= 1e-8 or live_p <= avg_c or avg_c <= 0:
                continue
            cand_stop = round(live_p * (1.0 - c.trailing_stop_pct / 100.0), 2)
            try:
                did_update, trail_msg = ratchet_alpaca_trailing_stop(
                    ticker=sym,
                    held_qty=held_q,
                    live_price=live_p,
                    candidate_stop=cand_stop,
                    open_orders=alp_open_orders,
                    account_mode=c.account_mode.upper(),
                )
                if did_update and trail_msg:
                    res.trailing_stops_updated += 1
                    res.actions_taken.append(trail_msg)
                    res.action_rows.append(["TRAIL UP", sym, "—", f"${live_p:,.2f}", f"Alpaca stop -> ${cand_stop:,.2f}"])
                    st_db.log_event("TRAILING_STOP", trail_msg, severity="INFO")
            except Exception as exc:
                st_db.log_event("TRAILING_STOP", f"Alpaca trailing stop skip for {sym}: {exc}", severity="WARNING")

    # 4. Monitor open Options & Futures Paper positions (50% profit, 45% stop, 21 DTE, bracket stops)
    d_exits, d_notes = _manage_open_derivatives_positions(c, dj, st_db, price_cache)
    res.deriv_exits_triggered += d_exits
    res.actions_taken.extend(d_notes)
    for dn in d_notes:
        res.action_rows.append(["CLOSED", "—", "—", "—", dn])

    # 5. Check Daily Loss & Max Drawdown Circuit-Breakers against the ACTIVE account (Alpaca AND Local Paper worst-case)
    snap = bk.get_snapshot(price_cache, record_history=not use_alpaca)
    active_daily_pnl_pct = float(snap.daily_pnl_pct)
    active_drawdown_pct = float(snap.drawdown_pct)
    if use_alpaca and alp_info is not None and float(alp_info.get("equity") or 0.0) > 0:
        alp_eq = float(alp_info["equity"])
        alp_day_pnl = float(alp_info.get("day_pnl_pct") or 0.0)
        _hwm, alp_dd_pct = st_db.record_broker_equity_drawdown(c.account_mode.upper(), alp_eq)
        active_daily_pnl_pct = min(active_daily_pnl_pct, alp_day_pnl)
        active_drawdown_pct = min(active_drawdown_pct, alp_dd_pct)

    if active_daily_pnl_pct <= -abs(c.daily_loss_limit_pct):
        c.kill_switch_active = True
        c.kill_switch_reason = f"Daily loss circuit-breaker hit ({active_daily_pnl_pct:.2f}% ≤ -{c.daily_loss_limit_pct:.1f}%)"
        c.mode = "PAUSED"
        save_autopilot_config(c)
        res.kill_switch_active = True
        res.circuit_breaker_tripped = True
        res.mode = "PAUSED"
        msg = f"CIRCUIT-BREAKER TRIPPED: {c.kill_switch_reason} — new entries frozen!"
        res.actions_taken.append(msg)
        st_db.log_event("CIRCUIT_BREAKER", msg, severity="CRITICAL")
        return _finalize_and_report_cycle(res, c, st_db, note=msg)

    if active_drawdown_pct <= -abs(c.max_drawdown_limit_pct):
        c.kill_switch_active = True
        c.kill_switch_reason = f"Max drawdown kill-switch hit ({active_drawdown_pct:.2f}% ≤ -{c.max_drawdown_limit_pct:.1f}%)"
        c.mode = "PAUSED"
        save_autopilot_config(c)
        res.kill_switch_active = True
        res.circuit_breaker_tripped = True
        res.mode = "PAUSED"
        msg = f"CIRCUIT-BREAKER TRIPPED: {c.kill_switch_reason} — new entries frozen!"
        res.actions_taken.append(msg)
        st_db.log_event("CIRCUIT_BREAKER", msg, severity="CRITICAL")
        return _finalize_and_report_cycle(res, c, st_db, note=msg)

    if c.kill_switch_active or (c.mode == "PAUSED" and not force_scan_even_if_paused):
        reason_note = (
            f"Kill-switch active ({c.kill_switch_reason}) — monitoring only."
            if c.kill_switch_active
            else "Monitoring only (PAUSED); no new entries."
        )
        return _finalize_and_report_cycle(res, c, st_db, note=reason_note)

    # 5b. Market-Hours Guard: never auto-execute market orders while the US equity market is closed!
    # (Prevents queuing stale off-hours orders and prevents repeated duplicate orders before the 9:30 AM ET open.)
    if c.mode == "FULL_AUTO_PAPER" and not market_is_open:
        return _finalize_and_report_cycle(
            res,
            c,
            st_db,
            note=f"{market_status_txt} — skipping auto-execution until market open.",
        )

    # 6. Run GPU TimesFM Signal Scan with Shield-Adjusted Risk Guardrails
    # Use real Alpaca Paper/Live equity & open positions when connected, else Local SQLite Paper
    scan_equity = snap.total_equity
    scan_positions = snap.positions
    scan_daily_pnl = active_daily_pnl_pct
    scan_live_prices: dict[str, float] = dict(price_cache)
    if use_alpaca and alp_info is not None and float(alp_info.get("equity") or 0.0) > 0:
        scan_equity = float(alp_info["equity"])
        scan_daily_pnl = float(alp_info.get("day_pnl_pct") or 0.0)
        scan_positions = {}
        for p in alp_info.get("positions", []):
            sym_p = str(p["symbol"]).upper()
            cur_p = float(p.get("current_price") or 0.0)
            scan_positions[sym_p] = {
                "shares": float(p.get("qty") or 0.0),
                "avg_cost": float(p.get("avg_entry_price") or 0.0),
                "live_price": cur_p,
                "market_value": float(p.get("market_value") or 0.0),
            }
            if cur_p > 0:
                scan_live_prices[sym_p] = cur_p

    eff_max_pos = max(4.0, round(c.max_position_pct * combined_mult, 1))
    eff_target_vol = max(5.0, round(c.target_annual_vol_pct * combined_mult, 1))
    guardrails = RiskGuardrails(
        max_position_pct=eff_max_pos,
        min_cash_reserve_pct=c.min_cash_reserve_pct,
        target_annual_vol_pct=eff_target_vol,
        max_risk_per_trade_pct=c.max_risk_per_trade_pct,
        max_drawdown_pct=c.max_drawdown_limit_pct,
    )
    universe = list(dict.fromkeys((c.universe or []) + list(scan_positions.keys())))
    suggestions, data_errs = generate_trade_suggestions(
        tickers=universe,
        forecaster=forecaster,
        portfolio_equity=scan_equity,
        current_positions=scan_positions,
        current_daily_pnl_pct=scan_daily_pnl,
        current_drawdown_pct=active_drawdown_pct,
        horizon_days=c.horizon_days,
        guardrails=guardrails,
        check_earnings=True,
        live_prices=scan_live_prices or None,
    )
    for d_err in data_errs:
        sym_err = d_err.split(":", 1)[0].strip().upper() if ":" in d_err else ""
        tracker.capture(
            "signal_data",
            d_err,
            ticker=sym_err,
            severity="WARNING",
            context={"stage": "generate_trade_suggestions"},
            send_discord=False,
        )
        st_db.log_event("DATA_WARNING", f"Signal scan data warning: {d_err}", severity="WARNING")

    actionable = [s for s in suggestions if s.action in ("BUY", "ADD", "TRIM", "SELL") and abs(s.suggested_dollars) >= 25.0]
    for sig in actionable:
        news_rep = (
            check_news_red_flags(sig.ticker)
            if (c.enable_news_shield and sig.action in ("BUY", "ADD"))
            else None
        )
        news_status = news_rep.status if news_rep else "SKIPPED"
        trade_dollars = abs(sig.suggested_dollars)

        if news_rep and news_rep.block_buy:
            res.news_blocks += 1
            msg = f"NEWS SHIELD BLOCKED {sig.action} {sig.ticker}: {news_rep.summary}"
            res.actions_taken.append(msg)
            res.action_rows.append(["NEWS BLOCK", sig.ticker, f"${trade_dollars:,.0f}", f"${sig.current_price:,.2f}", news_rep.summary[:24]])
            st_db.log_event("NEWS_SHIELD", msg, severity="WARNING")
            continue
        if news_rep and news_rep.size_multiplier < 1.0:
            trade_dollars = round(trade_dollars * news_rep.size_multiplier, 2)

        side_word = "BUY" if sig.action in ("BUY", "ADD") else "SELL"
        eli5 = (
            f"AI suggests to **{side_word} ${trade_dollars:,.0f}** of **{sig.ticker}** ({sig.name}) at **${sig.current_price:,.2f}**. "
            f"TimesFM expects **{sig.projected_move_pct:+.1f}%** over {c.horizon_days} days; "
            f"safety stop at **${sig.stop_loss_price:,.2f}**, goal at **${sig.take_profit_price:,.2f}**. "
            f"Shields: VIX={vix_rep.regime}, News={news_status}."
        )

        # Safety Lock: LIVE real-money accounts ALWAYS require Co-Pilot 1-click approval (never unattended full-auto)
        allow_auto_exec = (
            c.mode == "FULL_AUTO_PAPER"
            and c.account_mode.upper() == "DEMO"
            and not c.kill_switch_active
        )
        if allow_auto_exec:
            sym_u = sig.ticker.strip().upper()
            if c.use_alpaca_paper and not alpaca_open_orders_ok:
                res.skipped_pending_orders += 1
                continue
            if c.use_alpaca_paper and side_word == "BUY" and sym_u in pending_buy_syms:
                res.skipped_pending_orders += 1
                st_db.log_event(
                    "PENDING_ORDER_SKIP",
                    f"Skipped auto BUY {sym_u}: an open BUY order is already pending on Alpaca.",
                    severity="INFO",
                )
                continue
            if c.use_alpaca_paper and side_word == "SELL" and sym_u in pending_sell_syms:
                res.skipped_pending_orders += 1
                st_db.log_event(
                    "PENDING_ORDER_SKIP",
                    f"Skipped auto SELL {sym_u}: an open market SELL order is already pending on Alpaca.",
                    severity="INFO",
                )
                continue
            # Anti-churn filter: skip tiny <1.5% / <$250 nibbles on stocks we already own
            min_rebal_dollars = max(250.0, scan_equity * 0.015)
            if sig.action in ("ADD", "TRIM") and trade_dollars < min_rebal_dollars:
                continue
            # Anti-whipsaw cooldown: don't flip a freshly traded ticker within min_hold_hours
            # unless it's a sharp collapse (Downtrend or score < 35).
            if c.min_hold_hours > 0:
                last_ts = st_db.get_last_trade_timestamp(sym_u, c.account_mode.upper())
                if last_ts is not None:
                    hrs_since = (datetime.now(timezone.utc) - last_ts).total_seconds() / 3600.0
                    is_emergency_exit = (
                        sig.action == "SELL"
                        and (sig.trend == "Downtrend" or sig.confluence_score < 35.0)
                    )
                    if hrs_since < c.min_hold_hours and not is_emergency_exit:
                        st_db.log_event(
                            "COOLDOWN_SKIP",
                            f"Skipped {sig.action} {sym_u}: last traded {hrs_since:.1f}h ago (< {c.min_hold_hours:.0f}h anti-whipsaw cooldown).",
                            severity="INFO",
                        )
                        continue
            total_friction = c.fee_bps + c.slippage_bps
            try:
                if c.use_alpaca_paper:
                    ord_res = submit_alpaca_order(
                        ticker=sig.ticker,
                        side=side_word,
                        notional_dollars=trade_dollars,
                        entry_price=sig.current_price,
                        account_mode="DEMO",
                        stop_loss=sig.stop_loss_price if side_word == "BUY" else None,
                        take_profit=sig.take_profit_price if side_word == "BUY" else None,
                        close_position=(sig.action == "SELL"),
                    )
                    st_db.record_broker_execution("DEMO", sig.ticker, side_word, trade_dollars, str(ord_res.get("id") or ""))
                    if side_word == "BUY":
                        pending_buy_syms.add(sym_u)
                    else:
                        pending_sell_syms.add(sym_u)
                else:
                    bk.execute_order(
                        ticker=sig.ticker,
                        side=side_word,
                        notional_dollars=trade_dollars,
                        price=sig.current_price,
                        fee_bps=total_friction,
                        stop_loss=sig.stop_loss_price if side_word == "BUY" else None,
                        take_profit=sig.take_profit_price if side_word == "BUY" else None,
                        source="autopilot_full_auto",
                        rationale=f"Full-Auto ({vix_rep.regime} {combined_mult:.2f}x): {sig.rationale}",
                    )
                    st_db.record_broker_execution("DEMO", sig.ticker, side_word, trade_dollars, "local_sqlite")
                if side_word == "BUY":
                    try:
                        led_lo10 = sig.raw_lo10_price if sig.raw_lo10_price > 0 else sig.stop_loss_price
                        led_hi90 = sig.raw_hi90_price if sig.raw_hi90_price > 0 else sig.take_profit_price
                        led.log_prediction(
                            ticker=sig.ticker,
                            origin_date=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                            horizon_days=c.horizon_days,
                            spot_price=sig.current_price,
                            pred_mid=sig.current_price * (1.0 + sig.projected_move_pct / 100.0),
                            pred_lo10=led_lo10,
                            pred_hi90=led_hi90,
                            source="autopilot_full_auto",
                        )
                    except Exception:
                        pass
                res.auto_trades_executed += 1
                goal_pct = ((sig.take_profit_price / sig.current_price) - 1.0) * 100.0 if sig.current_price > 0 else 0.0
                stop_pct = ((sig.stop_loss_price / sig.current_price) - 1.0) * 100.0 if sig.current_price > 0 else 0.0
                existing_pos = scan_positions.get(sym_u)
                if side_word == "BUY":
                    res.positions_opened += 1
                    status_lbl = "ADDED" if (sig.action == "ADD" or existing_pos) else "OPENED"
                    gain_d = trade_dollars * (goal_pct / 100.0)
                    risk_d = trade_dollars * (abs(stop_pct) / 100.0)
                    detail_txt = f"Goal {goal_pct:+.1f}% (+${gain_d:,.0f}) · Stop {stop_pct:+.1f}% (-${risk_d:,.0f})"
                else:
                    res.positions_closed += 1
                    status_lbl = "TRIMMED" if sig.action == "TRIM" else "CLOSED"
                    avg_c = float((existing_pos or {}).get("avg_cost") or 0.0)
                    if avg_c > 0 and sig.current_price > 0:
                        est_ret = ((sig.current_price / avg_c) - 1.0) * 100.0
                        est_pnl = trade_dollars * (1.0 - (avg_c / sig.current_price))
                        pnl_word = "profit" if est_pnl >= 0 else "loss"
                        detail_txt = f"Realized {fmt_signed_usd(est_pnl, 0)} ({est_ret:+.1f}% {pnl_word})"
                    else:
                        detail_txt = f"Exited @ ${sig.current_price:,.2f}"
                msg = f"{status_lbl} {sig.ticker} ${trade_dollars:,.0f} @ ${sig.current_price:,.2f} ({detail_txt} · Score {sig.confluence_score:.0f}/100)"
                res.actions_taken.append(msg)
                res.action_rows.append(
                    [
                        status_lbl,
                        sig.ticker,
                        f"${trade_dollars:,.0f}",
                        f"${sig.current_price:,.2f}",
                        detail_txt,
                    ]
                )
                st_db.log_event("AUTO_EXECUTION", msg, severity="SUCCESS")
            except Exception as exc:
                res.execution_errors += 1
                inc = tracker.capture(
                    "broker_order",
                    exc,
                    ticker=sig.ticker,
                    severity="ERROR",
                    context={
                        "action": sig.action,
                        "side": side_word,
                        "notional_dollars": round(trade_dollars, 2),
                        "price": sig.current_price,
                        "account_mode": c.account_mode,
                        "use_alpaca_paper": c.use_alpaca_paper,
                    },
                    include_traceback=True,
                    send_discord=False,
                )
                err_msg = f"AUTO-EXEC ERROR {side_word} {sig.ticker} (#INC-{inc.id}): {exc}"
                res.actions_taken.append(err_msg)
                res.action_rows.append(
                    ["ERROR", sig.ticker, f"${trade_dollars:,.0f}", f"${sig.current_price:,.2f}", f"#INC-{inc.id}: {inc.title[:30]}"]
                )
                res.error_details.append(f"[#INC-{inc.id} · {side_word} {sig.ticker}] {inc.plain_english}\nRaw: {exc}")
                st_db.log_event("ERROR", err_msg, severity="ERROR")
        else:
            # A re-scan refreshes an already-pending proposal; only a genuinely new one is alert-worthy.
            is_new_proposal = not st_db.has_pending_proposal(sig.ticker, sig.action)
            st_db.queue_proposal(
                ticker=sig.ticker,
                action=sig.action,
                notional_dollars=trade_dollars,
                price=sig.current_price,
                stop_loss=sig.stop_loss_price,
                take_profit=sig.take_profit_price,
                confluence_score=sig.confluence_score,
                news_status=news_status,
                eli5_summary=eli5,
                rationale=sig.rationale,
            )
            res.proposals_queued += 1
            if is_new_proposal:
                res.new_proposals += 1
                goal_pct = ((sig.take_profit_price / sig.current_price) - 1.0) * 100.0 if sig.current_price > 0 else 0.0
                idea_tag = {"BUY": "IDEA:OPEN", "ADD": "IDEA:ADD", "TRIM": "IDEA:TRIM", "SELL": "IDEA:CLOSE"}.get(sig.action, f"IDEA:{sig.action}")
                res.actions_taken.append(
                    f"NEW PROPOSAL ({idea_tag}) {sig.ticker} ${trade_dollars:,.0f} @ ${sig.current_price:,.2f} "
                    f"(Score {sig.confluence_score:.0f}/100) — awaiting your approval"
                )
                res.action_rows.append(
                    [
                        idea_tag,
                        sig.ticker,
                        f"${trade_dollars:,.0f}",
                        f"${sig.current_price:,.2f}",
                        f"{goal_pct:+.1f}% ({sig.confluence_score:.0f}/100)",
                    ]
                )

    return _finalize_and_report_cycle(res, c, st_db)
