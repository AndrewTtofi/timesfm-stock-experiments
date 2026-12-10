from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from app.analytics import asset_category, asset_description, asset_links, asset_name
from src.evaluation.prediction_ledger import LivePredictionLedger
from src.models.timesfm_2p5 import TimesFM2p5Forecaster
from src.trading.alerts import send_alert_message
from src.trading.plain_english import explain_autopilot_proposal_layman
from src.trading.autopilot_state import (
    AutopilotConfig,
    AutopilotStore,
    load_autopilot_config,
    save_autopilot_config,
)
from src.trading.broker_bridge import (
    emergency_cancel_and_flatten_alpaca,
    extract_pending_order_symbols,
    fetch_realtime_quote,
    get_alpaca_account_info,
    get_alpaca_market_clock,
    get_alpaca_open_orders,
    load_broker_keys,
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
    news_blocks: int = 0
    market_open: bool = True
    skipped_pending_orders: int = 0
    execution_errors: int = 0
    circuit_breaker_tripped: bool = False
    summary: str = ""
    actions_taken: list[str] = field(default_factory=list)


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
            send_alert_message(
                msg,
                channel="autopilot",
                discord_payload={
                    "username": "Sentinel AI · Execution",
                    "embeds": [
                        {
                            "title": f"✅ Order Filled [{tag_lbl}]: {side} {sym} (${notional:,.0f})",
                            "description": (
                                f"**What is {sym}?** {exp['what_it_is']}\n\n"
                                f"• **Money Going In:** `${notional:,.0f}` (~`{exp['shares']:.3f}` shares @ `${live_p:,.2f}`)\n"
                                f"• **Could Gain (Goal {tp_txt}):** `+$ {float(exp['gain_dollars']):,.0f}` (`+{float(exp['gain_pct']):.1f}%`)\n"
                                f"• **Could Lose (Safety Brake {stop_txt}):** `-${float(exp['loss_dollars']):,.0f}` (`-{float(exp['loss_pct']):.1f}%`)\n"
                                f"• **Ride & News:** {exp['bumpiness']} · {exp['news_plain']}\n"
                                f"[Yahoo Finance]({links['yahoo']}) · [TradingView]({links['tradingview']})"
                            ),
                            "color": 0xEF4444 if acct_mode == "LIVE" else 0x10B981,
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                        }
                    ],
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

    # If LIVE Alpaca keys were active, also cancel open live broker orders (and flatten if requested)
    if was_live:
        keys = load_broker_keys()
        if keys["alpaca_live_api_key"] and keys["alpaca_live_secret_key"]:
            try:
                actions.extend(emergency_cancel_and_flatten_alpaca("LIVE", close_positions=flatten_all_positions))
            except Exception as exc:
                actions.append(f"Alpaca LIVE cancel error: {exc}")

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
            send_alert_message(
                f"🚨 **MASTER KILL-SWITCH TRIGGERED**\n{summary}",
                channel="market_alerts",
                discord_payload={
                    "username": "Sentinel AI · Guard",
                    "embeds": [
                        {
                            "title": "🚨 Master Kill-Switch Activated",
                            "description": "\n".join(f"• {a}" for a in actions),
                            "color": 0xEF4444,
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                        }
                    ],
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
    fields: list[dict[str, object]] = [
        {
            "name": f"🏆 Active Challenge: {ch_cfg.name}",
            "value": (
                f"**Timeline:** Day `{ch.day_number}` of `{ch_cfg.duration_days}` (`{ch.days_remaining}d left` · `{ch_cfg.start_date}` → `{ch_cfg.end_date}`)\n"
                f"**Initial Capital:** `${ch_cfg.initial_capital:,.2f}` → **Current Value:** `${ch.current_equity:,.2f}` (`{ch.pnl_dollars:+,.2f}` / `{ch.return_pct:+.2f}%`)\n"
                f"**Currently Invested:** `${ch.invested_value:,.2f}` · **Safe Cash:** `${ch.current_cash:,.2f}`\n"
                f"**vs. {ch_cfg.benchmark_ticker} Benchmark:** `${ch_cfg.benchmark_start_price:,.2f}` → `${ch.benchmark_live_price:,.2f}` (`{ch.benchmark_return_pct:+.2f}%`) · **Alpha:** `{ch.alpha_vs_benchmark_pct:+.2f}%`\n"
                f"**Verdict:** {ch.verdict_plain}"
            ),
            "inline": False,
        },
        {
            "name": "🛡️ Today's Plain-English Safety Checks",
            "value": (
                f"**Market Mood:** `{vix.regime}` — {vix.summary}\n"
                f"**Big News / Fed Days:** `{macro.status}` — {macro.summary}\n"
                f"**AI Report Card:** `{drift.status}` — {drift.summary}\n"
                f"**S&P 500 Benchmark (`SPY`):** `${spy_live:,.2f}` ({spy_feed})"
            ),
            "inline": False,
        }
    ]

    if alp_info is not None:
        pos_lines = []
        for p in alp_info.get("positions", [])[:8]:
            sym_p = str(p.get("symbol", ""))
            mv = float(p.get("market_value") or 0.0)
            upl = float(p.get("unrealized_pl") or 0.0)
            upl_pct = float(p.get("unrealized_plpc") or 0.0) * 100.0
            pos_lines.append(f"`{sym_p}`: `${mv:,.0f}` (`{upl:+,.2f}` / `{upl_pct:+.1f}%`)")
        pos_summary = " · ".join(pos_lines) if pos_lines else "No open positions yet (100% cash)"
        fields.append(
            {
                "name": f"💼 Alpaca {alp_info['account_mode']} Account (`{alp_info['account_number']}`)",
                "value": (
                    f"**Total Value:** `${alp_info['equity']:,.2f}` · **Cash:** `${alp_info['cash']:,.2f}` · "
                    f"**Today's Move:** `${alp_info['day_pnl']:+,.2f}` (`{alp_info['day_pnl_pct']:+.2f}%`)\n"
                    f"**Holdings ({alp_info['positions_count']}):** {pos_summary}"
                ),
                "inline": False,
            }
        )
    else:
        fields.append(
            {
                "name": "💼 Local Stock/ETF Paper Portfolio",
                "value": (
                    f"**Equity:** `${snap.total_equity:,.2f}` · **Cash:** `${snap.cash:,.2f}` · "
                    f"**Return:** `{snap.total_return_pct:+.2f}%` · **Drawdown:** `{snap.drawdown_pct:.2f}%`"
                ),
                "inline": False,
            }
        )

    fields.extend(
        [
            {
                "name": "📐 Options & Futures Paper Book",
                "value": (
                    f"**Open Positions:** `{len(deriv_open)}` · **Capital Reserved:** `${deriv_inv:,.2f}` · "
                    f"**Est. Live P&L:** `${deriv_pnl:+,.2f}`"
                ),
                "inline": False,
            },
            {
                "name": "🎯 Live AI Prediction Report Card",
                "value": f"**Total Logged:** `{sc['total']}` · **Graded:** `{sc['graded']}` · **Direction Hit Rate:** `{hit_txt}`",
                "inline": False,
            },
        ]
    )

    eq_color = 0xEF4444 if c.kill_switch_active else (
        0x10B981 if ((alp_info["day_pnl"] >= 0) if alp_info else (snap.total_return_pct >= 0)) else 0xF59E0B
    )
    payload = {
        "username": "Sentinel AI · Autopilot",
        "embeds": [
            {
                "title": f"📊 {label} ({c.account_mode} · {c.mode})",
                "color": eq_color,
                "fields": fields,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        ],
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
        shown = res.actions_taken[:8]
        extra = len(res.actions_taken) - len(shown)
        bullets = "\n".join(f"• {a}" for a in shown)
        if extra > 0:
            bullets += f"\n• …and {extra} more (see Dashboard → Autopilot Log)"
        description = f"{summary_line}\n\n{bullets}" if bullets else summary_line

        if res.circuit_breaker_tripped:
            title = f"🚨 Autopilot Circuit-Breaker Tripped ({res.mode})"
            color = 0xEF4444
        elif res.execution_errors and not res.auto_trades_executed:
            title = f"⚠️ Autopilot Execution Error ({res.mode})"
            color = 0xEF4444
        elif res.execution_errors or total_exits:
            title = f"🤖 Autopilot Cycle Report ({res.mode})"
            color = 0xF59E0B
        else:
            title = f"🤖 Autopilot Cycle Report ({res.mode})"
            color = 0x10B981

        payload = {
            "username": "Sentinel AI · Autopilot",
            "embeds": [
                {
                    "title": title,
                    "description": description,
                    "color": color,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
            ],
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
    except Exception:
        pass

    # 2b. Offline Stop-Loss / Trailing-Stop / Target Bar-by-Bar Catch-Up (catches hits while PC was off!)
    if c.account_mode.upper() == "DEMO":
        try:
            rep = replay_missed_stops_and_targets(c, broker=bk, journal=dj, store=st_db)
            res.trailing_stops_updated += rep.trailing_stops_ratcheted
            res.stock_exits_triggered += rep.stock_stops_filled + rep.stock_targets_filled
            res.deriv_exits_triggered += rep.deriv_closed
            res.actions_taken.extend(rep.events)
        except Exception:
            pass

    # 3. Monitor open Stock/ETF positions (Trailing Stops + Hard Stops + Circuit Breakers)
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
                st_db.log_event("TRAILING_STOP", msg, severity="INFO")

    # Trigger any hit stop-losses or take-profits
    if price_cache:
        triggered = bk.check_and_trigger_stops(price_cache, fee_bps=c.fee_bps + c.slippage_bps)
        for t_msg in triggered:
            res.stock_exits_triggered += 1
            res.actions_taken.append(t_msg)
            st_db.log_event("AUTO_EXIT", t_msg, severity="WARNING")

    # 4. Monitor open Options & Futures Paper positions (50% profit, 45% stop, 21 DTE, bracket stops)
    d_exits, d_notes = _manage_open_derivatives_positions(c, dj, st_db, price_cache)
    res.deriv_exits_triggered += d_exits
    res.actions_taken.extend(d_notes)

    # 5. Check Daily Loss & Max Drawdown Circuit-Breakers
    snap = bk.get_snapshot(price_cache, record_history=True)
    if snap.daily_pnl_pct <= -abs(c.daily_loss_limit_pct):
        c.kill_switch_active = True
        c.kill_switch_reason = f"Daily loss circuit-breaker hit ({snap.daily_pnl_pct:.2f}% ≤ -{c.daily_loss_limit_pct:.1f}%)"
        c.mode = "PAUSED"
        save_autopilot_config(c)
        res.kill_switch_active = True
        res.circuit_breaker_tripped = True
        res.mode = "PAUSED"
        msg = f"CIRCUIT-BREAKER TRIPPED: {c.kill_switch_reason} — new entries frozen!"
        res.actions_taken.append(msg)
        st_db.log_event("CIRCUIT_BREAKER", msg, severity="CRITICAL")
        return _finalize_and_report_cycle(res, c, st_db, note=msg)

    if snap.drawdown_pct <= -abs(c.max_drawdown_limit_pct):
        c.kill_switch_active = True
        c.kill_switch_reason = f"Max drawdown kill-switch hit ({snap.drawdown_pct:.2f}% ≤ -{c.max_drawdown_limit_pct:.1f}%)"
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
    scan_daily_pnl = snap.daily_pnl_pct
    pending_buy_syms: set[str] = set()
    pending_sell_syms: set[str] = set()
    alpaca_open_orders_ok = True
    if c.account_mode.upper() == "LIVE" or c.use_alpaca_paper:
        try:
            a_info = get_alpaca_account_info(c.account_mode.upper())
            if float(a_info["equity"]) > 0:
                scan_equity = float(a_info["equity"])
                scan_daily_pnl = float(a_info["day_pnl_pct"])
                scan_positions = {
                    str(p["symbol"]).upper(): {
                        "shares": float(p.get("qty") or 0.0),
                        "avg_cost": float(p.get("avg_entry_price") or 0.0),
                        "live_price": float(p.get("current_price") or 0.0),
                        "market_value": float(p.get("market_value") or 0.0),
                    }
                    for p in a_info.get("positions", [])
                }
        except Exception:
            pass
        try:
            open_orders = get_alpaca_open_orders(c.account_mode.upper())
            pending_buy_syms, pending_sell_syms = extract_pending_order_symbols(open_orders)
        except Exception as exc:
            # Fail closed on auto-execution if we cannot verify pending broker orders
            alpaca_open_orders_ok = False
            res.execution_errors += 1
            err_msg = f"Could not read Alpaca open orders ({exc}); skipping auto-execution this cycle to prevent duplicate orders."
            res.actions_taken.append(err_msg)
            st_db.log_event("ERROR", err_msg, severity="WARNING")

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
    suggestions, _errs = generate_trade_suggestions(
        tickers=universe,
        forecaster=forecaster,
        portfolio_equity=scan_equity,
        current_positions=scan_positions,
        current_daily_pnl_pct=scan_daily_pnl,
        current_drawdown_pct=snap.drawdown_pct,
        horizon_days=c.horizon_days,
        guardrails=guardrails,
        check_earnings=True,
    )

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
                        led.log_prediction(
                            ticker=sig.ticker,
                            origin_date=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                            horizon_days=c.horizon_days,
                            spot_price=sig.current_price,
                            pred_mid=sig.current_price * (1.0 + sig.projected_move_pct / 100.0),
                            pred_lo10=sig.stop_loss_price,
                            pred_hi90=sig.take_profit_price,
                            source="autopilot_full_auto",
                        )
                    except Exception:
                        pass
                res.auto_trades_executed += 1
                msg = f"FULL-AUTO {side_word} {sig.ticker} ${trade_dollars:,.0f} @ ${sig.current_price:,.2f} (Score {sig.confluence_score:.0f}/100)"
                res.actions_taken.append(msg)
                st_db.log_event("AUTO_EXECUTION", msg, severity="SUCCESS")
            except Exception as exc:
                res.execution_errors += 1
                err_msg = f"AUTO-EXEC ERROR {side_word} {sig.ticker}: {exc}"
                res.actions_taken.append(err_msg)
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
                res.actions_taken.append(
                    f"NEW PROPOSAL {sig.action} {sig.ticker} ${trade_dollars:,.0f} @ ${sig.current_price:,.2f} "
                    f"(Score {sig.confluence_score:.0f}/100) — awaiting your approval"
                )

    return _finalize_and_report_cycle(res, c, st_db)
