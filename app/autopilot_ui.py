from __future__ import annotations

import html
from typing import Callable

import pandas as pd
import streamlit as st

from app.analytics import (
    asset_category,
    asset_description,
    asset_links,
    asset_name,
    get_full_asset_directory,
)
from src.models.timesfm_2p5 import TimesFM2p5Forecaster
from src.trading.plain_english import explain_autopilot_proposal_layman
from src.trading.autopilot_engine import (
    approve_proposal,
    run_autopilot_cycle,
    send_daily_discord_briefing,
    trigger_master_kill_switch,
)
from src.trading.autopilot_state import (
    AutopilotConfig,
    AutopilotStore,
    load_autopilot_config,
    save_autopilot_config,
)
from src.trading.broker_bridge import (
    get_alpaca_account_info,
    get_broker_connectivity_status,
    load_broker_keys,
    save_broker_keys,
)
from src.trading.challenge import compute_live_challenge_status
from src.trading.incident_tracker import IncidentTracker, format_incident_report_for_ai
from src.trading.market_shields import (
    evaluate_macro_calendar_shield,
    evaluate_model_drift_guard,
    evaluate_vix_regime,
)


def _badge(label: str, color: str) -> str:
    return (
        f'<span style="background:{color}; color:#0B0F17; padding:2px 10px; '
        f'border-radius:999px; font-size:0.75rem; font-weight:800;">{html.escape(label)}</span>'
    )


def render_autopilot_tab(
    get_forecaster_fn: Callable[[], TimesFM2p5Forecaster],
    section_title_fn: Callable[[str, str], None],
    info_icon_fn: Callable[[str, bool], str],
    column_help_fn: Callable[[list[str]], dict[str, st.column_config.Column]],
) -> None:
    st.subheader(
        "Autopilot Command Center (24/5 Autonomous Paper Engine & Safety Shields)",
        help="Controls your hands-free autonomous trading engine, live VIX/Macro/News/Drift shields, Co-Pilot Approve/Reject queue, real-time broker/data connectors, and the Master Red Kill-Switch. Changes here take effect immediately for both the UI and the background Docker daemon.",
    )

    cfg = load_autopilot_config()
    store = AutopilotStore()
    tracker = IncidentTracker()

    # Compact Active Challenge Banner
    ch = compute_live_challenge_status()
    ch_cfg = ch.config
    st.markdown(
        '<div style="background:#0C1622; border:1px solid #1E3A5F; border-left:4px solid #10B981; border-radius:9px; padding:9px 14px; margin-bottom:12px; display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; font-size:0.86rem;">'
        f'<span>🏆 <b>{html.escape(ch_cfg.name)}</b> · Day <b>{ch.day_number}/{ch_cfg.duration_days}</b> ({ch_cfg.start_date} → {ch_cfg.end_date})</span>'
        f'<span>Initial: <b>${ch_cfg.initial_capital:,.0f}</b> → Now: <b>${ch.current_equity:,.2f}</b> (<b>{ch.return_pct:+.2f}%</b>) · Invested: <b>${ch.invested_value:,.0f}</b> · vs {html.escape(ch_cfg.benchmark_ticker)}: <b>{ch.alpha_vs_benchmark_pct:+.2f}%</b></span>'
        '</div>',
        unsafe_allow_html=True,
    )

    # --- Open Bug / Incident Alert Banner (so errors never go unnoticed!) ---
    sys_health = tracker.get_health_summary(hours=24)
    if sys_health["open_count"] > 0:
        msg_banner = (
            f"🐛 **System Health — {sys_health['open_count']} Open Bug(s) Captured** "
            f"({sys_health['open_occurrences']} total hit(s) · Latest: *{sys_health['latest_title']}*). "
            "Scroll to **Section 6 · System Health & Bug Tracker** below to inspect or copy a bug report for AI."
        )
        if sys_health["critical_open_count"] > 0:
            st.error(msg_banner)
        else:
            st.warning(msg_banner)

    # --- Emergency Kill-Switch Banner if Tripped ---
    if cfg.kill_switch_active:
        st.error(
            f"🚨 **MASTER KILL-SWITCH ACTIVE** — All autonomous entries are frozen. Reason: *{cfg.kill_switch_reason or 'Manual freeze'}*"
        )
        if st.button("Reset Kill-Switch & Unlock Autopilot", key="ap_unlock_ks"):
            cfg.kill_switch_active = False
            cfg.kill_switch_reason = ""
            save_autopilot_config(cfg)
            store.log_event("KILL_SWITCH", "Kill-switch manually reset by user.", severity="INFO")
            st.success("Kill-Switch unlocked! Choose CO-PILOT or FULL-AUTO PAPER below when ready.")
            st.rerun()

    # --- Section 0: DEMO vs LIVE Account Switcher ---
    section_title_fn(
        "0. Active Trading Account: DEMO (Paper Trading) vs. LIVE (Real Brokerage Money)",
        "Switch between your risk-free DEMO paper account and your real-money LIVE brokerage account. DEMO and LIVE use completely separate API keys, separate endpoints, and LIVE enforces a 4-lock safety guard (must type 'ENABLE LIVE', hard per-order & daily dollar caps, and 1-click Co-Pilot approval required).",
    )
    acct_choices = {
        "DEMO": "🔵 DEMO Account (Paper Trading · Virtual Money · 100% Safe)",
        "LIVE": "🔴 LIVE Account (Real Brokerage API · Actual Money)",
    }
    rev_acct = {v: k for k, v in acct_choices.items()}
    is_live = cfg.account_mode.upper() == "LIVE"

    ac1, ac2 = st.columns([2.2, 1.4])
    with ac1:
        picked_acct_lbl = st.radio(
            "Select Active Account",
            list(acct_choices.values()),
            index=1 if is_live else 0,
            horizontal=True,
            key="ap_account_mode_radio",
        )
        new_acct = rev_acct[picked_acct_lbl]
        if new_acct != cfg.account_mode.upper():
            cfg.account_mode = new_acct
            if new_acct == "LIVE":
                # Safety lock: switching to LIVE always forces CO_PILOT and starts DISARMED!
                cfg.mode = "CO_PILOT"
                cfg.live_trading_armed = False
            save_autopilot_config(cfg)
            store.log_event("ACCOUNT_MODE", f"Switched active trading account to {new_acct}.", severity="WARNING" if new_acct == "LIVE" else "INFO")
            st.rerun()
    with ac2:
        if is_live:
            spent_today = store.get_today_live_notional()
            st.metric(
                "LIVE Spend Today vs. Daily Cap",
                f"${spent_today:,.0f} / ${cfg.max_live_daily_dollars:,.0f}",
                "ARMED" if cfg.live_trading_armed else "DISARMED (Read-Only)",
                help="Hard daily spend ceiling across all LIVE orders submitted today.",
            )
        else:
            st.metric(
                "Active Account Safety",
                "DEMO · Virtual $",
                "Zero Real Cash Risk",
                help="All trades in DEMO mode stay inside your Local SQLite Paper Book or Alpaca Paper server.",
            )

    # Show Live Account Arming Panel & Real Balance Preview when LIVE is selected
    if is_live:
        lv_l, lv_r = st.columns([1.4, 1.2])
        with lv_l:
            st.markdown(
                f"""<div class="exec-card" style="border-left-color:#EF4444; background:#1B0E12;">
                  <h4 style="color:#FCA5A5; margin-bottom:4px;">LIVE Real-Money Safety Lock ({'ARMED' if cfg.live_trading_armed else 'DISARMED — Safe Read-Only'})</h4>
                  <p style="font-size:0.84rem; color:#FECACA; margin-bottom:6px;">
                    In LIVE mode, unattended Full-Auto is <b>disabled</b> (every order requires your 1-click approval),
                    single orders are capped at <b>${cfg.max_live_order_dollars:,.0f}</b>, and daily spend is capped at <b>${cfg.max_live_daily_dollars:,.0f}</b>.
                  </p>
                </div>""",
                unsafe_allow_html=True,
            )
            lc1, lc2 = st.columns(2)
            new_ord_cap = lc1.number_input("Max Single LIVE Order ($)", min_value=10, max_value=50_000, value=int(cfg.max_live_order_dollars), step=50, key="ap_live_ord_cap")
            new_day_cap = lc2.number_input("Max Daily LIVE Spend ($)", min_value=50, max_value=200_000, value=int(cfg.max_live_daily_dollars), step=100, key="ap_live_day_cap")
            if new_ord_cap != cfg.max_live_order_dollars or new_day_cap != cfg.max_live_daily_dollars:
                cfg.max_live_order_dollars = float(new_ord_cap)
                cfg.max_live_daily_dollars = float(new_day_cap)
                save_autopilot_config(cfg)

            if not cfg.live_trading_armed:
                arm_phrase = st.text_input(
                    "Type ENABLE LIVE to arm real-money order approvals",
                    value="",
                    placeholder="ENABLE LIVE",
                    key="ap_arm_phrase",
                )
                if st.button("Arm LIVE Trading (Co-Pilot Only)", type="primary", disabled=(arm_phrase.strip() != "ENABLE LIVE"), key="ap_arm_btn"):
                    cfg.live_trading_armed = True
                    cfg.mode = "CO_PILOT"
                    save_autopilot_config(cfg)
                    store.log_event("LIVE_ARM", f"LIVE trading ARMED by user (caps: ${cfg.max_live_order_dollars:,.0f}/order, ${cfg.max_live_daily_dollars:,.0f}/day).", severity="WARNING")
                    st.rerun()
            else:
                if st.button("Disarm LIVE Trading (Back to Read-Only Safe Mode)", use_container_width=True, key="ap_disarm_btn"):
                    cfg.live_trading_armed = False
                    save_autopilot_config(cfg)
                    store.log_event("LIVE_ARM", "LIVE trading disarmed by user.", severity="INFO")
                    st.rerun()

        with lv_r:
            st.markdown("**Connected LIVE Brokerage Account (Read-Only Snapshot)**")
            try:
                live_info = get_alpaca_account_info("LIVE")
                bm1, bm2 = st.columns(2)
                bm1.metric("LIVE Equity", f"${live_info['equity']:,.2f}", f"{live_info['day_pnl_pct']:+.2f}% today")
                bm2.metric("LIVE Buying Power", f"${live_info['buying_power']:,.2f}", f"Cash ${live_info['cash']:,.2f}")
                st.caption(f"Account `{live_info['account_number']}` · Status: `{live_info['status']}` · Open Positions: `{live_info['positions_count']}`")
            except Exception as exc:
                st.warning(f"LIVE API not connected yet: {exc}")

    st.divider()

    # --- Section 1: Master Control Bar & Instant Run ---
    section_title_fn(
        "1. Autopilot Mode & Master Controls",
        "PAUSED = monitors nothing automatically; CO-PILOT = scans markets, manages trailing stops & Options 50%/21-DTE exits, and queues new trades for your 1-click Approve/Reject; FULL-AUTO PAPER = executes new paper trades automatically inside your hard guardrails (DEMO only).",
    )

    mode_labels = (
        {
            "PAUSED": "PAUSED (Manual Only)",
            "CO_PILOT": "CO-PILOT (Required for LIVE Real Money)",
        }
        if is_live
        else {
            "PAUSED": "PAUSED (Manual Only)",
            "CO_PILOT": "CO-PILOT (Queue for 1-Click Approval · Recommended)",
            "FULL_AUTO_PAPER": "FULL-AUTO PAPER (Hands-Free Inside Guardrails)",
        }
    )
    rev_modes = {v: k for k, v in mode_labels.items()}

    m1, m2, m3 = st.columns([2.2, 1.3, 1.3])
    with m1:
        picked_mode_lbl = st.radio(
            "Autopilot Execution Mode",
            list(mode_labels.values()),
            index=list(mode_labels.keys()).index(cfg.mode if cfg.mode in mode_labels else "CO_PILOT"),
            horizontal=True,
            key="ap_mode_radio",
        )
        new_mode = rev_modes[picked_mode_lbl]
        if new_mode != cfg.mode:
            cfg.mode = new_mode
            save_autopilot_config(cfg)
            store.log_event("MODE", f"Autopilot mode switched to {new_mode}.", severity="INFO")
            st.rerun()

    with m2:
        st.write("")
        if st.button(
            "Run Autopilot Cycle Now (GPU)",
            type="primary",
            use_container_width=True,
            key="ap_run_now",
            help="Immediately runs a full autonomous scan: updates trailing stops, checks Options 50%/21-DTE & Futures stops, grades Prediction Ledger, evaluates VIX/Macro/News/Drift shields, and queues/executes TimesFM signals.",
        ):
            with st.spinner("Running full Autopilot cycle on GPU (Shields → Stops → TimesFM Signals)..."):
                res = run_autopilot_cycle(
                    forecaster=get_forecaster_fn(),
                    cfg=cfg,
                    store=store,
                    force_scan_even_if_paused=(cfg.mode == "PAUSED"),
                )
            st.session_state["ap_last_cycle"] = res
            banner_msg = res.summary or (
                f"Cycle finished ({res.mode} · Shield {res.combined_risk_multiplier:.2f}×): "
                f"{res.trailing_stops_updated} trailing stops, {res.stock_exits_triggered + res.deriv_exits_triggered} exits, "
                f"{res.proposals_queued} queued, {res.auto_trades_executed} auto-executed, {res.news_blocks} news blocks."
            )
            if res.circuit_breaker_tripped:
                st.error(banner_msg)
            elif res.execution_errors:
                st.warning(banner_msg)
            else:
                st.success(banner_msg)
            if res.actions_taken:
                st.markdown("\n".join(f"- {a}" for a in res.actions_taken[:10]))

    with m3:
        st.write("")
        if st.button(
            "Send Briefing to Discord",
            use_container_width=True,
            key="ap_discord_brief",
            help="Sends a rich Daily Briefing card (Market Shields, Stock/ETF Paper P&L, Options/Futures Book P&L, Prediction Ledger Scorecard) to your saved Discord webhook.",
        ):
            try:
                statuses = send_daily_discord_briefing("On-Demand Autopilot Briefing", cfg=cfg)
                st.info(" · ".join(statuses))
            except Exception as exc:
                st.error(f"Briefing failed: {exc}")

    # --- Section 2: Live Intelligence Shields (Plain-English) ---
    st.divider()
    section_title_fn(
        "2. Automatic Safety Checks (In Plain English)",
        "Before suggesting any trade, Autopilot checks 3 simple safety questions: Is the market panicking? Is there a big government/Fed news event today? And has the AI been accurate lately?",
    )

    last_res = st.session_state.get("ap_last_cycle")
    if last_res is not None:
        vix_rep = last_res.vix_report
        macro_rep = last_res.macro_report
        drift_rep = last_res.drift_report
    else:
        vix_rep = evaluate_vix_regime()
        macro_rep = evaluate_macro_calendar_shield()
        drift_rep = evaluate_model_drift_guard()

    eff_mult = round(
        min(
            vix_rep.size_multiplier,
            macro_rep.size_multiplier if cfg.enable_macro_shield else 1.0,
            drift_rep.size_multiplier if cfg.enable_drift_guard else 1.0,
        ),
        2,
    )

    s1, s2, s3, s4 = st.columns(4)
    vix_col = "#10B981" if vix_rep.regime in ("CALM_BULL", "NORMAL") else ("#F59E0B" if vix_rep.regime == "ELEVATED_STRESS" else "#EF4444")
    mac_col = "#10B981" if macro_rep.status == "CLEAR" else ("#F59E0B" if macro_rep.status == "CAUTION" else "#EF4444")
    drf_col = "#10B981" if drift_rep.status in ("HEALTHY", "WARMING_UP") else "#EF4444"
    mul_col = "#10B981" if eff_mult >= 0.99 else ("#F59E0B" if eff_mult >= 0.60 else "#EF4444")

    vix_plain = {
        "CALM_BULL": "Calm & Sunny",
        "NORMAL": "Normal Weather",
        "ELEVATED_STRESS": "Nervous / Bumpy",
        "CRISIS_MODE": "Storm / Panic!",
    }.get(vix_rep.regime, vix_rep.regime)
    mac_plain = {
        "CLEAR": "Quiet News Day",
        "CAUTION": "Big News Soon",
        "HIGH_IMPACT": "Major Fed / News Day!",
    }.get(macro_rep.status, macro_rep.status)
    drf_plain = {
        "WARMING_UP": "Still Learning",
        "HEALTHY": "AI On Track",
        "DRIFT_WARNING": "AI Needs Caution",
    }.get(drift_rep.status, drift_rep.status)
    pct_size = int(round(eff_mult * 100))

    with s1:
        st.markdown(
            f"""<div class="exec-card" style="border-left-color:{vix_col}; min-height:160px;">
              <div style="margin-bottom:6px;">{_badge(vix_plain, vix_col)}</div>
              <b>Market Mood (Fear Meter)</b>
              <p style="font-size:0.83rem; color:#CBD5E1; margin-top:6px;">{html.escape(vix_rep.summary)}</p>
              <div style="font-size:0.78rem; color:#94A3B8;">US 10-Yr Interest Rate: {f'{vix_rep.tnx_yield_pct:.2f}%' if vix_rep.tnx_yield_pct else 'N/A'}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            f"""<div class="exec-card" style="border-left-color:{mac_col}; min-height:160px;">
              <div style="margin-bottom:6px;">{_badge(mac_plain, mac_col)}</div>
              <b>Big Government / Fed Days</b>
              <p style="font-size:0.83rem; color:#CBD5E1; margin-top:6px;">{html.escape(macro_rep.summary)}</p>
            </div>""",
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            f"""<div class="exec-card" style="border-left-color:{drf_col}; min-height:160px;">
              <div style="margin-bottom:6px;">{_badge(drf_plain, drf_col)}</div>
              <b>AI Self-Check Report Card</b>
              <p style="font-size:0.83rem; color:#CBD5E1; margin-top:6px;">{html.escape(drift_rep.summary)}</p>
            </div>""",
            unsafe_allow_html=True,
        )
    with s4:
        st.markdown(
            f"""<div class="exec-card" style="border-left-color:{mul_col}; min-height:160px;">
              <div style="margin-bottom:6px;">{_badge(f'{pct_size}% BET SIZE TODAY', mul_col)}</div>
              <b>Today's Safety Throttle</b>
              <p style="font-size:0.83rem; color:#CBD5E1; margin-top:6px;">Because of today's market mood & news events, the AI is investing at <b>{pct_size}%</b> of normal size to protect your money.</p>
            </div>""",
            unsafe_allow_html=True,
        )

    # --- Section 3: Co-Pilot Approval Queue (100% Plain-English Cards!) ---
    st.divider()
    pending_df = store.list_proposals(status="PENDING")
    section_title_fn(
        f"3. What Autopilot Wants to Invest In ({len(pending_df)} Waiting for Your OK)",
        "Every suggested investment is translated into everyday English: what the company/fund actually is, how much money goes in, how much you could make, and how much you could lose if the safety brake triggers.",
    )

    if pending_df.empty:
        st.info("No pending trades right now. Click **Run Autopilot Cycle Now (GPU)** above to see what the AI recommends today.")
    else:
        def _md_b(text: str) -> str:
            parts = html.escape(text).split("**")
            return "".join(f"<b>{p}</b>" if i % 2 == 1 else p for i, p in enumerate(parts))

        # Precompute layman breakdowns for summary banner + cards
        layman_list: list[tuple[pd.Series, dict[str, object]]] = []
        tot_buy_in = 0.0
        tot_pot_gain = 0.0
        tot_pot_loss = 0.0
        for _, row in pending_df.iterrows():
            sym = str(row["ticker"]).upper()
            sl_val = float(row["stop_loss"]) if (row.get("stop_loss") is not None and pd.notna(row["stop_loss"])) else None
            tp_val = float(row["take_profit"]) if (row.get("take_profit") is not None and pd.notna(row["take_profit"])) else None
            exp = explain_autopilot_proposal_layman(
                ticker=sym,
                action=str(row["action"]),
                notional_dollars=float(row["notional_dollars"]),
                price=float(row["price"]),
                stop_loss=sl_val,
                take_profit=tp_val,
                confluence_score=float(row["confluence_score"] or 0.0),
                news_status=str(row["news_status"] or ""),
                asset_full_name=asset_name(sym),
                asset_plain_desc=asset_description(sym),
                asset_category=asset_category(sym),
            )
            layman_list.append((row, exp))
            if exp["is_buy"]:
                tot_buy_in += float(row["notional_dollars"])
                tot_pot_gain += float(exp["gain_dollars"])
                tot_pot_loss += float(exp["loss_dollars"])

        # Overall Plain-English Queue Summary Box
        st.markdown(
            '<div style="background:#0A1B1A; border:1px solid rgba(16,185,129,0.45); border-radius:10px; padding:12px 16px; margin-bottom:12px;">'
            f'<div style="color:#34D399; font-weight:700; font-size:0.82rem; text-transform:uppercase; letter-spacing:0.04em; margin-bottom:4px;">Big Picture — If You Approve All {len(layman_list)} Trade(s) Below</div>'
            f'<div style="font-size:0.93rem; color:#F1F5F9;">You would invest about <b>${tot_buy_in:,.0f}</b> total across <b>{len(layman_list)}</b> asset(s). '
            f'If everything reaches its goal, you could gain around <b style="color:#10B981;">+${tot_pot_gain:,.0f}</b>. '
            f'If everything goes wrong and hits its automatic safety brake (stop-loss), your loss is designed to stop near <b style="color:#EF4444;">-${tot_pot_loss:,.0f}</b>.</div>'
            '</div>',
            unsafe_allow_html=True,
        )

        qa1, qa2 = st.columns([1.6, 3.4])
        all_lbl = "⚡ Approve All Pending (LIVE $)" if is_live else "✓ Approve All Pending (Demo Paper)"
        if qa1.button(all_lbl, type="primary", use_container_width=True, disabled=(is_live and not cfg.live_trading_armed), key="ap_approve_all"):
            msgs = []
            for pid in pending_df["id"].tolist():
                msgs.append(approve_proposal(int(pid), cfg=cfg, store=store))
            st.success(f"Executed {len(msgs)} approved trade(s)!")
            st.rerun()
        if qa2.button("Dismiss / Clear Pending Queue", key="ap_cancel_all"):
            n_can = store.cancel_all_pending()
            st.info(f"Dismissed {n_can} pending proposal(s).")
            st.rerun()

        for row, exp in layman_list:
            pid = int(row["id"])
            sym = str(row["ticker"]).upper()
            act = str(row["action"]).upper()
            notional = float(row["notional_dollars"])
            is_buy = bool(exp["is_buy"])
            col_c = "#10B981" if is_buy else "#F59E0B"
            links = asset_links(sym)
            act_friendly = f"BUY {sym} ({asset_name(sym)})" if is_buy else f"SELL / TRIM {sym} ({asset_name(sym)})"

            if is_buy:
                boxes_html = (
                    '<div style="display:grid; grid-template-columns: repeat(3, 1fr); gap:8px; margin:9px 0;">'
                    '<div style="background:#0B1220; border:1px solid #1E293B; border-radius:8px; padding:8px 10px;">'
                    '<div style="font-size:0.74rem; color:#94A3B8;">Money Going In</div>'
                    f'<div style="font-size:1.05rem; font-weight:800; color:#F8FAFC;">${notional:,.0f}</div>'
                    f'<div style="font-size:0.74rem; color:#94A3B8;">~{exp["shares"]:.3f} shares @ ${float(row["price"]):,.2f}</div>'
                    '</div>'
                    '<div style="background:#0A1B14; border:1px solid rgba(16,185,129,0.35); border-radius:8px; padding:8px 10px;">'
                    '<div style="font-size:0.74rem; color:#6EE7B7;">Could Gain (If Right)</div>'
                    f'<div style="font-size:1.05rem; font-weight:800; color:#10B981;">+${float(exp["gain_dollars"]):,.0f} (+{float(exp["gain_pct"]):.1f}%)</div>'
                    f'<div style="font-size:0.74rem; color:#94A3B8;">Goal price: ${float(row["take_profit"] or 0):,.2f}</div>'
                    '</div>'
                    '<div style="background:#1B0D10; border:1px solid rgba(239,68,68,0.35); border-radius:8px; padding:8px 10px;">'
                    '<div style="font-size:0.74rem; color:#FCA5A5;">Could Lose (Safety Brake)</div>'
                    f'<div style="font-size:1.05rem; font-weight:800; color:#EF4444;">-${float(exp["loss_dollars"]):,.0f} (-{float(exp["loss_pct"]):.1f}%)</div>'
                    f'<div style="font-size:0.74rem; color:#94A3B8;">Auto-stop price: ${float(row["stop_loss"] or 0):,.2f}</div>'
                    '</div>'
                    '</div>'
                )
            else:
                boxes_html = (
                    '<div style="background:#0B1220; border:1px solid #1E293B; border-radius:8px; padding:8px 10px; margin:9px 0; font-size:0.86rem;">'
                    f'<b>Moving ${notional:,.0f} back into safe cash</b> (reduces market risk).'
                    '</div>'
                )

            c_card, c_btns = st.columns([3.85, 1.15])
            with c_card:
                card_html = (
                    f'<div class="exec-card" style="border-left-color:{col_c}; padding:13px 16px; margin-bottom:10px;">'
                    '<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px; margin-bottom:6px;">'
                    f'<span>{_badge(act_friendly, col_c)}</span>'
                    f'<span style="font-size:0.78rem; color:#94A3B8;">#{pid} · {html.escape(str(row["created_at"]))} · '
                    f'<a href="{links["yahoo"]}" target="_blank" style="color:#38BDF8; text-decoration:none;">Yahoo ↗</a> · '
                    f'<a href="{links["google"]}" target="_blank" style="color:#38BDF8; text-decoration:none;">Google ↗</a> · '
                    f'<a href="{links["tradingview"]}" target="_blank" style="color:#10B981; text-decoration:none;">Chart ↗</a>'
                    '</span></div>'
                    '<div style="background:#0F172A; border-left:3px solid #38BDF8; padding:7px 10px; border-radius:6px; font-size:0.84rem; color:#E2E8F0; margin-bottom:6px;">'
                    f'<b>What is {html.escape(sym)}?</b> {html.escape(str(exp["what_it_is"]))}'
                    '</div>'
                    f'{boxes_html}'
                    '<ul style="font-size:0.84rem; color:#CBD5E1; margin:4px 0 0 18px; line-height:1.5;">'
                    f'<li><b>Why the AI picked it:</b> {_md_b(str(exp["why_plain"]))}</li>'
                    f'<li><b>What could go right:</b> {_md_b(str(exp["outcome_plain"]))}</li>'
                    f'<li><b>What could go wrong (Risk):</b> {_md_b(str(exp["risk_plain"]))}</li>'
                    f'<li><b>How bumpy is it?</b> {html.escape(str(exp["bumpiness"]))} · {html.escape(str(exp["news_plain"]))}</li>'
                    '</ul></div>'
                )
                st.markdown(card_html, unsafe_allow_html=True)
            with c_btns:
                st.write("")
                st.write("")
                approve_lbl = "⚡ Approve LIVE $" if is_live else "✓ Approve (Demo)"
                approve_disabled = is_live and (not cfg.live_trading_armed)
                if st.button(approve_lbl, type="primary", use_container_width=True, disabled=approve_disabled, key=f"ap_ok_{pid}"):
                    try:
                        m = approve_proposal(pid, cfg=cfg, store=store)
                        st.success(m)
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Approval failed: {exc}")
                if st.button("✕ Skip / Reject", use_container_width=True, key=f"ap_no_{pid}"):
                    store.mark_proposal(pid, "REJECTED")
                    store.log_event("DECISION", f"User rejected proposal #{pid} ({act} {sym}).", severity="INFO")
                    st.rerun()

    # --- Section 4: Master Red Kill-Switch & Safety Guardrails ---
    st.divider()
    g_left, g_right = st.columns([1.45, 1.0])

    with g_left:
        section_title_fn(
            "4. Autonomous Guardrails, Trailing Stops & Options Auto-Exits",
            "Saved to data/autopilot_config.json and obeyed instantly by both this UI and the 24/5 Docker scheduler daemon.",
        )
        full_dir = get_full_asset_directory()
        all_syms = list(full_dir.keys())
        default_u = [s for s in (cfg.universe or []) if s in all_syms]
        u_sel = st.multiselect(
            "Autopilot Watchlist Universe",
            options=all_syms,
            default=default_u or all_syms[:6],
            key="ap_cfg_univ",
        )
        r1, r2, r3 = st.columns(3)
        d_loss = r1.slider("Daily Loss Freeze (%)", 1.0, 10.0, float(cfg.daily_loss_limit_pct), 0.5, key="ap_dl", help="Auto-trips Kill-Switch if daily P&L drops below this %.")
        m_dd = r2.slider("Max Drawdown Freeze (%)", 4.0, 25.0, float(cfg.max_drawdown_limit_pct), 1.0, key="ap_dd", help="Auto-trips Kill-Switch if portfolio drawdown from peak exceeds this %.")
        tr_stop = r3.slider("Stock Trailing Stop (%)", 0.0, 12.0, float(cfg.trailing_stop_pct), 0.5, key="ap_tr", help="Ratchets stop-loss upward as a stock climbs to lock in profits (0 = off).")

        o1, o2, o3 = st.columns(3)
        opt_tp = o1.slider("Options Auto Take-Profit (%)", 25.0, 90.0, float(cfg.options_take_profit_pct), 5.0, key="ap_otp", help="OptionsANIMAL rule: auto-close options spreads at 50% of max profit.")
        opt_sl = o2.slider("Options Auto Stop-Loss (%)", 20.0, 80.0, float(cfg.options_stop_loss_pct), 5.0, key="ap_osl", help="Auto-close options spreads if loss hits this % of debit/max loss.")
        opt_dte = o3.slider("Options Auto-Exit DTE", 7, 30, int(cfg.options_close_dte), 1, key="ap_odte", help="Auto-close open options spreads at or below this many days to expiration.")

        f1, f2, f3 = st.columns(3)
        slip_bps = f1.slider("Realistic Slippage (bps)", 0.0, 30.0, float(cfg.slippage_bps), 1.0, key="ap_slip", help="Extra bid-ask slippage realism added on top of 5 bps commissions.")
        en_macro = f2.checkbox("Macro Event Shield (FOMC/CPI/NFP)", value=cfg.enable_macro_shield, key="ap_en_mac")
        en_news = f2.checkbox("Breaking News Red-Flag Filter", value=cfg.enable_news_shield, key="ap_en_news")
        en_drift = f3.checkbox("Model Drift Auto-De-Risk", value=cfg.enable_drift_guard, key="ap_en_drift")
        en_disc = f3.checkbox("Send Discord Autopilot Alerts", value=cfg.send_discord_alerts, key="ap_en_disc")
        use_alp = f1.checkbox("Route to Alpaca Paper API", value=cfg.use_alpaca_paper, key="ap_use_alp", help="Send approved/auto stock orders to Alpaca Paper (with server-side bracket orders) instead of Local SQLite Paper.")

        if st.button("Save Autopilot Guardrails", type="primary", use_container_width=True, key="ap_save_cfg"):
            cfg.universe = u_sel or cfg.universe
            cfg.daily_loss_limit_pct = d_loss
            cfg.max_drawdown_limit_pct = m_dd
            cfg.trailing_stop_pct = tr_stop
            cfg.options_take_profit_pct = opt_tp
            cfg.options_stop_loss_pct = opt_sl
            cfg.options_close_dte = opt_dte
            cfg.slippage_bps = slip_bps
            cfg.enable_macro_shield = en_macro
            cfg.enable_news_shield = en_news
            cfg.enable_drift_guard = en_drift
            cfg.send_discord_alerts = en_disc
            cfg.use_alpaca_paper = use_alp
            save_autopilot_config(cfg)
            store.log_event("CONFIG", "Autopilot guardrails updated by user.", severity="INFO")
            st.success("Autopilot guardrails saved — live for both UI and Docker background daemon!")

    with g_right:
        section_title_fn(
            "5. Master Red Kill-Switch (Emergency Safety Brake)",
            "Immediately freezes Autopilot to PAUSED, cancels all pending proposals, optionally closes EVERY open Stock/ETF, Options, and Futures paper position to cash, and alerts Discord.",
        )
        st.markdown(
            """<div class="exec-card" style="border-left-color:#EF4444; background:#1A0D10;">
              <h4 style="color:#FCA5A5; margin-bottom:6px;">Emergency Stop & Flatten</h4>
              <p style="font-size:0.85rem; color:#FECACA;">Use this anytime markets go crazy or you want to instantly stop all automation and move 100% to cash.</p>
            </div>""",
            unsafe_allow_html=True,
        )
        flatten_chk = st.checkbox(
            "Also close ALL open Stock/ETF, Options & Futures paper positions to cash",
            value=True,
            key="ap_ks_flatten",
        )
        confirm_ks = st.checkbox(
            "I confirm I want to activate the Master Kill-Switch",
            value=False,
            key="ap_ks_confirm",
        )
        if st.button(
            "🚨 ACTIVATE MASTER KILL-SWITCH",
            use_container_width=True,
            disabled=not confirm_ks,
            key="ap_ks_trigger",
        ):
            acts = trigger_master_kill_switch(flatten_all_positions=flatten_chk, store=store)
            st.error(" · ".join(acts))
            st.rerun()

        st.divider()
        section_title_fn(
            f"Broker & Real-Time Data Bridges ({cfg.account_mode.upper()} Account)",
            "DEMO and LIVE API keys are stored in completely separate fields inside gitignored data/broker_keys.json (never pushed to GitHub).",
        )
        for card in get_broker_connectivity_status(account_mode=cfg.account_mode):
            c_col = "#10B981" if card["status"] in ("CONNECTED", "CONFIGURED") else ("#94A3B8" if card["status"] == "NOT CONFIGURED" else "#EF4444")
            st.markdown(
                f'<div style="background:#0B1220; border:1px solid #1E293B; border-left:3px solid {c_col}; border-radius:8px; padding:8px 11px; margin-bottom:6px; font-size:0.82rem;">'
                f'<b>{html.escape(card["name"])}</b> — <span style="color:{c_col}; font-weight:700;">{html.escape(card["status"])}</span><br/>'
                f'<span style="color:#94A3B8;">{html.escape(card["detail"])}</span></div>',
                unsafe_allow_html=True,
            )

        with st.expander("Connect DEMO & LIVE Broker API Keys (Saved Locally Only — Gitignored)", expanded=is_live):
            cur_k = load_broker_keys()
            st.markdown("**🔵 DEMO / Paper Trading Keys (Virtual Money)**")
            k_demo_id = st.text_input("Alpaca DEMO (Paper) API Key", value=cur_k["alpaca_demo_api_key"], type="password", key="bk_demo_id")
            k_demo_sec = st.text_input("Alpaca DEMO (Paper) Secret Key", value=cur_k["alpaca_demo_secret_key"], type="password", key="bk_demo_sec")
            k_ibkr_demo = st.text_input("IBKR Paper Gateway URL (optional)", value=cur_k["ibkr_demo_gateway_url"], placeholder="https://host.docker.internal:5000", key="bk_ibkr_demo")

            st.markdown("**🔴 LIVE / Real-Money Keys (Actual Brokerage Account)**")
            k_live_id = st.text_input("Alpaca LIVE API Key (Real $)", value=cur_k["alpaca_live_api_key"], type="password", key="bk_live_id")
            k_live_sec = st.text_input("Alpaca LIVE Secret Key (Real $)", value=cur_k["alpaca_live_secret_key"], type="password", key="bk_live_sec")
            k_ibkr_live = st.text_input("IBKR LIVE Gateway URL (optional)", value=cur_k["ibkr_live_gateway_url"], placeholder="https://host.docker.internal:5001", key="bk_ibkr_live")

            st.markdown("**📡 Shared Read-Only Real-Time Quote Feed**")
            k_finn = st.text_input("Finnhub Real-Time API Key (Free Tier)", value=cur_k["finnhub_api_key"], type="password", key="bk_finn")

            kb1, kb2 = st.columns(2)
            if kb1.button("Save All Keys Locally", type="primary", use_container_width=True, key="bk_save"):
                save_broker_keys(
                    alpaca_demo_api_key=k_demo_id,
                    alpaca_demo_secret_key=k_demo_sec,
                    alpaca_live_api_key=k_live_id,
                    alpaca_live_secret_key=k_live_sec,
                    finnhub_api_key=k_finn,
                    ibkr_demo_gateway_url=k_ibkr_demo,
                    ibkr_live_gateway_url=k_ibkr_live,
                )
                st.success("Saved DEMO & LIVE keys locally in gitignored data/broker_keys.json!")
                st.rerun()
            if kb2.button("Test Active Connection", use_container_width=True, key="bk_test"):
                try:
                    info = get_alpaca_account_info(cfg.account_mode)
                    st.success(f"Connected to Alpaca {cfg.account_mode}! Equity: ${info['equity']:,.2f} · Cash: ${info['cash']:,.2f}")
                except Exception as exc:
                    st.error(f"Connection test failed: {exc}")

    # --- Section 6: System Health & Captured Bugs Tracker ---
    st.divider()
    section_title_fn(
        "6. System Health & Captured Bugs Tracker",
        "Automatically captures broker rejections, scheduler crashes, and sync errors with full details (never truncated), deduplicates repeats, saves them to data/incidents.jsonl, and gives you a 1-click Copy Bug Report for AI.",
    )
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("System Status", sys_health["status"])
    h2.metric("Open Bugs", f"{sys_health['open_count']}")
    h3.metric("Open Repeat Hits", f"{sys_health['open_occurrences']}")
    h4.metric("Incidents (24h)", f"{sys_health['recent_count']}")

    bf1, bf2 = st.columns([2.2, 1.0])
    bug_filter = bf1.radio(
        "Show Bugs",
        ["Open Only", "All (Open & Resolved)"],
        horizontal=True,
        key="ap_bug_filter",
    )
    if sys_health["open_count"] > 0 and bf2.button("✓ Mark All Open Resolved", use_container_width=True, key="ap_resolve_all_bugs"):
        n_res = tracker.resolve_all_open("Bulk marked resolved from Dashboard")
        st.success(f"Marked {n_res} open incident(s) as resolved.")
        st.rerun()

    inc_df = tracker.list_incidents(status="OPEN" if bug_filter == "Open Only" else None, limit=50)
    if inc_df.empty:
        if bug_filter == "Open Only":
            st.success(
                "✅ **All systems healthy — 0 open bugs captured.** Any future broker rejection, scheduler exception, "
                "or sync failure will appear here automatically (and save to `data/incidents.jsonl`)."
            )
        else:
            st.caption("No bugs or incidents have been recorded yet.")
    else:
        for _, irow in inc_df.iterrows():
            rd = irow.to_dict()
            iid = int(rd["id"])
            sev_s = str(rd["severity"]).upper()
            st_s = str(rd["status"]).upper()
            b_col = "#EF4444" if sev_s == "CRITICAL" else ("#F59E0B" if sev_s == "ERROR" else "#38BDF8")
            if st_s == "RESOLVED":
                b_col = "#10B981"
            sym_tag = f" · {html.escape(str(rd['ticker']))}" if rd.get("ticker") else ""
            ic_l, ic_r = st.columns([4.2, 1.0])
            with ic_l:
                st.markdown(
                    f'<div class="exec-card" style="border-left-color:{b_col}; padding:10px 14px; margin-bottom:8px;">'
                    '<div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:6px; margin-bottom:4px;">'
                    f'<span>{_badge(f"#INC-{iid} · {sev_s} · {st_s}", b_col)} <b>{html.escape(str(rd["title"]))}</b></span>'
                    f'<span style="font-size:0.78rem; color:#94A3B8;">{html.escape(str(rd["component"]))}{sym_tag} · Seen <b>{int(rd["occurrences"])}×</b> · Last: {html.escape(str(rd["last_seen"])[:19].replace("T", " "))} UTC</span>'
                    '</div>'
                    f'<div style="font-size:0.84rem; color:#E2E8F0; margin-bottom:4px;"><b>Plain English:</b> {html.escape(str(rd["plain_english"]))}</div>'
                    f'<div style="font-size:0.78rem; color:#FCA5A5; font-family:monospace; word-break:break-word;">{html.escape(str(rd["detail"])[:320])}</div>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                with st.expander(f"📋 Copy Bug Report for AI / Full Details (#INC-{iid})"):
                    st.code(format_incident_report_for_ai(rd), language="markdown")
            with ic_r:
                st.write("")
                if st_s == "OPEN":
                    if st.button("✓ Resolve", use_container_width=True, key=f"ap_res_inc_{iid}"):
                        tracker.resolve_incident(iid, "Marked resolved in Dashboard")
                        st.rerun()
                else:
                    st.caption(f"Resolved: {str(rd.get('resolved_at') or '')[:10]}")

    # --- Section 7: Permanent Autopilot Activity & Audit Log ---
    st.divider()
    section_title_fn(
        "7. Live Autopilot Activity & Audit Trail",
        "Permanent SQLite log of every scheduled scan, trailing-stop ratchet, OptionsANIMAL auto-exit, news block, circuit-breaker event, and trade execution.",
    )
    log_filter = st.radio(
        "Filter Activity Log",
        ["All Events", "Errors & Warnings Only"],
        horizontal=True,
        key="ap_log_filter",
    )
    ev_df = store.list_events(limit=200 if log_filter == "Errors & Warnings Only" else 80)
    if not ev_df.empty and log_filter == "Errors & Warnings Only":
        ev_df = ev_df[ev_df["severity"].isin(["WARNING", "ERROR", "CRITICAL"])]
    if ev_df.empty:
        st.caption("No matching autopilot events recorded yet.")
    else:
        st.dataframe(
            ev_df[["id", "timestamp", "severity", "category", "message"]],
            use_container_width=True,
            hide_index=True,
            column_config={
                "id": st.column_config.NumberColumn("ID", format="%d"),
                "timestamp": st.column_config.Column("Timestamp"),
                "severity": st.column_config.Column("Level"),
                "category": st.column_config.Column("Event"),
                "message": st.column_config.Column("Details"),
            },
        )
