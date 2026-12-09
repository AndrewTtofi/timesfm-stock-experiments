from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd
import streamlit as st

from app.analytics import asset_links, asset_name
from src.evaluation.prediction_ledger import LivePredictionLedger
from src.models.timesfm_2p5 import TimesFM2p5Forecaster
from src.trading.alerts import ALERT_CHANNELS, load_channel_webhooks
from src.trading.autopilot_state import load_autopilot_config
from src.trading.derivatives_paper import DerivativesPaperJournal
from src.trading.derivatives_planner import (
    FuturesPlannerInputs,
    OptionsPlannerInputs,
    generate_three_futures_plans,
    generate_three_options_plans,
)
from src.trading.experiments_log import ExperimentsLog
from src.trading.live_tracker import (
    LivePositionOutcome,
    fetch_latest_price_safe,
    mark_derivatives_position_live,
)
from src.trading.paper_broker import LocalPaperBroker
from src.trading.parallel_challenges import (
    ParallelChallengeStore,
    dispatch_all_parallel_challenges_to_discord,
    evaluate_all_challenges,
    launch_full_parallel_suite,
)
from src.trading.plain_english import explain_position_eli5
from src.trading.planner import PlannerInputs, generate_three_recommended_plans
from src.trading.stop_simulator import replay_missed_stops_and_targets

OUTPUTS_ROOT = Path("outputs")

_TYPE_COLORS: dict[str, str] = {
    "Options Paper": "#38BDF8",
    "Futures Paper": "#F59E0B",
    "Stock/ETF Paper": "#10B981",
    "Stock/ETF Plan": "#10B981",
    "Options Plan": "#38BDF8",
    "Futures Plan": "#F59E0B",
    "Scenario Studio": "#A78BFA",
    "Market Q&A": "#EC4899",
}


def _parse_utc(ts_str: str) -> datetime | None:
    if not ts_str:
        return None
    clean = ts_str.replace(" UTC", "").strip()
    try:
        dt = datetime.fromisoformat(clean.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        pass
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(clean, fmt).replace(tzinfo=timezone.utc)
        except Exception:
            continue
    return None


def _format_utc(ts_str: str) -> str:
    dt = _parse_utc(ts_str)
    return dt.strftime("%Y-%m-%d %H:%M UTC") if dt else ts_str


def _relative_age(ts_str: str) -> str:
    dt = _parse_utc(ts_str)
    if dt is None:
        return ""
    delta_s = max(int((datetime.now(timezone.utc) - dt).total_seconds()), 0)
    if delta_s < 60:
        return "just now"
    if delta_s < 3600:
        mins = delta_s // 60
        return f"{mins} min{'s' if mins != 1 else ''} ago"
    if delta_s < 86400:
        hrs = delta_s // 3600
        return f"{hrs} hr{'s' if hrs != 1 else ''} ago"
    days = delta_s // 86400
    return f"{days} day{'s' if days != 1 else ''} ago"


def _dte_remaining(exp_str: str) -> str:
    if not exp_str or len(exp_str) != 10:
        return exp_str or "—"
    try:
        exp_dt = datetime.strptime(exp_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        days = (exp_dt.date() - datetime.now(timezone.utc).date()).days
        return f"{exp_str} ({days}d left)" if days >= 0 else f"{exp_str} (Expired)"
    except Exception:
        return exp_str


def _ticker_links_html(tickers_csv: str) -> str:
    syms = [t.strip().upper() for t in (tickers_csv or "").split(",") if t.strip()]
    if not syms:
        return '<span style="color:#64748B;">None</span>'
    chips = []
    for sym in syms[:10]:
        links = asset_links(sym)
        nm = html.escape(asset_name(sym))
        chips.append(
            f'<span style="display:inline-block; background:#0F172A; border:1px solid #334155; '
            f'border-radius:999px; padding:2px 9px; margin:2px 4px 2px 0; font-size:0.78rem;">'
            f'<b>{html.escape(sym)}</b> <span style="color:#94A3B8;">({nm})</span> '
            f'<a href="{links["yahoo"]}" target="_blank" style="color:#38BDF8; text-decoration:none; margin-left:4px;">YF↗</a> '
            f'<a href="{links["tradingview"]}" target="_blank" style="color:#10B981; text-decoration:none; margin-left:3px;">TV↗</a>'
            f"</span>"
        )
    return "".join(chips)


def _compute_experiment_live_holdings(exp_rec: dict[str, object], price_cache: dict[str, float]) -> tuple[pd.DataFrame, float, float] | None:
    """For a logged Stock/ETF Plan experiment that saved entry prices/shares, compute live current value."""
    details = exp_rec.get("details")
    if not isinstance(details, list) or not details:
        return None
    best = next((d for d in details if isinstance(d, dict) and d.get("best_match")), details[0])
    if not isinstance(best, dict) or "holdings" not in best:
        return None
    holdings = best.get("holdings") or []
    if not holdings or not isinstance(holdings, list):
        return None

    rows = []
    tot_inv = 0.0
    tot_cur = 0.0
    for h in holdings:
        if not isinstance(h, dict):
            continue
        sym = str(h.get("ticker", "")).upper()
        inv = float(h.get("dollars") or 0.0)
        entry_p = float(h.get("entry_price") or 0.0)
        shares = float(h.get("shares") or 0.0)
        if not sym or inv <= 0:
            continue
        live_p = price_cache.get(sym)
        if live_p is None:
            live_p = fetch_latest_price_safe(sym, fallback=entry_p)
            price_cache[sym] = live_p
        if entry_p > 0 and shares > 0 and live_p > 0:
            cur_v = shares * live_p
        elif entry_p > 0 and live_p > 0:
            cur_v = inv * (live_p / entry_p)
        else:
            cur_v = inv
        pnl = cur_v - inv
        ret_pct = (pnl / inv) * 100.0 if inv > 0 else 0.0
        tot_inv += inv
        tot_cur += cur_v
        rows.append(
            {
                "Ticker": sym,
                "Invested ($)": round(inv, 2),
                "Entry ($)": round(entry_p, 2) if entry_p > 0 else float("nan"),
                "Live ($)": round(live_p, 2) if live_p > 0 else float("nan"),
                "Current Value ($)": round(cur_v, 2),
                "Live P&L ($)": round(pnl, 2),
                "Return (%)": round(ret_pct, 2),
            }
        )
    if not rows:
        return None
    return pd.DataFrame(rows), round(tot_inv, 2), round(tot_cur, 2)


# =============================================================================
# DETAIL RENDERERS (USED IN BOTH RIGHT-SIDE DRAWER AND POP-OUT MODAL)
# =============================================================================
def _render_paper_deriv_detail(item: dict[str, object], key_prefix: str) -> None:
    raw: dict[str, object] = item["raw"]  # type: ignore[assignment]
    out: LivePositionOutcome = item["outcome"]  # type: ignore[assignment]
    source_lbl = str(item["source"])
    accent = _TYPE_COLORS.get(source_lbl, "#38BDF8")
    created_s = _format_utc(str(raw.get("opened_at", "")))
    age_s = _relative_age(str(raw.get("opened_at", "")))
    status_s = str(raw.get("status", "OPEN"))
    pnl_color = "#10B981" if out.pnl_dollars >= 0 else "#EF4444"
    mp = raw.get("max_profit")
    mp_txt = "Unlimited" if (mp is None or pd.isna(mp)) else f"${float(mp):,.2f}"
    ml = raw.get("max_loss")
    ml_txt = f"-${float(ml):,.2f}" if (ml is not None and pd.notna(ml)) else "—"
    stop_v = raw.get("stop_level")
    targ_v = raw.get("target_level")
    stop_txt = f"${float(stop_v):,.2f}" if (stop_v is not None and pd.notna(stop_v)) else "—"
    targ_txt = f"${float(targ_v):,.2f}" if (targ_v is not None and pd.notna(targ_v)) else "—"
    eli5_txt = explain_position_eli5(
        ticker=str(raw.get("ticker", "")),
        invested=out.invested,
        current_value=out.current_value,
        pnl_dollars=out.pnl_dollars,
        pnl_pct=out.pnl_pct,
        opened_str=created_s,
        direction=str(raw.get("direction", "LONG")),
        max_loss=float(ml) if (ml is not None and pd.notna(ml)) else None,
        max_profit=float(mp) if (mp is not None and pd.notna(mp)) else None,
        status=status_s,
    )
    eli5_html = "".join(f"<b>{p}</b>" if i % 2 == 1 else p for i, p in enumerate(html.escape(eli5_txt).split("**")))

    st.markdown(
        f"""
        <div style="background:#0A1B1A; border:1px solid rgba(16,185,129,0.45); border-radius:10px; padding:11px 14px; margin-bottom:10px; font-size:0.89rem; color:#ECFDF5;">
          <div style="color:#34D399; font-weight:700; font-size:0.80rem; text-transform:uppercase; letter-spacing:0.04em; margin-bottom:4px;">In Plain English (Simple Summary)</div>
          <div>{eli5_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="exec-card" style="border-left-color:{accent}; margin-bottom:12px;">
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px; margin-bottom:6px;">
            <span style="background:{accent}; color:#0B0F17; padding:2px 10px; border-radius:999px; font-size:0.75rem; font-weight:800;">
              {html.escape(source_lbl)} #{raw['id']} · {html.escape(status_s)}
            </span>
            <span style="color:#94A3B8; font-size:0.80rem;">
              Opened: <b>{html.escape(created_s)}</b>{f' · {html.escape(age_s)}' if age_s else ''}
            </span>
          </div>
          <h4 style="margin-top:4px; margin-bottom:4px;">{html.escape(str(raw.get('ticker', '')))} · {html.escape(str(raw.get('strategy', '')))} ({html.escape(str(raw.get('direction', '')))})</h4>
          <div style="color:#94A3B8; font-size:0.84rem; margin-bottom:10px;">
            Plan: <b>{html.escape(str(raw.get('plan_title', '')))}</b> · Legs: <b>{html.escape(str(raw.get('legs_summary', '')))}</b>
          </div>
          <div style="display:grid; grid-template-columns: repeat(2, 1fr); gap:8px; background:#0B1220; border:1px solid #1E293B; border-radius:8px; padding:11px 13px; font-size:0.85rem; margin-bottom:10px;">
            <div><span style="color:#94A3B8;">Amount Invested:</span> <b>${out.invested:,.2f}</b></div>
            <div><span style="color:#94A3B8;">Current Live Value:</span> <b style="color:{pnl_color};">${out.current_value:,.2f}</b></div>
            <div><span style="color:#94A3B8;">Current Outcome (P&L):</span> <b style="color:{pnl_color};">${out.pnl_dollars:+,.2f} ({out.pnl_pct:+.2f}%)</b></div>
            <div><span style="color:#94A3B8;">Valuation Source:</span> <b>{html.escape(out.valuation_method)}</b></div>
            <div><span style="color:#94A3B8;">Entry Underlying:</span> <b>${float(raw.get('entry_spot') or 0):,.2f}</b></div>
            <div><span style="color:#94A3B8;">Live Underlying:</span> <b>${out.live_underlying_price:,.2f} ({out.underlying_move_pct:+.2f}%)</b></div>
            <div><span style="color:#94A3B8;">Max Profit / Max Loss:</span> <span style="color:#10B981;"><b>{mp_txt}</b></span> / <span style="color:#EF4444;"><b>{ml_txt}</b></span></div>
            <div><span style="color:#94A3B8;">Expiration / Roll:</span> <b>{html.escape(_dte_remaining(str(raw.get('expiration', ''))))}</b></div>
            <div><span style="color:#94A3B8;">Contracts / Qty:</span> <b>{float(raw.get('contracts') or 1):g}</b></div>
            <div><span style="color:#94A3B8;">Stop / Target Alert:</span> <b>{stop_txt} / {targ_txt}</b></div>
          </div>
          <div style="font-size:0.83rem; color:#CBD5E1; margin-bottom:8px;">
            <b>Management Rule:</b> {html.escape(str(raw.get('management_rule', '')))}
          </div>
          <div>{_ticker_links_html(str(raw.get('ticker', '')))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Close Trade Controls right inside Drawer / Modal!
    if status_s == "OPEN":
        with st.expander("Close This Paper Position & Lock Realized P&L", expanded=False):
            c1, c2 = st.columns(2)
            ex_spot = c1.number_input(
                "Exit Underlying Price ($)",
                min_value=0.0,
                value=float(out.live_underlying_price),
                step=0.5,
                key=f"{key_prefix}_ex_spot_{raw['id']}",
            )
            ex_pnl = c2.number_input(
                "Realized P&L ($)",
                value=float(out.pnl_dollars),
                step=5.0,
                key=f"{key_prefix}_ex_pnl_{raw['id']}",
                help="Pre-filled with the live mark-to-market estimate; adjust if mirroring an exact broker fill.",
            )
            if st.button(
                "Mark Position Closed",
                type="primary",
                use_container_width=True,
                key=f"{key_prefix}_close_btn_{raw['id']}",
            ):
                DerivativesPaperJournal().close_position(int(raw["id"]), ex_spot, ex_pnl)
                st.success(f"Closed {raw['ticker']} #{raw['id']} with realized P&L ${ex_pnl:+,.2f}!")
                st.rerun()

    snap = json.dumps(
        {
            "source": source_lbl,
            "opened_at": created_s,
            "invested": out.invested,
            "current_value": out.current_value,
            "pnl_dollars": out.pnl_dollars,
            "pnl_pct": out.pnl_pct,
            "live_underlying_price": out.live_underlying_price,
            "position": raw,
        },
        indent=2,
        default=str,
    )
    st.download_button(
        "Download Position Report (.json)",
        data=snap.encode("utf-8"),
        file_name=f"paper_{str(raw.get('asset_type', 'deriv')).lower()}_{raw['id']}.json",
        mime="application/json",
        use_container_width=True,
        key=f"{key_prefix}_dl_deriv_{raw['id']}",
    )


def _render_paper_stock_detail(item: dict[str, object], key_prefix: str) -> None:
    raw: dict[str, object] = item["raw"]  # type: ignore[assignment]
    sym = str(raw["ticker"])
    invested = float(item["invested"])
    cur_val = float(item["current_value"])
    pnl = float(item["pnl_dollars"])
    pnl_pct = float(item["pnl_pct"])
    pnl_color = "#10B981" if pnl >= 0 else "#EF4444"
    created_s = _format_utc(str(item["created_at"]))
    age_s = _relative_age(str(item["created_at"]))
    stop_v = float(raw.get("stop_loss") or 0.0)
    targ_v = float(raw.get("take_profit") or 0.0)
    eli5_txt = explain_position_eli5(
        ticker=sym,
        invested=invested,
        current_value=cur_val,
        pnl_dollars=pnl,
        pnl_pct=pnl_pct,
        opened_str=created_s or "recently",
        direction="LONG",
        status="OPEN",
    )
    eli5_html = "".join(f"<b>{p}</b>" if i % 2 == 1 else p for i, p in enumerate(html.escape(eli5_txt).split("**")))
    st.markdown(
        f"""
        <div style="background:#0A1B1A; border:1px solid rgba(16,185,129,0.45); border-radius:10px; padding:11px 14px; margin-bottom:10px; font-size:0.89rem; color:#ECFDF5;">
          <div style="color:#34D399; font-weight:700; font-size:0.80rem; text-transform:uppercase; letter-spacing:0.04em; margin-bottom:4px;">In Plain English (Simple Summary)</div>
          <div>{eli5_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="exec-card" style="border-left-color:#10B981; margin-bottom:12px;">
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px; margin-bottom:6px;">
            <span style="background:#10B981; color:#0B0F17; padding:2px 10px; border-radius:999px; font-size:0.75rem; font-weight:800;">
              Stock/ETF Paper · OPEN
            </span>
            <span style="color:#94A3B8; font-size:0.80rem;">
              Opened: <b>{html.escape(created_s)}</b>{f' · {html.escape(age_s)}' if age_s else ''}
            </span>
          </div>
          <h4 style="margin-top:4px; margin-bottom:6px;">{html.escape(sym)} ({html.escape(asset_name(sym))})</h4>
          <div style="display:grid; grid-template-columns: repeat(2, 1fr); gap:8px; background:#0B1220; border:1px solid #1E293B; border-radius:8px; padding:11px 13px; font-size:0.85rem; margin-bottom:10px;">
            <div><span style="color:#94A3B8;">Amount Invested:</span> <b>${invested:,.2f}</b></div>
            <div><span style="color:#94A3B8;">Current Live Value:</span> <b style="color:{pnl_color};">${cur_val:,.2f}</b></div>
            <div><span style="color:#94A3B8;">Current Outcome (P&L):</span> <b style="color:{pnl_color};">${pnl:+,.2f} ({pnl_pct:+.2f}%)</b></div>
            <div><span style="color:#94A3B8;">Shares Held:</span> <b>{float(raw['shares']):.4f}</b></div>
            <div><span style="color:#94A3B8;">Avg Entry Price:</span> <b>${float(raw['avg_cost']):,.2f}</b></div>
            <div><span style="color:#94A3B8;">Live Price:</span> <b>${float(raw['live_price']):,.2f}</b></div>
            <div><span style="color:#94A3B8;">Stop-Loss Alert:</span> <b>{f'${stop_v:,.2f}' if stop_v > 0 else 'None'}</b></div>
            <div><span style="color:#94A3B8;">Profit Target:</span> <b>{f'${targ_v:,.2f}' if targ_v > 0 else 'None'}</b></div>
          </div>
          <div>{_ticker_links_html(sym)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button(
        f"Sell / Close {sym} Paper Position at Live Price (${float(raw['live_price']):,.2f})",
        use_container_width=True,
        key=f"{key_prefix}_sell_stock_{sym}",
    ):
        LocalPaperBroker().execute_order(
            ticker=sym,
            side="SELL",
            notional_dollars=cur_val,
            price=float(raw["live_price"]),
            source="my_experiments_close",
            rationale="Closed paper position from My Experiments inspector.",
        )
        st.success(f"Closed {sym} paper position at ${float(raw['live_price']):,.2f}!")
        st.rerun()


def _render_logged_experiment_detail(item: dict[str, object], key_prefix: str, price_cache: dict[str, float]) -> None:
    exp_rec: dict[str, object] = item["raw"]  # type: ignore[assignment]
    exp_type = str(exp_rec.get("exp_type", "Experiment"))
    accent = _TYPE_COLORS.get(exp_type, "#38BDF8")
    created_s = _format_utc(str(exp_rec.get("created_at", "")))
    age_s = _relative_age(str(exp_rec.get("created_at", "")))
    budget_val = exp_rec.get("budget")
    budget_txt = f"${float(budget_val):,.0f}" if budget_val is not None and pd.notna(budget_val) else "—"
    risk_txt = str(exp_rec.get("risk_profile") or "—")
    horizon_txt = str(exp_rec.get("horizon") or "—")
    key_m = str(exp_rec.get("key_metric") or "—")
    tickers_html = _ticker_links_html(str(exp_rec.get("tickers") or ""))

    live_block_html = ""
    live_df: pd.DataFrame | None = None
    live_res = _compute_experiment_live_holdings(exp_rec, price_cache)
    if live_res is not None:
        live_df, l_inv, l_cur = live_res
        l_pnl = l_cur - l_inv
        l_pct = (l_pnl / l_inv) * 100.0 if l_inv > 0 else 0.0
        l_col = "#10B981" if l_pnl >= 0 else "#EF4444"
        live_block_html = (
            f'<div><span style="color:#94A3B8;">If Invested Then:</span> <b>${l_inv:,.2f}</b></div>'
            f'<div><span style="color:#94A3B8;">Worth Right Now:</span> <b style="color:{l_col};">${l_cur:,.2f} ({l_pnl:+,.2f} / {l_pct:+.2f}%)</b></div>'
        )

    st.markdown(
        f"""
        <div class="exec-card" style="border-left-color:{accent}; margin-bottom:12px;">
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px; margin-bottom:6px;">
            <span style="background:{accent}; color:#0B0F17; padding:2px 10px; border-radius:999px; font-size:0.75rem; font-weight:800;">
              #{exp_rec['id']} · {html.escape(exp_type)}
            </span>
            <span style="color:#94A3B8; font-size:0.80rem;">
              Created: <b>{html.escape(created_s)}</b>{f' · {html.escape(age_s)}' if age_s else ''}
            </span>
          </div>
          <h4 style="margin-top:4px; margin-bottom:6px;">{html.escape(str(exp_rec.get('title', '')))}</h4>
          <p style="font-size:0.88rem; color:#E2E8F0; margin-bottom:10px;">{html.escape(str(exp_rec.get('headline', '')))}</p>
          <div style="display:grid; grid-template-columns: repeat(2, 1fr); gap:8px; background:#0B1220; border:1px solid #1E293B; border-radius:8px; padding:10px 12px; font-size:0.83rem; margin-bottom:10px;">
            <div><span style="color:#94A3B8;">Budget / Capital:</span> <b>{budget_txt}</b></div>
            <div><span style="color:#94A3B8;">Risk Appetite:</span> <b>{html.escape(risk_txt)}</b></div>
            <div><span style="color:#94A3B8;">Horizon / DTE:</span> <b>{html.escape(horizon_txt)}</b></div>
            <div><span style="color:#94A3B8;">Projected Outcome:</span> <b style="color:{accent};">{html.escape(key_m)}</b></div>
            {live_block_html}
          </div>
          <div style="font-size:0.82rem; margin-bottom:4px; color:#94A3B8;">Assets / Contracts Involved:</div>
          <div>{tickers_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if live_df is not None and not live_df.empty:
        with st.expander("Live Mark-to-Market Breakdown (Best Match Plan)", expanded=True):
            st.dataframe(
                live_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Invested ($)": st.column_config.NumberColumn("Invested ($)", format="$%.2f"),
                    "Entry ($)": st.column_config.NumberColumn("Entry ($)", format="$%.2f"),
                    "Live ($)": st.column_config.NumberColumn("Live ($)", format="$%.2f"),
                    "Current Value ($)": st.column_config.NumberColumn("Current Value ($)", format="$%.2f"),
                    "Live P&L ($)": st.column_config.NumberColumn("Live P&L ($)", format="$%.2f"),
                    "Return (%)": st.column_config.NumberColumn("Return (%)", format="%.2f%%"),
                },
            )

    in_dict = exp_rec.get("inputs", {})
    if isinstance(in_dict, dict) and in_dict:
        with st.expander("Parameters & Inputs Used", expanded=False):
            in_rows = [
                {"Parameter": str(k).replace("_", " ").title(), "Value": json.dumps(v) if isinstance(v, (dict, list)) else str(v)}
                for k, v in in_dict.items()
            ]
            st.dataframe(pd.DataFrame(in_rows), use_container_width=True, hide_index=True)

    details = exp_rec.get("details")
    st.markdown("**Complete Saved Breakdown**")
    if isinstance(details, list) and details:
        for idx, sub in enumerate(details):
            if isinstance(sub, dict):
                p_title = str(sub.get("plan", f"Plan {idx + 1}"))
                is_best = bool(sub.get("best_match"))
                star = " ★ BEST MATCH" if is_best else ""
                with st.expander(f"{p_title}{star}", expanded=is_best or idx == 0):
                    summary_pairs = {
                        k: v for k, v in sub.items() if not isinstance(v, (list, dict)) and k not in ("plan", "best_match")
                    }
                    if summary_pairs:
                        st.caption(" · ".join(f"**{k.replace('_', ' ').title()}:** {v}" for k, v in summary_pairs.items()))
                    for sub_k in ("holdings", "trades", "positions"):
                        if sub_k in sub and isinstance(sub[sub_k], list) and sub[sub_k]:
                            st.dataframe(pd.DataFrame(sub[sub_k]), use_container_width=True, hide_index=True)
    elif isinstance(details, dict) and details:
        if "bullets" in details and isinstance(details["bullets"], list):
            st.markdown(f"**Direct Answer:** {details.get('answer', '')}")
            for b in details["bullets"]:
                st.markdown(f"- {b}")
        else:
            flat_rows = [{"Metric": str(k).replace("_", " ").title(), "Value": str(v)} for k, v in details.items()]
            st.dataframe(pd.DataFrame(flat_rows), use_container_width=True, hide_index=True)

    exp_id = int(exp_rec["id"])
    note_val = st.text_area(
        "Personal Note / Takeaway",
        value=str(exp_rec.get("notes", "")),
        placeholder="e.g. Adopted Plan B on paper; checking back in 30 days...",
        key=f"{key_prefix}_note_{exp_id}",
        height=75,
    )
    nb1, nb2 = st.columns(2)
    if nb1.button("Save Note", type="primary", use_container_width=True, key=f"{key_prefix}_save_{exp_id}"):
        ExperimentsLog().update_note(exp_id, note_val)
        st.success("Note saved!")
        st.rerun()
    if nb2.button("Delete Experiment", use_container_width=True, key=f"{key_prefix}_del_{exp_id}"):
        ExperimentsLog().delete_experiment(exp_id)
        st.session_state.pop("exp_unified_sel_uid", None)
        st.warning(f"Deleted experiment #{exp_id}.")
        st.rerun()


@st.dialog("Full Experiment & Live Outcome Report", width="large")
def _open_unified_modal(item: dict[str, object], price_cache: dict[str, float]) -> None:
    kind = str(item["kind"])
    if kind == "deriv_paper":
        _render_paper_deriv_detail(item, key_prefix="modal")
    elif kind == "stock_paper":
        _render_paper_stock_detail(item, key_prefix="modal")
    else:
        _render_logged_experiment_detail(item, key_prefix="modal", price_cache=price_cache)


# =============================================================================
# TAB 2: MY EXPERIMENTS (UNIFIED PAPER POSITIONS + EXPERIMENT HISTORY)
# =============================================================================
def render_experiments_tab(
    section_title_fn: Callable[[str, str], None],
    info_icon_fn: Callable[[str, bool], str],
    column_help_fn: Callable[[list[str]], dict[str, st.column_config.Column]],
    get_forecaster_fn: Callable[[], TimesFM2p5Forecaster] | None = None,
) -> None:
    st.subheader(
        "My Experiments & Parallel Challenges Arena (Stocks · Options · Futures)",
        help="Run and monitor UNLIMITED parallel challenges across Stocks/ETFs, Options, and Futures simultaneously — each automatically routed to its own Discord channel and ranked head-to-head against SPY.",
    )

    # --- Parallel Challenges Arena (ALL Running Experiments Displayed Together!) ---
    p_store = ParallelChallengeStore()
    evals = evaluate_all_challenges(store=p_store)
    configured_ch = load_channel_webhooks()

    ab1, ab2, ab3 = st.columns([1.8, 1.8, 1.4])
    if ab1.button(
        "🚀 Launch All 4 Core Parallel Challenges (GPU)",
        type="primary",
        use_container_width=True,
        key="par_launch_suite",
        help="Launches Alpaca $100k Full-Auto + $1,000 Balanced ETFs + $1,000 Options Spreads + $10,000 CME Micro Futures simultaneously and logs all predictions.",
    ):
        if get_forecaster_fn is None:
            st.error("Forecaster not available in this view.")
        else:
            with st.spinner("Launching all 4 parallel challenges on RTX 5080 GPU & posting to Discord channels..."):
                new_ids = launch_full_parallel_suite(get_forecaster_fn(), store=p_store)
                dispatch_all_parallel_challenges_to_discord("Parallel Suite Launched", store=p_store)
            st.success(f"Parallel suite active ({len(new_ids)} new challenge(s) launched) and posted across your Discord channels!")
            st.rerun()

    if ab2.button(
        f"📣 Post All {len(evals)} Challenges & Leaderboard to Discord",
        use_container_width=True,
        disabled=(len(evals) == 0),
        key="par_post_all_discord",
        help="Dispatches Stocks -> #stock-etf-plans, Options -> #options-desk, Futures -> #futures-desk, Leaderboard -> #model-leaderboard, and Scorecard -> #prediction-ledger.",
    ):
        res_map = dispatch_all_parallel_challenges_to_discord("Live Multi-Channel Challenge Update", store=p_store)
        summary = " · ".join(f"#{k}: {v[0]}" for k, v in res_map.items())
        st.success(f"Dispatched across {len(res_map)} Discord channels! ({summary})")

    ab3.metric(
        "Connected Discord Channels",
        f"{len(configured_ch)} / {len(ALERT_CHANNELS)}",
        help="Dedicated per-topic Discord webhooks active in data/alert_settings.json.",
    )

    if not evals:
        st.info("No parallel challenges active yet — click **🚀 Launch All 4 Core Parallel Challenges (GPU)** above to spin up Stocks, Options, and Futures side by side!")
    else:
        # 1. Head-to-Head Leaderboard Table
        ranked = sorted(evals, key=lambda x: x.return_pct, reverse=True)
        lb_rows = [
            {
                "Rank": f"#{i + 1}",
                "Challenge": ev.name,
                "Type": ev.asset_class,
                "Discord Channel": f"#{ev.discord_channel}",
                "Timeline": f"Day {ev.day_number}/{ev.duration_days} ({ev.days_remaining}d left)",
                "Initial ($)": ev.initial_capital,
                "Current ($)": ev.current_value,
                "P&L ($)": ev.pnl_dollars,
                "Return (%)": ev.return_pct,
                "vs. SPY (%)": ev.alpha_vs_benchmark_pct,
                "Status": ev.status,
            }
            for i, ev in enumerate(ranked)
        ]
        st.markdown("**🏆 Live Parallel Challenges Head-to-Head Leaderboard**")
        st.dataframe(
            pd.DataFrame(lb_rows),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Initial ($)": st.column_config.NumberColumn("Initial ($)", format="$%.0f"),
                "Current ($)": st.column_config.NumberColumn("Current ($)", format="$%.2f"),
                "P&L ($)": st.column_config.NumberColumn("P&L ($)", format="$%.2f"),
                "Return (%)": st.column_config.NumberColumn("Return (%)", format="%.2f%%"),
                "vs. SPY (%)": st.column_config.NumberColumn("vs. SPY (%)", format="%.2f%%"),
            },
        )

        # 2. Visual Grid of ALL Parallel Challenge Cards (2 per row)
        cls_colors = {"STOCKS": "#10B981", "OPTIONS": "#38BDF8", "FUTURES": "#F59E0B", "GROWTH": "#A78BFA"}
        for row_start in range(0, len(ranked), 2):
            row_chunk = ranked[row_start : row_start + 2]
            grid_cols = st.columns(2)
            for c_idx, ev in enumerate(row_chunk):
                accent = cls_colors.get(ev.asset_class, "#38BDF8")
                pnl_col = "#10B981" if ev.pnl_dollars >= 0 else "#EF4444"
                alpha_col = "#10B981" if ev.alpha_vs_benchmark_pct >= 0 else "#F59E0B"
                bar_w = max(3.0, min(ev.progress_pct, 100.0))
                with grid_cols[c_idx]:
                    st.markdown(
                        f'<div class="exec-card" style="border-left-color:{accent}; background:#0C1622; margin-bottom:8px;">'
                        '<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px; margin-bottom:4px;">'
                        f'<span style="font-size:0.96rem; font-weight:800; color:#F8FAFC;">{html.escape(ev.name)}</span>'
                        f'<span style="background:{accent}; color:#0B0F17; padding:2px 8px; border-radius:999px; font-size:0.72rem; font-weight:800;">{html.escape(ev.asset_class)} · #{html.escape(ev.discord_channel)}</span></div>'
                        f'<div style="font-size:0.79rem; color:#94A3B8; margin-bottom:6px;">Day <b>{ev.day_number}/{ev.duration_days}</b> ({ev.start_date} → {ev.end_date}) · {ev.days_remaining}d left</div>'
                        '<div style="background:#1E293B; border-radius:999px; height:6px; width:100%; overflow:hidden; margin-bottom:8px;">'
                        f'<div style="background:{accent}; height:100%; width:{bar_w:.1f}%;"></div></div>'
                        '<div style="display:grid; grid-template-columns: repeat(3, 1fr); gap:6px; margin-bottom:6px;">'
                        '<div style="background:#0B1220; border:1px solid #1E293B; border-radius:7px; padding:6px 8px;">'
                        '<div style="font-size:0.70rem; color:#94A3B8;">Initial → Now</div>'
                        f'<div style="font-size:0.90rem; font-weight:800; color:{pnl_col};">${ev.current_value:,.2f}</div>'
                        f'<div style="font-size:0.70rem; color:#94A3B8;">Start: ${ev.initial_capital:,.0f}</div></div>'
                        '<div style="background:#0B1220; border:1px solid #1E293B; border-radius:7px; padding:6px 8px;">'
                        '<div style="font-size:0.70rem; color:#94A3B8;">Outcome (P&L)</div>'
                        f'<div style="font-size:0.90rem; font-weight:800; color:{pnl_col};">{ev.pnl_dollars:+,.2f}</div>'
                        f'<div style="font-size:0.70rem; color:{pnl_col};">{ev.return_pct:+.2f}%</div></div>'
                        '<div style="background:#0B1220; border:1px solid #1E293B; border-radius:7px; padding:6px 8px;">'
                        f'<div style="font-size:0.70rem; color:#94A3B8;">vs. {html.escape(ev.benchmark_ticker)}</div>'
                        f'<div style="font-size:0.90rem; font-weight:800; color:{alpha_col};">{ev.alpha_vs_benchmark_pct:+.2f}%</div>'
                        f'<div style="font-size:0.70rem; color:#94A3B8;">Invested: ${ev.invested_value:,.0f}</div></div>'
                        '</div>'
                        f'<div style="font-size:0.79rem; color:#CBD5E1; margin-bottom:4px;"><b>Holdings:</b> {html.escape(ev.holdings_summary[:220])}</div>'
                        f'<div style="font-size:0.76rem; color:#94A3B8;">{html.escape(ev.goal_note)}</div>'
                        '</div>',
                        unsafe_allow_html=True,
                    )
                    b_pause, b_del = st.columns(2)
                    toggle_lbl = "Pause" if ev.status == "ACTIVE" else "Resume"
                    if b_pause.button(toggle_lbl, key=f"par_tog_{ev.id}", use_container_width=True):
                        p_store.set_status(ev.id, "PAUSED" if ev.status == "ACTIVE" else "ACTIVE")
                        st.rerun()
                    if b_del.button("Remove Challenge", key=f"par_del_{ev.id}", use_container_width=True):
                        p_store.delete_challenge(ev.id)
                        st.rerun()

    # 3. Add Unlimited Custom Parallel Challenges
    with st.expander("➕ Add Another Parallel Challenge (Stocks, Options, or Futures)", expanded=False):
        nc1, nc2, nc3, nc4, nc5 = st.columns([1.8, 1.1, 1.0, 1.0, 1.1])
        c_name = nc1.text_input("Challenge Name", value="My Custom Growth Challenge", key="par_add_name")
        c_type = nc2.selectbox("Asset Class", ["STOCKS", "OPTIONS", "FUTURES"], key="par_add_type")
        c_cap = nc3.number_input("Starting Capital ($)", min_value=250.0, max_value=5_000_000.0, value=1_000.0, step=250.0, key="par_add_cap")
        c_days = nc4.number_input("Timeline (Days)", min_value=7, max_value=365, value=30, step=5, key="par_add_days")
        c_risk = nc5.selectbox("Risk Appetite", ["Conservative", "Balanced", "Growth", "Aggressive"], index=2, key="par_add_risk")
        if st.button("Generate on GPU & Start Parallel Challenge", type="primary", key="par_add_btn"):
            if get_forecaster_fn is None:
                st.error("Forecaster not available.")
            else:
                fm = get_forecaster_fn()
                dj_add = DerivativesPaperJournal()
                with st.spinner(f"Building live {c_type} challenge on GPU..."):
                    if c_type == "STOCKS":
                        sp = generate_three_recommended_plans(PlannerInputs(amount=float(c_cap), risk_appetite=c_risk), fm)
                        bp = next((p for p in sp if p.is_best_match), sp[1])
                        hl = [{"ticker": h.ticker, "name": h.name, "dollars": h.dollars, "entry_price": h.current_price, "shares": h.shares} for h in bp.holdings]
                        p_store.create_challenge(name=c_name, asset_class="STOCKS", tracking_mode="BASKET", discord_channel="stock_plans", duration_days=int(c_days), initial_capital=float(c_cap), holdings=hl, goal_note=f"{bp.title} ({c_risk})")
                    elif c_type == "OPTIONS":
                        op = generate_three_options_plans(OptionsPlannerInputs(budget=float(c_cap), risk_appetite=c_risk), fm)
                        bo = next((p for p in op if p.is_best_match), op[1])
                        oids = [dj_add.open_position("Options", f"{c_name} · {bo.title}", t.ticker, t.strategy, t.direction, t.legs_summary, t.expiration, t.contracts, t.spot_price, t.capital_required, t.max_profit, t.max_loss, t.tfm_lo10_price if t.direction == "Bullish" else t.tfm_hi90_price, t.tfm_hi90_price if t.direction == "Bullish" else t.tfm_lo10_price, t.management_rule) for t in bo.trades]
                        p_store.create_challenge(name=c_name, asset_class="OPTIONS", tracking_mode="DERIV_IDS", discord_channel="options", duration_days=int(c_days), initial_capital=float(c_cap), cash_reserve=bo.cash_reserve, deriv_ids=oids, goal_note=f"{bo.title} ({c_risk})")
                    else:
                        fp = generate_three_futures_plans(FuturesPlannerInputs(budget=float(c_cap), risk_appetite=c_risk), fm)
                        bf = next((p for p in fp if p.is_best_match), fp[1])
                        fids = [dj_add.open_position("Futures", f"{c_name} · {bf.title}", p.trade_symbol, p.mode, p.side, f"{p.side} {p.trade_symbol} @ ${p.entry_price:,.2f}", "Front-Month / Roll", p.contracts, p.entry_price, p.margin_required, p.dollar_gain_to_target, p.dollar_risk_to_stop, p.stop_price, p.target_price, p.management_rule) for p in bf.positions]
                        p_store.create_challenge(name=c_name, asset_class="FUTURES", tracking_mode="DERIV_IDS", discord_channel="futures", duration_days=int(c_days), initial_capital=float(c_cap), cash_reserve=bf.free_cash_buffer, deriv_ids=fids, goal_note=f"{bf.title} ({c_risk})")
                    dispatch_all_parallel_challenges_to_discord(f"New Challenge Started: {c_name}", store=p_store)
                st.success(f"Started **{c_name}** in parallel and posted to Discord!")
                st.rerun()

    st.divider()

    exp_log = ExperimentsLog()
    all_exps_df = exp_log.list_experiments()
    deriv_journal = DerivativesPaperJournal()
    deriv_all_df = deriv_journal.list_positions()
    broker = LocalPaperBroker()
    stock_raw = broker.get_positions_raw()
    orders_df = broker.get_order_history(limit=200)
    ledger = LivePredictionLedger()
    ledger_df = ledger.get_all(limit=10_000)

    price_cache: dict[str, float] = {}
    unified_items: list[dict[str, object]] = []

    # 1. Load Adopted Options & Futures Paper Positions with Live Outcome
    total_paper_invested = 0.0
    total_paper_current = 0.0
    total_paper_pnl = 0.0
    active_paper_count = 0

    if not deriv_all_df.empty:
        for _, r in deriv_all_df.iterrows():
            r_dict = r.to_dict()
            outcome = mark_derivatives_position_live(r_dict, price_cache=price_cache)
            total_paper_invested += outcome.invested
            total_paper_current += outcome.current_value
            total_paper_pnl += outcome.pnl_dollars
            if str(r_dict.get("status", "OPEN")).upper() == "OPEN":
                active_paper_count += 1
            a_type = str(r_dict.get("asset_type", "Options"))
            unified_items.append(
                {
                    "uid": f"deriv_{int(r_dict['id'])}",
                    "kind": "deriv_paper",
                    "source": f"{a_type} Paper",
                    "created_at": str(r_dict.get("opened_at", "")),
                    "title": f"{r_dict['ticker']} · {r_dict['strategy']} ({r_dict['legs_summary']})",
                    "tickers": str(r_dict["ticker"]),
                    "invested": outcome.invested,
                    "current_value": outcome.current_value,
                    "pnl_dollars": outcome.pnl_dollars,
                    "pnl_pct": outcome.pnl_pct,
                    "status": str(r_dict.get("status", "OPEN")),
                    "outcome": outcome,
                    "raw": r_dict,
                }
            )

    # 2. Load Adopted Stock/ETF Paper Positions with Live Outcome
    if stock_raw:
        for sym, pos in stock_raw.items():
            live_p = price_cache.get(sym)
            if live_p is None:
                live_p = fetch_latest_price_safe(sym, fallback=float(pos["avg_cost"]))
                price_cache[sym] = live_p
            shares = float(pos["shares"])
            avg_c = float(pos["avg_cost"])
            inv = shares * avg_c
            cur_v = shares * live_p
            pnl = cur_v - inv
            pnl_pct = (pnl / inv) * 100.0 if inv > 0 else 0.0
            total_paper_invested += inv
            total_paper_current += cur_v
            total_paper_pnl += pnl
            active_paper_count += 1

            opened_ts = ""
            if not orders_df.empty:
                sub_o = orders_df[orders_df["ticker"] == sym]
                if not sub_o.empty:
                    opened_ts = str(sub_o.iloc[-1]["timestamp"])

            pos_full = dict(pos)
            pos_full["ticker"] = sym
            pos_full["live_price"] = live_p
            unified_items.append(
                {
                    "uid": f"stock_{sym}",
                    "kind": "stock_paper",
                    "source": "Stock/ETF Paper",
                    "created_at": opened_ts,
                    "title": f"{sym} ({asset_name(sym)}) — {shares:.4f} sh @ ${avg_c:,.2f}",
                    "tickers": sym,
                    "invested": round(inv, 2),
                    "current_value": round(cur_v, 2),
                    "pnl_dollars": round(pnl, 2),
                    "pnl_pct": round(pnl_pct, 2),
                    "status": "OPEN",
                    "raw": pos_full,
                }
            )

    # 3. Load Logged Interactive Experiments (Planner, Scenario Studio, Q&A)
    if not all_exps_df.empty:
        for _, r in all_exps_df.iterrows():
            exp_id = int(r["id"])
            full_rec = exp_log.get_experiment(exp_id)
            if full_rec is None:
                continue
            budget_v = float(r["budget"]) if pd.notna(r["budget"]) else 0.0
            cur_v = float("nan")
            pnl_d = float("nan")
            pnl_p = float("nan")
            live_res = _compute_experiment_live_holdings(full_rec, price_cache)
            if live_res is not None:
                _, l_inv, l_cur = live_res
                budget_v = l_inv
                cur_v = l_cur
                pnl_d = round(l_cur - l_inv, 2)
                pnl_p = round((pnl_d / l_inv) * 100.0, 2) if l_inv > 0 else 0.0
            unified_items.append(
                {
                    "uid": f"exp_{exp_id}",
                    "kind": "logged_exp",
                    "source": str(r["exp_type"]),
                    "created_at": str(r["created_at"]),
                    "title": str(r["title"]),
                    "tickers": str(r["tickers"] or ""),
                    "invested": round(budget_v, 2) if budget_v > 0 else float("nan"),
                    "current_value": cur_v,
                    "pnl_dollars": pnl_d,
                    "pnl_pct": pnl_p,
                    "status": "LOGGED",
                    "raw": full_rec,
                }
            )

    # Sort newest first
    unified_items.sort(key=lambda x: _parse_utc(str(x.get("created_at", ""))) or datetime.min.replace(tzinfo=timezone.utc), reverse=True)

    # --- Top Live Financial Scorecard ---
    tot_ret_pct = (total_paper_pnl / total_paper_invested) * 100.0 if total_paper_invested > 0 else 0.0
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Total Invested (Paper)",
        f"${total_paper_invested:,.2f}",
        help="Total capital reserved/invested across all your adopted Stock/ETF, Options, and Futures paper trades.",
    )
    k2.metric(
        "Current Live Value",
        f"${total_paper_current:,.2f}",
        help="Live mark-to-market value across all adopted paper positions using fresh Yahoo Finance prices & option chains.",
    )
    k3.metric(
        "Current Outcome (P&L)",
        f"${total_paper_pnl:+,.2f}",
        f"{tot_ret_pct:+.2f}%",
        help="Total combined unrealized + realized profit/loss across your adopted paper experiments.",
    )
    k4.metric(
        "Active Paper Trades",
        f"{active_paper_count}",
        help="Open positions currently tracked across Stocks/ETFs, Options, and Futures.",
    )
    k5.metric(
        "Total Saved Experiments",
        f"{len(unified_items)}",
        f"{len(ledger_df)} predictions tracked",
        help="Combined total of adopted paper trades + generated plans, scenarios, and market queries.",
    )

    st.divider()

    # --- Filter Bar + Refresh Button ---
    section_title_fn(
        "1. All Your Paper Trades & Experiments — Click Any Row for Full Live Details on the Right",
        "Every adopted trade and every generated experiment appears here with exact Invested $, Live Current Value $, Live P&L $, Creation Date, and Age. Click any row on the left to inspect on the right or pop out into a full modal.",
    )

    f1, f2, f3, f4 = st.columns([1.3, 2.0, 1.0, 1.2])
    source_options = [
        "All",
        "Paper Trades Only",
        "Options Paper",
        "Futures Paper",
        "Stock/ETF Paper",
        "Stock/ETF Plan",
        "Options Plan",
        "Futures Plan",
        "Scenario Studio",
        "Market Q&A",
    ]
    src_filter = f1.selectbox("Filter by Category", source_options, index=0, key="exp_u_filter")
    search_q = f2.text_input(
        "Search (ticker, strategy, or title)",
        value="",
        placeholder="e.g. NVDA, SPY, Bear Put, $1,000...",
        key="exp_u_search",
    )
    f3.write("")
    f3.write("")
    if f3.button("Refresh Live Prices", type="primary", use_container_width=True, key="exp_refresh_live"):
        st.rerun()
    f4.write("")
    f4.write("")
    if f4.button(
        "Replay Offline Stops",
        use_container_width=True,
        key="exp_replay_stops",
        help="Scans historical hourly/daily highs & lows since you opened each paper position to simulate any stop-losses, trailing stops, or profit targets that were touched while your PC or app was closed.",
    ):
        rep = replay_missed_stops_and_targets(load_autopilot_config())
        if rep.events:
            st.warning(" · ".join(rep.events))
            st.rerun()
        else:
            st.success(
                f"Checked {rep.stocks_checked} stock(s) & {rep.deriv_checked} options/futures trade(s) — no stops or targets were breached while offline."
            )

    shown_items = []
    for it in unified_items:
        if src_filter == "Paper Trades Only" and it["kind"] not in ("deriv_paper", "stock_paper"):
            continue
        elif src_filter not in ("All", "Paper Trades Only") and it["source"] != src_filter:
            continue
        if search_q.strip():
            q_low = search_q.strip().lower()
            blob = f"{it['source']} {it['title']} {it['tickers']} {it['status']}".lower()
            if q_low not in blob:
                continue
        shown_items.append(it)

    if not shown_items:
        st.info(
            "No trades or experiments match your filter yet. Go to **Investment Planner** to generate a plan or click **Adopt** to start tracking live P&L here!"
        )
    else:
        left_col, right_col = st.columns([1.28, 1.12], gap="large")

        table_rows = [
            {
                "Category": it["source"],
                "Created (UTC)": _format_utc(str(it["created_at"])),
                "When": _relative_age(str(it["created_at"])),
                "Trade / Experiment": it["title"],
                "Invested ($)": it["invested"],
                "Live Value ($)": it["current_value"],
                "Outcome ($)": it["pnl_dollars"],
                "Return (%)": it["pnl_pct"],
                "Status": it["status"],
            }
            for it in shown_items
        ]
        t_df = pd.DataFrame(table_rows)

        with left_col:
            st.caption("Click any row on the left to inspect how much you invested, live value, outcome & full details on the right:")
            sel_ev = st.dataframe(
                t_df,
                use_container_width=True,
                hide_index=True,
                on_select="rerun",
                selection_mode="single-row",
                key="exp_unified_table",
                height=520,
                column_config={
                    "Invested ($)": st.column_config.NumberColumn("Invested ($)", format="$%.2f"),
                    "Live Value ($)": st.column_config.NumberColumn("Live Value ($)", format="$%.2f"),
                    "Outcome ($)": st.column_config.NumberColumn("Outcome ($)", format="$%.2f"),
                    "Return (%)": st.column_config.NumberColumn("Return (%)", format="%.2f%%"),
                },
            )

            csv_bytes = t_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Export All Experiments & Outcomes (.csv)",
                data=csv_bytes,
                file_name="timesfm_my_experiments_live.csv",
                mime="text/csv",
                key="exp_u_csv",
            )

            sel_rows = []
            try:
                sel_rows = list(sel_ev.selection.rows)
            except Exception:
                sel_rows = []

            if sel_rows:
                chosen_item = shown_items[int(sel_rows[0])]
                st.session_state["exp_unified_sel_uid"] = chosen_item["uid"]
            else:
                prev_uid = st.session_state.get("exp_unified_sel_uid")
                chosen_item = next((x for x in shown_items if x["uid"] == prev_uid), shown_items[0])

        with right_col:
            top_r1, top_r2 = st.columns([2.1, 1.35])
            top_r1.markdown("#### Live Inspector Drawer")
            if top_r2.button(
                "Pop Out Full Modal ↗",
                use_container_width=True,
                key=f"popout_{chosen_item['uid']}",
                help="Opens this trade/experiment in a large pop-up modal.",
            ):
                _open_unified_modal(chosen_item, price_cache)

            if chosen_item["kind"] == "deriv_paper":
                _render_paper_deriv_detail(chosen_item, key_prefix="drawer")
            elif chosen_item["kind"] == "stock_paper":
                _render_paper_stock_detail(chosen_item, key_prefix="drawer")
            else:
                _render_logged_experiment_detail(chosen_item, key_prefix="drawer", price_cache=price_cache)

    # --- Saved Walk-Forward Backtest Runs ---
    backtest_dirs = (
        sorted(
            [p for p in OUTPUTS_ROOT.iterdir() if p.is_dir() and (p / "predictions.parquet").exists()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if OUTPUTS_ROOT.exists()
        else []
    )
    if backtest_dirs:
        st.divider()
        with st.expander(f"Saved Historical GPU Backtest Runs ({len(backtest_dirs)} in outputs/)", expanded=False):
            bt_rows = []
            for d in backtest_dirs[:10]:
                ov_p = d / "summary_overall.csv"
                tickers_str = ""
                if ov_p.exists():
                    try:
                        ov = pd.read_csv(ov_p)
                        tickers_str = ", ".join(sorted(ov["ticker"].dropna().unique().tolist()))
                    except Exception:
                        pass
                bt_rows.append({"Run Folder": d.name, "Tickers": tickers_str})
            st.dataframe(pd.DataFrame(bt_rows), use_container_width=True, hide_index=True)
