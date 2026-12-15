from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

import pandas as pd

from src.data.loader import fetch_live_ohlcv
from src.markets.derivatives import FUTURES_DIRECTORY
from src.trading.autopilot_state import AutopilotConfig, AutopilotStore
from src.trading.derivatives_paper import DerivativesPaperJournal
from src.trading.derivatives_planner import FUTURES_PLAN_SPECS
from src.trading.live_tracker import estimate_option_spread_delta
from src.trading.paper_broker import LocalPaperBroker

_MICRO_MULT_BY_SYM: dict[str, float] = {
    str(spec["micro_symbol"]): float(spec["micro_mult"]) for spec in FUTURES_PLAN_SPECS.values()
}
_ROOT_BY_MICRO: dict[str, str] = {
    str(spec["micro_symbol"]): root for root, spec in FUTURES_PLAN_SPECS.items()
}


@dataclass
class StopReplayResult:
    stocks_checked: int = 0
    stock_stops_filled: int = 0
    stock_targets_filled: int = 0
    trailing_stops_ratcheted: int = 0
    deriv_checked: int = 0
    deriv_closed: int = 0
    events: list[str] = field(default_factory=list)


def _parse_ts_utc(ts_str: str | None) -> pd.Timestamp | None:
    if not ts_str:
        return None
    try:
        t = pd.Timestamp(ts_str)
        if t.tzinfo is None:
            t = t.tz_localize("UTC")
        else:
            t = t.tz_convert("UTC")
        return t
    except Exception:
        return None


def _default_bars_fetcher(symbol: str, opened_ts: pd.Timestamp) -> pd.DataFrame:
    """Fetch OHLCV bars since opened_ts (1h intraday if <=14d old, else 1d daily)."""
    sym = symbol.strip().upper()
    query_sym = _ROOT_BY_MICRO.get(sym, sym)
    now_utc = pd.Timestamp.now(tz="UTC")
    age_days = max(int((now_utc - opened_ts).days), 0)
    if age_days <= 14:
        df = fetch_live_ohlcv(query_sym, interval="1h", period="1mo", auto_adjust=True)
    else:
        df = fetch_live_ohlcv(query_sym, interval="1d", period="1y", auto_adjust=True)
    if df.empty:
        return df
    idx = df.index
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    df = df.copy()
    df.index = idx
    return df[df.index > opened_ts]


def _update_stock_stop_db(broker: LocalPaperBroker, ticker: str, new_stop: float) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with broker._connect() as conn:
        conn.execute(
            "UPDATE positions SET stop_loss = ?, updated_at = ? WHERE ticker = ?",
            (float(new_stop), now, ticker.strip().upper()),
        )


def replay_missed_stops_and_targets(
    cfg: AutopilotConfig,
    broker: LocalPaperBroker | None = None,
    journal: DerivativesPaperJournal | None = None,
    store: AutopilotStore | None = None,
    bars_fetcher: Callable[[str, pd.Timestamp], pd.DataFrame] | None = None,
) -> StopReplayResult:
    """Walk historical OHLCV bars after entry to simulate any stops, targets, or trailing stops hit while offline.

    Uses conservative execution priority:
    1. Stop-loss checked BEFORE take-profit on any bar where both high & low touch.
    2. Overnight gap-downs fill at min(bar.open, stop_loss) instead of an unrealistic stop price.
    3. Surviving bars ratchet trailing stops upward using bar.high before evaluating subsequent bars.
    """
    bk = broker or LocalPaperBroker()
    dj = journal or DerivativesPaperJournal()
    st_db = store or AutopilotStore()
    fetcher = bars_fetcher or _default_bars_fetcher
    res = StopReplayResult()
    friction_bps = float(cfg.fee_bps + cfg.slippage_bps)

    # -------------------------------------------------------------------------
    # 1. STOCK / ETF PAPER POSITIONS
    # -------------------------------------------------------------------------
    stock_positions = bk.get_positions_raw()
    orders_df = bk.get_order_history(limit=500)

    for sym, pos in stock_positions.items():
        res.stocks_checked += 1
        cur_stop = float(pos.get("stop_loss") or 0.0)
        cur_target = float(pos.get("take_profit") or 0.0)
        shares = float(pos.get("shares") or 0.0)
        avg_cost = float(pos.get("avg_cost") or 0.0)
        if shares <= 1e-8 or (cur_stop <= 0 and cur_target <= 0 and cfg.trailing_stop_pct <= 0):
            continue

        opened_ts: pd.Timestamp | None = None
        if not orders_df.empty:
            sub = orders_df[(orders_df["ticker"] == sym) & (orders_df["side"] == "BUY")]
            if not sub.empty:
                opened_ts = _parse_ts_utc(str(sub.iloc[0]["timestamp"]))
        if opened_ts is None:
            continue

        try:
            bars = fetcher(sym, opened_ts)
        except Exception:
            continue
        if bars is None or bars.empty:
            continue

        initial_stop = cur_stop
        closed_in_replay = False

        for bar_ts, bar in bars.iterrows():
            b_open = float(bar["open"])
            b_high = float(bar["high"])
            b_low = float(bar["low"])
            bar_label = pd.Timestamp(bar_ts).strftime("%Y-%m-%d %H:%M UTC")

            # Conservative priority 1: Stop-Loss hit (gap-down aware)
            if cur_stop > 0 and b_low <= cur_stop:
                fill_price = min(b_open, cur_stop) if b_open > 0 else cur_stop
                notional = shares * fill_price
                bk.execute_order(
                    ticker=sym,
                    side="SELL",
                    notional_dollars=notional,
                    price=fill_price,
                    fee_bps=friction_bps,
                    source="offline_stop_replay",
                    rationale=f"Simulated Stop-Loss hit on {bar_label} (bar low ${b_low:,.2f} ≤ stop ${cur_stop:,.2f}, filled @ ${fill_price:,.2f}).",
                )
                msg = (
                    f"[STOP REPLAY] {sym} hit Stop-Loss (${cur_stop:,.2f}) on {bar_label} "
                    f"(low ${b_low:,.2f}) → filled @ ${fill_price:,.2f}"
                )
                res.stock_stops_filled += 1
                res.events.append(msg)
                st_db.log_event("STOP_REPLAY", msg, severity="WARNING")
                closed_in_replay = True
                break

            # Priority 2: Take-Profit hit
            if cur_target > 0 and b_high >= cur_target:
                fill_price = max(b_open, cur_target) if b_open > cur_target else cur_target
                notional = shares * fill_price
                bk.execute_order(
                    ticker=sym,
                    side="SELL",
                    notional_dollars=notional,
                    price=fill_price,
                    fee_bps=friction_bps,
                    source="offline_target_replay",
                    rationale=f"Simulated Take-Profit hit on {bar_label} (bar high ${b_high:,.2f} ≥ target ${cur_target:,.2f}, filled @ ${fill_price:,.2f}).",
                )
                msg = (
                    f"[TARGET REPLAY] {sym} hit Profit Target (${cur_target:,.2f}) on {bar_label} "
                    f"(high ${b_high:,.2f}) → filled @ ${fill_price:,.2f}"
                )
                res.stock_targets_filled += 1
                res.events.append(msg)
                st_db.log_event("TARGET_REPLAY", msg, severity="SUCCESS")
                closed_in_replay = True
                break

            # Priority 3: Ratchet trailing stop upward after surviving this bar
            if cfg.trailing_stop_pct > 0 and sym != "SGOV" and b_high > avg_cost:
                cand_stop = round(b_high * (1.0 - cfg.trailing_stop_pct / 100.0), 2)
                if cand_stop > cur_stop + 0.01:
                    cur_stop = cand_stop

        if not closed_in_replay and cur_stop > initial_stop + 0.01:
            _update_stock_stop_db(bk, sym, cur_stop)
            msg = f"[TRAILING REPLAY] Ratcheted {sym} stop-loss from ${initial_stop:,.2f} → ${cur_stop:,.2f} using offline highs."
            res.trailing_stops_ratcheted += 1
            res.events.append(msg)
            st_db.log_event("TRAILING_STOP", msg, severity="INFO")

    # -------------------------------------------------------------------------
    # 2. FUTURES & OPTIONS PAPER POSITIONS
    # -------------------------------------------------------------------------
    open_deriv = dj.list_positions(status="OPEN")
    if not open_deriv.empty:
        for _, row in open_deriv.iterrows():
            r = row.to_dict()
            res.deriv_checked += 1
            pid = int(r["id"])
            sym = str(r["ticker"]).upper()
            a_type = str(r["asset_type"])
            strategy = str(r.get("strategy") or "")
            direction = str(r.get("direction") or "LONG").upper()
            entry_spot = float(r.get("entry_spot") or 0.0)
            contracts = float(r.get("contracts") or 1.0)
            invested = float(r.get("capital_reserved") or 0.0)
            stop_lv = float(r["stop_level"]) if (r.get("stop_level") is not None and pd.notna(r["stop_level"])) else 0.0
            targ_lv = float(r["target_level"]) if (r.get("target_level") is not None and pd.notna(r["target_level"])) else 0.0

            opened_ts = _parse_ts_utc(str(r.get("opened_at") or ""))
            if opened_ts is None:
                continue
            try:
                bars = fetcher(sym, opened_ts)
            except Exception:
                continue
            if bars is None or bars.empty:
                continue

            if a_type == "Futures":
                side_sign = -1.0 if direction == "SHORT" else 1.0
                if "Proxy" in strategy:
                    mult = 1.0
                elif sym in _MICRO_MULT_BY_SYM:
                    mult = _MICRO_MULT_BY_SYM[sym]
                else:
                    mult = float(FUTURES_DIRECTORY.get(sym, {}).get("multiplier", 1.0))

                for bar_ts, bar in bars.iterrows():
                    b_open = float(bar["open"])
                    b_high = float(bar["high"])
                    b_low = float(bar["low"])
                    bar_label = pd.Timestamp(bar_ts).strftime("%Y-%m-%d %H:%M UTC")
                    hit_reason = ""
                    fill_p = 0.0

                    if direction == "SHORT":
                        if stop_lv > 0 and b_high >= stop_lv:
                            fill_p = max(b_open, stop_lv) if b_open > stop_lv else stop_lv
                            hit_reason = f"Futures SHORT Stop-Loss hit on {bar_label} (high ${b_high:,.2f} ≥ ${stop_lv:,.2f})"
                        elif targ_lv > 0 and b_low <= targ_lv:
                            fill_p = min(b_open, targ_lv) if b_open < targ_lv else targ_lv
                            hit_reason = f"Futures SHORT Profit Target hit on {bar_label} (low ${b_low:,.2f} ≤ ${targ_lv:,.2f})"
                    else:
                        if stop_lv > 0 and b_low <= stop_lv:
                            fill_p = min(b_open, stop_lv) if b_open < stop_lv else stop_lv
                            hit_reason = f"Futures LONG Stop-Loss hit on {bar_label} (low ${b_low:,.2f} ≤ ${stop_lv:,.2f})"
                        elif targ_lv > 0 and b_high >= targ_lv:
                            fill_p = max(b_open, targ_lv) if b_open > targ_lv else targ_lv
                            hit_reason = f"Futures LONG Profit Target hit on {bar_label} (high ${b_high:,.2f} ≥ ${targ_lv:,.2f})"

                    if hit_reason:
                        gross_pnl = side_sign * (fill_p - entry_spot) * mult * contracts
                        friction = invested * (friction_bps / 10_000.0)
                        net_pnl = round(gross_pnl - friction, 2)
                        dj.close_position(pid, exit_spot=fill_p, realized_pnl=net_pnl)
                        msg = f"[FUTURES REPLAY] #{pid} {sym}: {hit_reason} → filled @ ${fill_p:,.2f} (Net P&L ${net_pnl:+,.2f})"
                        res.deriv_closed += 1
                        res.events.append(msg)
                        st_db.log_event("STOP_REPLAY", msg, severity="WARNING" if net_pnl < 0 else "SUCCESS")
                        break
            else:
                # Options: check chronological 21-DTE exit crossing or hard stop/profit proxy
                exp_s = str(r.get("expiration") or "")
                exp_date = None
                if len(exp_s) == 10:
                    try:
                        exp_date = datetime.strptime(exp_s, "%Y-%m-%d").date()
                    except Exception:
                        exp_date = None
                max_p = float(r["max_profit"]) if (r.get("max_profit") is not None and pd.notna(r["max_profit"])) else None
                max_l = float(r["max_loss"]) if (r.get("max_loss") is not None and pd.notna(r["max_loss"])) else invested
                dir_sign = 1.0 if direction == "BULLISH" else (-1.0 if direction == "BEARISH" else 0.0)
                spread_delta = estimate_option_spread_delta(str(r.get("legs_summary") or ""), entry_spot)

                for bar_ts, bar in bars.iterrows():
                    b_close = float(bar["close"])
                    b_date = pd.Timestamp(bar_ts).date()
                    bar_label = pd.Timestamp(bar_ts).strftime("%Y-%m-%d")

                    est_pnl = 0.0
                    if dir_sign != 0.0 and entry_spot > 0:
                        est_pnl = dir_sign * (b_close - entry_spot) * spread_delta * 100.0 * contracts
                        est_pnl = max(est_pnl, -max_l)
                        if max_p is not None:
                            est_pnl = min(est_pnl, max_p)

                    reason = ""
                    if max_l > 0 and est_pnl <= -(max_l * (cfg.options_stop_loss_pct / 100.0)):
                        reason = f"Options Stop-Loss ({cfg.options_stop_loss_pct:.0f}% max loss) crossed on {bar_label}"
                    elif max_p and max_p > 0 and est_pnl >= max_p * (cfg.options_take_profit_pct / 100.0):
                        reason = f"OptionsANIMAL {cfg.options_take_profit_pct:.0f}% Take-Profit reached on {bar_label}"
                    elif exp_date is not None and (exp_date - b_date).days <= int(cfg.options_close_dte):
                        reason = f"OptionsANIMAL {cfg.options_close_dte}-DTE exit reached on {bar_label}"

                    if reason:
                        friction = invested * (friction_bps / 10_000.0)
                        net_pnl = round(est_pnl - friction, 2)
                        dj.close_position(pid, exit_spot=b_close, realized_pnl=net_pnl)
                        msg = f"[OPTIONS REPLAY] #{pid} {sym}: {reason} @ spot ${b_close:,.2f} (Est. Net P&L ${net_pnl:+,.2f})"
                        res.deriv_closed += 1
                        res.events.append(msg)
                        st_db.log_event("STOP_REPLAY", msg, severity="WARNING" if net_pnl < 0 else "SUCCESS")
                        break

    return res
