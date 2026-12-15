from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from app.analytics import asset_links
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
from src.trading.broker_bridge import fetch_realtime_quote, get_alpaca_account_info
from src.trading.derivatives_paper import DerivativesPaperJournal
from src.trading.derivatives_planner import (
    FuturesPlannerInputs,
    OptionsPlannerInputs,
    generate_three_futures_plans,
    generate_three_options_plans,
)
from src.trading.live_tracker import mark_derivatives_position_live
from src.trading.market_shields import (
    DEFENSIVE_BOND_TICKERS,
    MarketRegimeProfile,
    evaluate_live_market_regime,
    evaluate_vix_regime,
)
from src.trading.planner import PlannerInputs, generate_three_recommended_plans

ADAPTIVE_CHALLENGE_UNIVERSE: tuple[str, ...] = ("SPY", "QQQ", "AAPL", "MSFT", "NVDA", "SMH", "GLD", "TLT", "SGOV")

DEFAULT_PARALLEL_DB = Path("data/parallel_challenges.db")


@dataclass
class EvaluatedChallenge:
    id: int
    name: str
    asset_class: str  # "STOCKS" | "OPTIONS" | "FUTURES" | "GROWTH"
    tracking_mode: str  # "ALPACA_DEMO" | "BASKET" | "DERIV_IDS"
    discord_channel: str
    status: str  # "ACTIVE" | "PAUSED" | "COMPLETED"
    start_date: str
    end_date: str
    duration_days: int
    day_number: int
    days_remaining: int
    progress_pct: float
    initial_capital: float
    current_value: float
    invested_value: float
    cash_value: float
    pnl_dollars: float
    return_pct: float
    benchmark_ticker: str
    benchmark_start_price: float
    benchmark_live_price: float
    benchmark_return_pct: float
    alpha_vs_benchmark_pct: float
    holdings_summary: str
    holdings: list[dict[str, Any]]
    goal_note: str
    day_pnl_dollars: float = 0.0
    day_pnl_pct: float = 0.0


class ParallelChallengeStore:
    """SQLite store for running unlimited parallel Stocks, Options, and Futures experiments."""

    def __init__(self, db_path: str | Path = DEFAULT_PARALLEL_DB) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS challenges (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    name TEXT NOT NULL,
                    asset_class TEXT NOT NULL,
                    tracking_mode TEXT NOT NULL,
                    discord_channel TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'ACTIVE',
                    start_date TEXT NOT NULL,
                    end_date TEXT NOT NULL,
                    duration_days INTEGER NOT NULL,
                    initial_capital REAL NOT NULL,
                    cash_reserve REAL NOT NULL DEFAULT 0.0,
                    benchmark_ticker TEXT NOT NULL DEFAULT 'SPY',
                    benchmark_start_price REAL NOT NULL DEFAULT 0.0,
                    holdings_json TEXT NOT NULL DEFAULT '[]',
                    deriv_ids_json TEXT NOT NULL DEFAULT '[]',
                    goal_note TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS challenge_daily_snapshots (
                    challenge_id INTEGER NOT NULL,
                    snap_date TEXT NOT NULL,
                    value REAL NOT NULL,
                    PRIMARY KEY (challenge_id, snap_date)
                );
                CREATE TABLE IF NOT EXISTS challenge_rebalance_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    challenge_id INTEGER NOT NULL,
                    rebalanced_at TEXT NOT NULL,
                    rebal_date TEXT NOT NULL,
                    regime TEXT NOT NULL,
                    equity_before REAL NOT NULL,
                    turnover_pct REAL NOT NULL,
                    note TEXT NOT NULL DEFAULT ''
                );
                """
            )

    def record_and_get_prev_value(self, challenge_id: int, snap_date: str, current_value: float) -> float | None:
        """Persist today's latest challenge value and return the most recent prior day's value."""
        with self._connect() as conn:
            prev_row = conn.execute(
                """
                SELECT value FROM challenge_daily_snapshots
                WHERE challenge_id = ? AND snap_date < ?
                ORDER BY snap_date DESC
                LIMIT 1
                """,
                (int(challenge_id), snap_date),
            ).fetchone()
            conn.execute(
                """
                INSERT INTO challenge_daily_snapshots (challenge_id, snap_date, value)
                VALUES (?, ?, ?)
                ON CONFLICT(challenge_id, snap_date) DO UPDATE SET value = excluded.value
                """,
                (int(challenge_id), snap_date, float(current_value)),
            )
        return float(prev_row["value"]) if prev_row is not None else None

    def create_challenge(
        self,
        name: str,
        asset_class: str,
        tracking_mode: str,
        discord_channel: str,
        duration_days: int,
        initial_capital: float,
        cash_reserve: float = 0.0,
        benchmark_ticker: str = "SPY",
        benchmark_start_price: float | None = None,
        holdings: list[dict[str, Any]] | None = None,
        deriv_ids: list[int] | None = None,
        goal_note: str = "",
        start_date_override: str | None = None,
    ) -> int:
        now = datetime.now(timezone.utc)
        start_d = date.fromisoformat(start_date_override) if start_date_override else now.date()
        end_d = start_d + timedelta(days=max(1, int(duration_days)))
        bm_sym = benchmark_ticker.strip().upper() or "SPY"
        if benchmark_start_price is None or benchmark_start_price <= 0:
            bm_px, _ = fetch_realtime_quote(bm_sym, fallback=0.0)
        else:
            bm_px = float(benchmark_start_price)

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO challenges (
                    created_at, name, asset_class, tracking_mode, discord_channel, status,
                    start_date, end_date, duration_days, initial_capital, cash_reserve,
                    benchmark_ticker, benchmark_start_price, holdings_json, deriv_ids_json, goal_note
                ) VALUES (?, ?, ?, ?, ?, 'ACTIVE', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now.strftime("%Y-%m-%d %H:%M UTC"),
                    name.strip(),
                    asset_class.upper(),
                    tracking_mode.upper(),
                    discord_channel.strip(),
                    start_d.isoformat(),
                    end_d.isoformat(),
                    max(1, int(duration_days)),
                    float(initial_capital),
                    float(cash_reserve),
                    bm_sym,
                    round(bm_px, 2),
                    json.dumps(holdings or [], default=str),
                    json.dumps(deriv_ids or []),
                    goal_note.strip(),
                ),
            )
            return int(cur.lastrowid)

    def list_raw(self, status: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM challenges WHERE status = ? ORDER BY id ASC",
                    (status.upper(),),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM challenges ORDER BY id ASC").fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            try:
                d["holdings"] = json.loads(d["holdings_json"])
            except Exception:
                d["holdings"] = []
            try:
                d["deriv_ids"] = json.loads(d["deriv_ids_json"])
            except Exception:
                d["deriv_ids"] = []
            out.append(d)
        return out

    def set_status(self, challenge_id: int, status: str) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE challenges SET status = ? WHERE id = ?", (status.upper(), int(challenge_id)))

    def delete_challenge(self, challenge_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM challenges WHERE id = ?", (int(challenge_id),))

    def update_basket_holdings(self, challenge_id: int, holdings: list[dict[str, Any]], cash_reserve: float) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE challenges SET holdings_json = ?, cash_reserve = ? WHERE id = ?",
                (json.dumps(holdings, default=str), round(float(cash_reserve), 2), int(challenge_id)),
            )

    def get_last_rebalance(self, challenge_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM challenge_rebalance_log WHERE challenge_id = ? ORDER BY id DESC LIMIT 1",
                (int(challenge_id),),
            ).fetchone()
        return dict(row) if row else None

    def record_rebalance(
        self,
        challenge_id: int,
        regime: str,
        equity_before: float,
        turnover_pct: float,
        note: str = "",
    ) -> None:
        now = datetime.now(timezone.utc)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO challenge_rebalance_log (
                    challenge_id, rebalanced_at, rebal_date, regime, equity_before, turnover_pct, note
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(challenge_id),
                    now.strftime("%Y-%m-%d %H:%M UTC"),
                    now.strftime("%Y-%m-%d"),
                    regime,
                    round(float(equity_before), 2),
                    round(float(turnover_pct), 2),
                    note,
                ),
            )


def evaluate_all_challenges(
    store: ParallelChallengeStore | None = None,
    journal: DerivativesPaperJournal | None = None,
    status_filter: str | None = None,
    today_override: date | None = None,
    price_cache: dict[str, float] | None = None,
) -> list[EvaluatedChallenge]:
    """Compute live mark-to-market equity, return %, and SPY Alpha across EVERY parallel challenge."""
    st = store or ParallelChallengeStore()
    dj = journal or DerivativesPaperJournal()
    raw_list = st.list_raw(status=status_filter)
    if not raw_list:
        return []

    p_cache: dict[str, float] = {} if price_cache is None else price_cache
    today = today_override or datetime.now(timezone.utc).date()

    # Load Derivatives Paper Book once
    deriv_df = dj.list_positions()
    deriv_by_id: dict[int, dict[str, Any]] = {}
    if not deriv_df.empty:
        for _, row in deriv_df.iterrows():
            deriv_by_id[int(row["id"])] = row.to_dict()

    # Cache Alpaca Demo snapshot once if needed
    alp_cache: dict[str, Any] | None = None
    if any(r["tracking_mode"] == "ALPACA_DEMO" for r in raw_list):
        try:
            alp_cache = get_alpaca_account_info("DEMO")
        except Exception:
            alp_cache = None

    results: list[EvaluatedChallenge] = []
    for r in raw_list:
        cid = int(r["id"])
        init_cap = float(r["initial_capital"])
        dur = max(1, int(r["duration_days"]))
        try:
            start_d = date.fromisoformat(str(r["start_date"]))
        except Exception:
            start_d = today
        elapsed = max((today - start_d).days, 0)
        day_num = min(elapsed + 1, dur)
        days_rem = max(dur - elapsed, 0)
        prog_pct = round(min(max((elapsed / dur) * 100.0, 0.0), 100.0), 1)

        bm_sym = str(r.get("benchmark_ticker") or "SPY").upper()
        bm_start = float(r.get("benchmark_start_price") or 0.0)
        if bm_sym not in p_cache:
            p_cache[bm_sym] = fetch_realtime_quote(bm_sym, fallback=bm_start)[0]
        bm_live = p_cache[bm_sym]
        bm_ret = ((bm_live / bm_start) - 1.0) * 100.0 if bm_start > 0 else 0.0

        mode = str(r["tracking_mode"]).upper()
        holdings_eval: list[dict[str, Any]] = []
        cur_val = init_cap
        invested_val = 0.0
        cash_val = float(r.get("cash_reserve") or 0.0)

        if mode == "ALPACA_DEMO" and alp_cache is not None:
            cur_val = float(alp_cache["equity"])
            cash_val = float(alp_cache["cash"])
            invested_val = max(cur_val - cash_val, 0.0)
            for p in alp_cache.get("positions", []):
                sym = str(p.get("symbol", "")).upper()
                mv = float(p.get("market_value") or 0.0)
                upl = float(p.get("unrealized_pl") or 0.0)
                upl_pct = float(p.get("unrealized_plpc") or 0.0) * 100.0
                day_u = float(p.get("unrealized_intraday_pl") or 0.0)
                day_upct = float(p.get("unrealized_intraday_plpc") or 0.0) * 100.0
                holdings_eval.append(
                    {
                        "ticker": sym,
                        "status": "OPEN",
                        "qty": round(float(p.get("qty") or 0.0), 4),
                        "value": round(mv, 2),
                        "day_pnl": round(day_u, 2),
                        "day_ret_pct": round(day_upct, 2),
                        "pnl": round(upl, 2),
                        "ret_pct": round(upl_pct, 2),
                        "detail": f"{sym}: ${mv:,.0f} ({upl:+,.2f})",
                    }
                )
        elif mode == "DERIV_IDS":
            d_ids = [int(x) for x in r.get("deriv_ids", [])]
            tot_pnl = 0.0
            open_val = 0.0
            for did in d_ids:
                pos = deriv_by_id.get(did)
                if not pos:
                    continue
                out = mark_derivatives_position_live(pos, price_cache=p_cache)
                tot_pnl += out.pnl_dollars
                pos_status = str(pos.get("status", "OPEN")).upper()
                if pos_status == "OPEN":
                    open_val += max(out.current_value, 0.0)
                sym = str(pos["ticker"]).upper()
                holdings_eval.append(
                    {
                        "ticker": sym,
                        "strategy": str(pos.get("strategy", "")),
                        "legs": str(pos.get("legs_summary", "")),
                        "status": pos_status,
                        "invested": out.invested,
                        "value": out.current_value,
                        "pnl": out.pnl_dollars,
                        "ret_pct": out.pnl_pct,
                        "detail": f"{sym} {pos.get('strategy','')}: ${out.current_value:,.0f} ({out.pnl_dollars:+,.2f})",
                    }
                )
            cur_val = max(init_cap + tot_pnl, 0.0)
            invested_val = open_val
            cash_val = max(cur_val - open_val, 0.0)
        else:
            # BASKET mode (Stocks / ETFs / Growth virtual basket marked live to Yahoo/IEX)
            tot_mkt = 0.0
            for h in r.get("holdings", []):
                sym = str(h.get("ticker", "")).upper()
                inv = float(h.get("dollars") or 0.0)
                entry_p = float(h.get("entry_price") or 0.0)
                shares = float(h.get("shares") or 0.0)
                if not sym or inv <= 0:
                    continue
                if sym not in p_cache:
                    p_cache[sym] = fetch_realtime_quote(sym, fallback=entry_p)[0]
                live_p = p_cache[sym]
                if shares > 0 and live_p > 0:
                    mv = shares * live_p
                elif entry_p > 0 and live_p > 0:
                    mv = inv * (live_p / entry_p)
                else:
                    mv = inv
                pnl_h = mv - inv
                ret_h = (pnl_h / inv) * 100.0 if inv > 0 else 0.0
                tot_mkt += mv
                holdings_eval.append(
                    {
                        "ticker": sym,
                        "status": "OPEN",
                        "invested": round(inv, 2),
                        "entry": round(entry_p, 2),
                        "live": round(live_p, 2),
                        "value": round(mv, 2),
                        "pnl": round(pnl_h, 2),
                        "ret_pct": round(ret_h, 2),
                        "detail": f"{sym}: ${mv:,.2f} ({pnl_h:+,.2f})",
                    }
                )
            invested_val = tot_mkt
            cur_val = tot_mkt + cash_val

        pnl_d = cur_val - init_cap
        ret_pct = (pnl_d / init_cap) * 100.0 if init_cap > 0 else 0.0
        alpha = ret_pct - bm_ret

        # Compute Today's P&L ($ and %) for every challenge type
        if mode == "ALPACA_DEMO" and alp_cache is not None:
            day_pnl_d = float(alp_cache.get("day_pnl") or 0.0)
            day_pnl_pct = float(alp_cache.get("day_pnl_pct") or 0.0)
            st.record_and_get_prev_value(cid, today.isoformat(), cur_val)
        else:
            prev_val = st.record_and_get_prev_value(cid, today.isoformat(), cur_val)
            base_val = prev_val if (prev_val is not None and prev_val > 0) else init_cap
            day_pnl_d = cur_val - base_val
            day_pnl_pct = (day_pnl_d / base_val) * 100.0 if base_val > 0 else 0.0

        h_summary = " · ".join(str(x["detail"]) for x in holdings_eval[:5]) if holdings_eval else "100% Cash"

        results.append(
            EvaluatedChallenge(
                id=cid,
                name=str(r["name"]),
                asset_class=str(r["asset_class"]),
                tracking_mode=mode,
                discord_channel=str(r["discord_channel"]),
                status=str(r["status"]),
                start_date=str(r["start_date"]),
                end_date=str(r["end_date"]),
                duration_days=dur,
                day_number=day_num,
                days_remaining=days_rem,
                progress_pct=prog_pct,
                initial_capital=round(init_cap, 2),
                current_value=round(cur_val, 2),
                invested_value=round(invested_val, 2),
                cash_value=round(cash_val, 2),
                pnl_dollars=round(pnl_d, 2),
                return_pct=round(ret_pct, 2),
                benchmark_ticker=bm_sym,
                benchmark_start_price=round(bm_start, 2),
                benchmark_live_price=round(bm_live, 2),
                benchmark_return_pct=round(bm_ret, 2),
                alpha_vs_benchmark_pct=round(alpha, 2),
                holdings_summary=h_summary,
                holdings=holdings_eval,
                goal_note=str(r.get("goal_note") or ""),
                day_pnl_dollars=round(day_pnl_d, 2),
                day_pnl_pct=round(day_pnl_pct, 2),
            )
        )

    return results


def launch_full_parallel_suite(
    forecaster: TimesFM2p5Forecaster,
    store: ParallelChallengeStore | None = None,
    journal: DerivativesPaperJournal | None = None,
    ledger: LivePredictionLedger | None = None,
) -> list[int]:
    """Launch all 4 core parallel challenges (Alpaca $100k, Stocks $1k, Options $1k, Futures $10k) if not already running."""
    st = store or ParallelChallengeStore()
    dj = journal or DerivativesPaperJournal()
    led = ledger or LivePredictionLedger()
    existing_names = {r["name"] for r in st.list_raw(status="ACTIVE")}
    today_s = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    spy_px, _ = fetch_realtime_quote("SPY", fallback=723.02)
    created_ids: list[int] = []

    # 1. Stocks/ETFs — Alpaca $100k Full-Auto Challenge
    n1 = "Challenge #1 · Alpaca $100k Full-Auto (Stocks/ETFs)"
    if n1 not in existing_names:
        cid = st.create_challenge(
            name=n1,
            asset_class="STOCKS",
            tracking_mode="ALPACA_DEMO",
            discord_channel="stock_plans",
            duration_days=30,
            initial_capital=100_000.0,
            benchmark_ticker="SPY",
            benchmark_start_price=spy_px,
            goal_note="24/5 Full-Auto Paper on Alpaca Paper with server-side Bracket Stops & VIX/Fed Shields.",
        )
        created_ids.append(cid)

    # 2. Stocks/ETFs — $1,000 Balanced Portfolio Challenge
    n2 = "Challenge #2 · $1,000 Balanced ETF & Blue-Chip Plan"
    if n2 not in existing_names:
        s_plans = generate_three_recommended_plans(
            PlannerInputs(amount=1_000.0, risk_appetite="Balanced", timeline_key="Medium-Term (3 Months / 60 trading days)"),
            forecaster,
        )
        best_s = next((p for p in s_plans if p.is_best_match), s_plans[1])
        h_list = [
            {
                "ticker": h.ticker,
                "name": h.name,
                "role": h.role,
                "dollars": h.dollars,
                "entry_price": h.current_price,
                "shares": h.shares,
                "stop_loss": h.stop_loss,
                "target_price": h.target_price,
            }
            for h in best_s.holdings
        ]
        for h in best_s.holdings:
            led.log_prediction(
                ticker=h.ticker,
                origin_date=today_s,
                horizon_days=60,
                spot_price=h.current_price,
                pred_mid=h.current_price * (1.0 + h.projected_move_pct / 100.0),
                pred_lo10=h.stop_loss,
                pred_hi90=h.target_price,
                source="parallel_stocks_1k",
            )
        cid = st.create_challenge(
            name=n2,
            asset_class="STOCKS",
            tracking_mode="BASKET",
            discord_channel="stock_plans",
            duration_days=90,
            initial_capital=1_000.0,
            cash_reserve=0.0,
            benchmark_ticker="SPY",
            benchmark_start_price=spy_px,
            holdings=h_list,
            goal_note=f"{best_s.title} — testing a beginner $1,000 diversified stock/bond plan over 90 days.",
        )
        created_ids.append(cid)

    # 3. Options — $1,000 Defined-Risk OptionsANIMAL Challenge
    n3 = "Challenge #3 · $1,000 Defined-Risk Options (30–45 DTE)"
    if n3 not in existing_names:
        o_plans = generate_three_options_plans(
            OptionsPlannerInputs(budget=1_000.0, risk_appetite="Balanced"),
            forecaster,
        )
        best_o = next((p for p in o_plans if p.is_best_match), o_plans[1])
        opt_ids: list[int] = []
        for t in best_o.trades:
            if t.direction == "Bullish":
                opt_stop = min(t.tfm_lo10_price, round(t.spot_price * 0.96, 2))
                opt_target = max(t.tfm_hi90_price, round(t.spot_price * 1.04, 2))
            else:
                opt_stop = max(t.tfm_hi90_price, round(t.spot_price * 1.04, 2))
                opt_target = min(t.tfm_lo10_price, round(t.spot_price * 0.96, 2))
            pid = dj.open_position(
                asset_type="Options",
                plan_title=f"{n3} · {best_o.title}",
                ticker=t.ticker,
                strategy=t.strategy,
                direction=t.direction,
                legs_summary=t.legs_summary,
                expiration=t.expiration,
                contracts=t.contracts,
                entry_spot=t.spot_price,
                capital_reserved=t.capital_required,
                max_profit=t.max_profit,
                max_loss=t.max_loss,
                stop_level=opt_stop,
                target_level=opt_target,
                management_rule=t.management_rule,
            )
            opt_ids.append(pid)
            led.log_prediction(
                ticker=t.ticker,
                origin_date=today_s,
                horizon_days=max(int(round(t.dte_calendar * 252 / 365)), 5),
                spot_price=t.spot_price,
                pred_mid=t.tfm_mid_price,
                pred_lo10=t.tfm_lo10_price,
                pred_hi90=t.tfm_hi90_price,
                source="parallel_options_1k",
            )
        cid = st.create_challenge(
            name=n3,
            asset_class="OPTIONS",
            tracking_mode="DERIV_IDS",
            discord_channel="options",
            duration_days=45,
            initial_capital=1_000.0,
            cash_reserve=best_o.cash_reserve,
            benchmark_ticker="SPY",
            benchmark_start_price=spy_px,
            deriv_ids=opt_ids,
            goal_note=f"{best_o.title} — 100% defined-risk vertical spreads with 50% profit / 21-DTE auto-exit.",
        )
        created_ids.append(cid)

    # 4. Futures — $10,000 Margin-Safe CME Micro Futures Challenge
    n4 = "Challenge #4 · $10,000 CME Micro Futures Trend"
    if n4 not in existing_names:
        f_plans = generate_three_futures_plans(
            FuturesPlannerInputs(budget=10_000.0, risk_appetite="Balanced"),
            forecaster,
        )
        best_f = next((p for p in f_plans if p.is_best_match), f_plans[1])
        fut_ids: list[int] = []
        for p in best_f.positions:
            pid = dj.open_position(
                asset_type="Futures",
                plan_title=f"{n4} · {best_f.title}",
                ticker=p.trade_symbol,
                strategy=p.mode,
                direction=p.side,
                legs_summary=f"{p.side} {p.trade_symbol} @ ${p.entry_price:,.2f} (Notional ${p.notional_value:,.0f})",
                expiration="Front-Month / Roll",
                contracts=p.contracts,
                entry_spot=p.entry_price,
                capital_reserved=p.margin_required,
                max_profit=p.dollar_gain_to_target,
                max_loss=p.dollar_risk_to_stop,
                stop_level=p.stop_price,
                target_level=p.target_price,
                management_rule=p.management_rule,
            )
            fut_ids.append(pid)
            led.log_prediction(
                ticker=p.root_symbol,
                origin_date=today_s,
                horizon_days=20,
                spot_price=p.entry_price,
                pred_mid=p.entry_price * (1.0 + p.tfm_move_pct / 100.0),
                pred_lo10=min(p.stop_price, p.target_price),
                pred_hi90=max(p.stop_price, p.target_price),
                source="parallel_futures_10k",
            )
        cid = st.create_challenge(
            name=n4,
            asset_class="FUTURES",
            tracking_mode="DERIV_IDS",
            discord_channel="futures",
            duration_days=30,
            initial_capital=10_000.0,
            cash_reserve=best_f.free_cash_buffer,
            benchmark_ticker="SPY",
            benchmark_start_price=spy_px,
            deriv_ids=fut_ids,
            goal_note=f"{best_f.title} — CME Micro Futures with hard bracket stops & >70% free margin cushion.",
        )
        created_ids.append(cid)

    return created_ids


def compute_adaptive_bull_bear_allocation(
    forecaster: TimesFM2p5Forecaster,
    total_capital: float,
    tickers: list[str] | tuple[str, ...] = ADAPTIVE_CHALLENGE_UNIVERSE,
    horizon_days: int = 20,
) -> tuple[MarketRegimeProfile, list[dict[str, Any]], float, list[dict[str, Any]]]:
    """Compute strictly isolated Regime-Adaptive Bull Offense / Bear Defense basket weights.

    Returns ``(regime_profile, holdings_list, cash_reserve, ledger_entries)``.
    Does NOT read or modify Autopilot config, Alpaca, or Challenges #1–#4.
    """
    import numpy as np

    from app.analytics import analyze_asset_behavior, asset_name, compute_implied_price_cone
    from src.backtest.portfolio_backtest import _cap_and_normalize_weights
    from src.data.loader import fetch_live_ohlcv

    vix = evaluate_vix_regime()
    reg = evaluate_live_market_regime(vix_level=vix.vix_level)
    unique = list(dict.fromkeys([t.strip().upper() for t in tickers if t.strip()]))

    contexts: list[np.ndarray] = []
    meta: list[tuple[str, dict[str, object], float]] = []
    for sym in unique:
        try:
            df = fetch_live_ohlcv(sym, interval="1d", period="5y", auto_adjust=True)
            close = df["close"].astype(float)
            lr = np.log(close / close.shift(1)).dropna()
            if len(lr) < 60:
                continue
            beh = analyze_asset_behavior(df, interval="1d")
            live_p, _ = fetch_realtime_quote(sym, fallback=float(beh["last_price"]))
            contexts.append(lr.to_numpy(dtype=np.float32)[-512:])
            meta.append((sym, beh, live_p if live_p > 0 else float(beh["last_price"])))
        except Exception:
            continue

    if not contexts or total_capital <= 0:
        return reg, [], round(max(total_capital, 0.0), 2), []

    fc = forecaster.predict_batch(contexts=contexts, horizon=horizon_days)
    z90 = 1.2815515655446004
    raw_w = np.zeros(len(meta), dtype=np.float64)
    scored_rows: list[dict[str, Any]] = []

    spy_pred_v = 15.0
    for idx, (sym, beh, live_p) in enumerate(meta):
        pt = fc.point[idx]
        qs = fc.quantiles[idx]
        cone = compute_implied_price_cone(live_p, pt, qs)
        end_mid = float(cone["mid"][-1])
        end_lo = float(cone["lo10"][-1])
        end_hi = float(cone["hi90"][-1])
        proj = ((end_mid / live_p) - 1.0) * 100.0
        lo_p = ((end_lo / live_p) - 1.0) * 100.0
        hi_p = ((end_hi / live_p) - 1.0) * 100.0
        rr = max(hi_p, 0.01) / max(abs(min(lo_p, -0.01)), 0.01)
        step_sig = float(np.mean((qs[:, 8] - qs[:, 0]) / (2.0 * z90)))
        pvol = max(step_sig * float(np.sqrt(252.0)) * 100.0, 4.0)
        if sym == "SPY":
            spy_pred_v = pvol

        trend_str = str(beh["trend"])
        is_downtrend = trend_str == "Downtrend"
        r6m = float(beh.get("ret_6m") or 0.0) / 100.0
        trend_pts = {"Strong Uptrend": 40.0, "Mild Uptrend": 28.0, "Sideways / Choppy": 14.0, "Downtrend": 0.0}.get(trend_str, 12.0)
        tfm_pts = (min(20.0, 8.0 + proj * 3.0) if proj > 0 else max(0.0, 8.0 + proj * 2.5))
        tfm_pts += 15.0 if rr >= 1.15 else (9.0 if rr >= 0.95 else 3.0)
        mom_pts = 15.0 if r6m > 0 else 5.0
        vol_pts = 10.0 if pvol < 25.0 else (5.0 if pvol < 40.0 else 0.0)
        score = min(100.0, max(0.0, trend_pts + tfm_pts + mom_pts + vol_pts))

        is_bond = sym in DEFENSIVE_BOND_TICKERS
        if reg.regime == "BULL_OFFENSE":
            if (not is_bond) and (not is_downtrend) and score >= 55.0 and r6m > 0.0:
                mom_boost = 1.0 + float(np.clip(r6m, 0.0, 1.5))
                tfm_boost = 1.0 + (0.15 if proj > 0 else 0.0) + (0.10 if rr >= 1.10 else 0.0)
                raw_w[idx] = (score / 100.0) * mom_boost * tfm_boost / float(np.sqrt(max(pvol, 6.0)))
        elif reg.regime == "NORMAL_BALANCED":
            if (not is_downtrend) and score >= 55.0:
                raw_w[idx] = (reg.target_annual_vol_pct / pvol) * (score / 100.0) * 0.22
        else:
            is_haven = is_bond or sym == "GLD"
            if (trend_str in ("Strong Uptrend", "Mild Uptrend") or is_haven) and score >= 50.0 and (proj > 0.0 or rr >= 1.15):
                vol_brake = min(1.0, 22.0 / max(spy_pred_v, 1.0))
                raw_w[idx] = (reg.target_annual_vol_pct / pvol) * (score / 100.0) * 0.14 * vol_brake

        scored_rows.append(
            {
                "ticker": sym,
                "name": asset_name(sym),
                "live_p": live_p,
                "end_mid": end_mid,
                "end_lo": end_lo,
                "end_hi": end_hi,
                "score": score,
                "role": "Defensive Haven" if (is_bond or sym == "GLD") else "Bull Leader",
            }
        )

    weights = _cap_and_normalize_weights(
        raw_w,
        max_invested=reg.max_invested_pct / 100.0,
        max_pos=reg.max_position_pct / 100.0,
        scale_up=(reg.regime == "BULL_OFFENSE"),
    )

    holdings: list[dict[str, Any]] = []
    ledger_entries: list[dict[str, Any]] = []
    deployed = 0.0
    for idx, w in enumerate(weights):
        if w < 0.02:
            continue
        item = scored_rows[idx]
        dollars = round(total_capital * float(w), 2)
        px = float(item["live_p"])
        if dollars < 25.0 or px <= 0:
            continue
        deployed += dollars
        holdings.append(
            {
                "ticker": item["ticker"],
                "name": item["name"],
                "role": f"{item['role']} ({reg.regime})",
                "dollars": dollars,
                "entry_price": round(px, 2),
                "shares": round(dollars / px, 6),
                "stop_loss": round(min(float(item["end_lo"]), px * 0.94), 2),
                "target_price": round(max(float(item["end_hi"]), px * 1.04), 2),
            }
        )
        ledger_entries.append(
            {
                "ticker": item["ticker"],
                "spot_price": px,
                "pred_mid": float(item["end_mid"]),
                "pred_lo10": float(item["end_lo"]),
                "pred_hi90": float(item["end_hi"]),
            }
        )

    cash_reserve = round(max(total_capital - deployed, 0.0), 2)
    return reg, holdings, cash_reserve, ledger_entries


def launch_adaptive_bull_bear_challenge(
    forecaster: TimesFM2p5Forecaster,
    initial_capital: float = 10_000.0,
    duration_days: int = 30,
    store: ParallelChallengeStore | None = None,
    ledger: LivePredictionLedger | None = None,
) -> int:
    """Create isolated Challenge #5 (Adaptive Bull Offense / Bear Defense) without touching Challenges #1–#4."""
    st = store or ParallelChallengeStore()
    led = ledger or LivePredictionLedger()
    name = f"Challenge #5 · ${initial_capital:,.0f} Adaptive Bull/Bear Leaders"
    for existing in st.list_raw(status="ACTIVE"):
        if existing["name"] == name:
            return int(existing["id"])

    reg, holdings, cash_res, led_entries = compute_adaptive_bull_bear_allocation(
        forecaster=forecaster,
        total_capital=initial_capital,
    )
    today_s = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    spy_px, _ = fetch_realtime_quote("SPY", fallback=700.0)
    for le in led_entries:
        led.log_prediction(
            ticker=le["ticker"],
            origin_date=today_s,
            horizon_days=20,
            spot_price=le["spot_price"],
            pred_mid=le["pred_mid"],
            pred_lo10=le["pred_lo10"],
            pred_hi90=le["pred_hi90"],
            source="parallel_adaptive_10k",
        )
    cid = st.create_challenge(
        name=name,
        asset_class="GROWTH",
        tracking_mode="BASKET",
        discord_channel="stock_plans",
        duration_days=duration_days,
        initial_capital=initial_capital,
        cash_reserve=cash_res,
        benchmark_ticker="SPY",
        benchmark_start_price=spy_px,
        holdings=holdings,
        goal_note=(
            f"Isolated Regime-Adaptive Bull Offense / Bear Defense experiment (started in {reg.regime}): "
            "95% in momentum leaders during calm bulls, auto-rotates to 55%+ cash & havens in bear storms."
        ),
    )
    st.record_rebalance(cid, reg.regime, initial_capital, 100.0 if holdings else 0.0, note="Initial launch")
    return cid


def rebalance_adaptive_challenges_if_due(
    forecaster: TimesFM2p5Forecaster,
    store: ParallelChallengeStore | None = None,
    ledger: LivePredictionLedger | None = None,
    min_days_between_rebalances: int = 5,
    fee_bps: float = 5.0,
) -> list[str]:
    """Rebalance ONLY isolated Adaptive Bull/Bear challenges (asset_class='GROWTH') on regime shifts or every N days."""
    st = store or ParallelChallengeStore()
    led = ledger or LivePredictionLedger()
    raw_active = [
        r
        for r in st.list_raw(status="ACTIVE")
        if str(r.get("asset_class", "")).upper() == "GROWTH"
        and str(r.get("tracking_mode", "")).upper() == "BASKET"
        and "adaptive" in str(r.get("name", "")).lower()
    ]
    if not raw_active:
        return []

    today = datetime.now(timezone.utc).date()
    today_s = today.isoformat()
    vix = evaluate_vix_regime()
    live_reg = evaluate_live_market_regime(vix_level=vix.vix_level)
    notes: list[str] = []

    eval_map = {e.id: e for e in evaluate_all_challenges(store=st, status_filter="ACTIVE")}
    for r in raw_active:
        cid = int(r["id"])
        last = st.get_last_rebalance(cid)
        regime_changed = last is not None and str(last.get("regime", "")) != live_reg.regime
        days_since = 999
        if last and last.get("rebal_date"):
            try:
                days_since = (today - date.fromisoformat(str(last["rebal_date"]))).days
            except Exception:
                days_since = 999
        if not regime_changed and days_since < min_days_between_rebalances:
            continue

        ev = eval_map.get(cid)
        cur_eq = float(ev.current_value) if ev is not None else float(r["initial_capital"])
        reg, new_holdings, new_cash, led_entries = compute_adaptive_bull_bear_allocation(
            forecaster=forecaster,
            total_capital=cur_eq,
        )
        old_w = {str(h["ticker"]).upper(): float(h.get("value") or h.get("dollars") or 0.0) / max(cur_eq, 1e-6) for h in (ev.holdings if ev else [])}
        new_w = {str(h["ticker"]).upper(): float(h["dollars"]) / max(cur_eq, 1e-6) for h in new_holdings}
        all_syms = set(old_w) | set(new_w)
        turnover_frac = sum(abs(new_w.get(s, 0.0) - old_w.get(s, 0.0)) for s in all_syms)
        if not regime_changed and turnover_frac < 0.06:
            st.record_rebalance(cid, reg.regime, cur_eq, turnover_frac * 100.0, note="Skipped (drift < 6%)")
            continue

        # Deduct realistic friction from cash reserve
        fee_dollars = round(cur_eq * turnover_frac * (fee_bps / 10_000.0), 2)
        adj_cash = round(max(new_cash - fee_dollars, 0.0), 2)
        st.update_basket_holdings(cid, new_holdings, adj_cash)
        reason = f"Regime shift -> {reg.regime}" if regime_changed else f"Scheduled {days_since}d rebalance ({reg.regime})"
        st.record_rebalance(cid, reg.regime, cur_eq, turnover_frac * 100.0, note=reason)
        for le in led_entries:
            led.log_prediction(
                ticker=le["ticker"],
                origin_date=today_s,
                horizon_days=20,
                spot_price=le["spot_price"],
                pred_mid=le["pred_mid"],
                pred_lo10=le["pred_lo10"],
                pred_hi90=le["pred_hi90"],
                source="parallel_adaptive_10k",
            )
        notes.append(f"Challenge #{cid} rebalanced ({reason}, turnover {turnover_frac * 100:.1f}%, {len(new_holdings)} holdings)")
    return notes


def dispatch_all_parallel_challenges_to_discord(
    label: str = "Parallel Experiments Update",
    store: ParallelChallengeStore | None = None,
    journal: DerivativesPaperJournal | None = None,
    ledger: LivePredictionLedger | None = None,
) -> dict[str, list[str]]:
    """Post each challenge to its dedicated Discord channel (#stock-etf-plans, #options-desk, #futures-desk)
    AND post the Head-to-Head Leaderboard to #model-leaderboard + Prediction Ledger to #prediction-ledger!
    """
    evals = evaluate_all_challenges(store=store, journal=journal, status_filter="ACTIVE")
    led = ledger or LivePredictionLedger()
    results: dict[str, list[str]] = {}
    if not evals:
        return results

    # 1. Group challenges by their dedicated Discord channel and post per-channel detailed cards
    by_channel: dict[str, list[EvaluatedChallenge]] = {}
    for ev in evals:
        by_channel.setdefault(ev.discord_channel, []).append(ev)

    for ch_key, items in by_channel.items():
        top_cls = items[0].asset_class
        ch_sections: list[str] = [f"### 📡 {label} · {top_cls.title()} Channel ({len(items)} Active)"]
        for ev in items:
            mood = "🟢" if ev.pnl_dollars >= 0 else "🔴"
            today_word = "Up today" if ev.day_pnl_dollars >= 0 else "Down today"
            total_word = "Profit since start" if ev.pnl_dollars >= 0 else "Loss since start"
            goal_word = (
                f"Beating {ev.benchmark_ticker} goal"
                if ev.alpha_vs_benchmark_pct >= 0
                else f"Behind {ev.benchmark_ticker} goal"
            )
            score_tbl = format_discord_table(
                ["Metric", "Value", "Plain English"],
                [
                    ["Started With", f"${ev.initial_capital:,.0f}", f"Start {ev.start_date} (Day {ev.day_number}/{ev.duration_days} · {ev.progress_pct:.0f}% done)"],
                    ["Worth Now", f"${ev.current_value:,.2f}", f"Invested ${ev.invested_value:,.0f} · Safe Cash ${ev.cash_value:,.0f}"],
                    ["Today ($ / %)", f"{fmt_signed_usd(ev.day_pnl_dollars)} ({ev.day_pnl_pct:+.2f}%)", today_word],
                    ["Total ($ / %)", f"{fmt_signed_usd(ev.pnl_dollars)} ({ev.return_pct:+.2f}%)", total_word],
                    [f"Goal vs {ev.benchmark_ticker}", f"{ev.alpha_vs_benchmark_pct:+.2f}%", f"{goal_word} ({ev.benchmark_ticker} {ev.benchmark_return_pct:+.2f}%)"],
                ],
                alignments=["l", "r", "l"],
                max_col_width=44,
                max_width=92,
            )
            ch_sections.append(f"**{mood} {ev.name} ({ev.days_remaining}d left)**")
            ch_sections.append(
                format_origin_story(
                    start_date=ev.start_date,
                    initial_capital=ev.initial_capital,
                    current_value=ev.current_value,
                    day_number=ev.day_number,
                    duration_days=ev.duration_days,
                    today_pnl_dollars=ev.day_pnl_dollars,
                    today_pnl_pct=ev.day_pnl_pct,
                    benchmark_ticker=ev.benchmark_ticker,
                    alpha_vs_benchmark_pct=ev.alpha_vs_benchmark_pct,
                    label="Scoreboard",
                )
            )
            ch_sections.append(score_tbl)
            if ev.holdings:
                h_rows = []
                for h in ev.holdings[:8]:
                    day_txt = fmt_signed_usd(float(h["day_pnl"]), 0) if "day_pnl" in h else "—"
                    h_state = str(h.get("status") or "OPEN").upper()
                    h_rows.append(
                        [
                            str(h.get("ticker", ""))[:10],
                            h_state,
                            f"${float(h.get('value', 0)):,.0f}",
                            day_txt,
                            f"{fmt_signed_usd(float(h.get('pnl', 0)), 0)} ({float(h.get('ret_pct', 0)):+.1f}%)",
                        ]
                    )
                h_tbl = format_discord_table(
                    ["Ticker", "State", "Worth Now", "Today $", "Total ($ / %)"],
                    h_rows,
                    alignments=["l", "l", "r", "r", "r"],
                    max_col_width=22,
                    max_width=92,
                )
                ch_sections.append(h_tbl)
            ch_sections.append(
                format_column_guide(
                    [
                        ("State", "OPEN (still active) or CLOSED (already exited)"),
                        ("Today ($ / %)", "gained (+) or lost (-) today"),
                        ("Total ($ / %)", "profit (+) or loss (-) since day 1"),
                        (f"Goal vs {ev.benchmark_ticker}", "+% beating S&P 500, -% behind"),
                    ]
                )
            )

        payload = {
            "username": f"Sentinel AI · {top_cls.title()} Desk",
            "content": "\n".join(ch_sections),
        }
        try:
            results[ch_key] = send_alert_message(
                f"{label} ({ch_key}): {len(items)} active challenge(s)",
                discord_payload=payload,
                channel=ch_key,
            )
        except Exception as exc:
            results[ch_key] = [f"Error: {exc}"]

    # 2. Master Head-to-Head Leaderboard posted to #model-leaderboard (full-width table)
    ranked = sorted(evals, key=lambda x: x.return_pct, reverse=True)
    lb_rows = []
    for idx, ev in enumerate(ranked):
        short_name = ev.name.replace("Challenge ", "").split("·")[-1].strip()[:22]
        vs_tag = "Ahead" if ev.alpha_vs_benchmark_pct >= 0 else "Behind"
        lb_rows.append(
            [
                f"#{idx + 1}",
                short_name,
                f"${ev.current_value:,.2f}",
                f"{fmt_signed_usd(ev.day_pnl_dollars, 0)} ({ev.day_pnl_pct:+.1f}%)",
                f"{fmt_signed_usd(ev.pnl_dollars, 0)} ({ev.return_pct:+.1f}%)",
                f"{ev.alpha_vs_benchmark_pct:+.2f}% ({vs_tag})",
            ]
        )
    bm_ref = ranked[0]
    lb_tbl = format_discord_table(
        ["#", "Challenge", "Worth Now", "Today ($ / %)", "Total ($ / %)", f"vs {bm_ref.benchmark_ticker} Goal"],
        lb_rows,
        alignments=["r", "l", "r", "r", "r", "r"],
        max_col_width=22,
        max_width=92,
    )
    lb_guide = format_column_guide(
        [
            ("Worth Now", "current total value"),
            ("Today ($ / %)", "gained (+) or lost (-) today"),
            ("Total ($ / %)", "total profit (+) or loss (-) since day 1"),
            (f"vs {bm_ref.benchmark_ticker} Goal", "+% (Ahead) beating S&P 500, -% (Behind) trailing"),
        ]
    )
    lb_stories = [
        f"• **{ev.name.split('·')[-1].strip()}**: Started `{ev.start_date}` with **${ev.initial_capital:,.0f}** → now **${ev.current_value:,.2f}** (**{fmt_signed_usd(ev.pnl_dollars, 0)}** / **{ev.return_pct:+.2f}%**)"
        for ev in ranked
    ]
    lb_payload = {
        "username": "Sentinel AI · Leaderboard",
        "content": (
            f"### 🏆 Parallel Experiments Leaderboard — {label}\n"
            f"📖 **Where Everyone Started vs. Right Now:**\n"
            + "\n".join(lb_stories)
            + f"\nBenchmark **{bm_ref.benchmark_ticker}**: `${bm_ref.benchmark_start_price:,.2f}` → "
            f"`${bm_ref.benchmark_live_price:,.2f}` (**`{bm_ref.benchmark_return_pct:+.2f}%`**)\n"
            f"{lb_tbl}\n{lb_guide}"
        ),
    }
    try:
        results["leaderboard"] = send_alert_message(
            f"Leaderboard: {len(ranked)} parallel challenges",
            discord_payload=lb_payload,
            channel="leaderboard",
        )
    except Exception as exc:
        results["leaderboard"] = [f"Error: {exc}"]

    # 3. Prediction Ledger Scorecard posted to #prediction-ledger (full-width table)
    sc = led.get_scorecard()
    hit_txt = f"{sc['hit_rate_pct']:.1f}%" if sc.get("hit_rate_pct") is not None else "Pending"
    b80_txt = f"{sc['band_80_pct']:.1f}%" if sc.get("band_80_pct") is not None else "Pending"
    led_tbl = format_discord_table(
        ["Metric", "Value", "What It Means"],
        [
            ["Total Logged", str(sc["total"]), "Forecasts saved before outcome was known"],
            ["Pending Grading", str(sc["pending"]), "Waiting for target date to arrive"],
            ["Graded Outcomes", str(sc["graded"]), "Checked against real market closes"],
            ["Direction Hit", hit_txt, "% of times AI called up vs down right"],
            ["80% Range Band", b80_txt, "% of real prices landing inside AI's band"],
        ],
        alignments=["l", "r", "l"],
        max_col_width=46,
        max_width=92,
    )
    led_payload = {
        "username": "Sentinel AI · Prediction Ledger",
        "content": f"### 🎯 Live AI Prediction Report Card — {label}\n{led_tbl}",
    }
    try:
        results["prediction_ledger"] = send_alert_message(
            f"Prediction Ledger: {sc['total']} logged, {sc['graded']} graded",
            discord_payload=led_payload,
            channel="prediction_ledger",
        )
    except Exception as exc:
        results["prediction_ledger"] = [f"Error: {exc}"]

    return results
