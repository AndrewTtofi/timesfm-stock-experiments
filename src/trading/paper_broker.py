from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

DEFAULT_DB_PATH = Path("data/paper_portfolio.db")
ALPACA_PAPER_BASE_URL = "https://paper-api.alpaca.markets/v2"


@dataclass
class PortfolioSnapshot:
    broker_name: str
    starting_cash: float
    cash: float
    invested_value: float
    total_equity: float
    unrealized_pnl: float
    unrealized_pnl_pct: float
    total_return_pct: float
    daily_pnl_pct: float
    drawdown_pct: float
    positions: dict[str, dict[str, float]]


class LocalPaperBroker:
    """Zero-risk local SQLite paper portfolio with full order audit log and stop/target tracking."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH, default_cash: float = 10_000.0) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db(default_cash)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self, default_cash: float) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS account (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    starting_cash REAL NOT NULL,
                    cash REAL NOT NULL,
                    high_water_mark REAL NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS positions (
                    ticker TEXT PRIMARY KEY,
                    shares REAL NOT NULL,
                    avg_cost REAL NOT NULL,
                    stop_loss REAL,
                    take_profit REAL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS orders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    side TEXT NOT NULL,
                    shares REAL NOT NULL,
                    price REAL NOT NULL,
                    notional REAL NOT NULL,
                    fee REAL NOT NULL,
                    stop_loss REAL,
                    take_profit REAL,
                    source TEXT NOT NULL,
                    rationale TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS equity_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    total_equity REAL NOT NULL,
                    cash REAL NOT NULL,
                    invested_value REAL NOT NULL,
                    drawdown_pct REAL NOT NULL
                );
                """
            )
            row = conn.execute("SELECT id FROM account WHERE id = 1").fetchone()
            if row is None:
                now = datetime.now(timezone.utc).isoformat()
                conn.execute(
                    "INSERT INTO account (id, starting_cash, cash, high_water_mark, created_at) VALUES (1, ?, ?, ?, ?)",
                    (float(default_cash), float(default_cash), float(default_cash), now),
                )
                conn.execute(
                    "INSERT INTO equity_history (timestamp, total_equity, cash, invested_value, drawdown_pct) VALUES (?, ?, ?, 0.0, 0.0)",
                    (now, float(default_cash), float(default_cash)),
                )

    def reset_portfolio(self, starting_cash: float = 10_000.0) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute("DELETE FROM positions")
            conn.execute("DELETE FROM orders")
            conn.execute("DELETE FROM equity_history")
            conn.execute(
                "UPDATE account SET starting_cash = ?, cash = ?, high_water_mark = ?, created_at = ? WHERE id = 1",
                (float(starting_cash), float(starting_cash), float(starting_cash), now),
            )
            conn.execute(
                "INSERT INTO equity_history (timestamp, total_equity, cash, invested_value, drawdown_pct) VALUES (?, ?, ?, 0.0, 0.0)",
                (now, float(starting_cash), float(starting_cash)),
            )

    def get_positions_raw(self) -> dict[str, dict[str, float]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM positions WHERE shares > 1e-8").fetchall()
        return {
            str(r["ticker"]): {
                "shares": float(r["shares"]),
                "avg_cost": float(r["avg_cost"]),
                "stop_loss": float(r["stop_loss"]) if r["stop_loss"] is not None else 0.0,
                "take_profit": float(r["take_profit"]) if r["take_profit"] is not None else 0.0,
            }
            for r in rows
        }

    def get_snapshot(self, live_prices: dict[str, float], record_history: bool = False) -> PortfolioSnapshot:
        with self._connect() as conn:
            acc = conn.execute("SELECT * FROM account WHERE id = 1").fetchone()
            pos_rows = conn.execute("SELECT * FROM positions WHERE shares > 1e-8").fetchall()
            prev_eq_row = conn.execute(
                "SELECT total_equity FROM equity_history ORDER BY id DESC LIMIT 1"
            ).fetchone()

            starting_cash = float(acc["starting_cash"])
            cash = float(acc["cash"])
            hwm = float(acc["high_water_mark"])

            positions: dict[str, dict[str, float]] = {}
            invested_value = 0.0
            total_cost_basis = 0.0
            for r in pos_rows:
                sym = str(r["ticker"])
                shares = float(r["shares"])
                avg_cost = float(r["avg_cost"])
                price = float(live_prices.get(sym, avg_cost))
                mkt_val = shares * price
                cost_basis = shares * avg_cost
                pnl = mkt_val - cost_basis
                pnl_pct = ((price / avg_cost) - 1.0) * 100.0 if avg_cost > 0 else 0.0
                invested_value += mkt_val
                total_cost_basis += cost_basis
                positions[sym] = {
                    "shares": shares,
                    "avg_cost": avg_cost,
                    "live_price": price,
                    "market_value": mkt_val,
                    "unrealized_pnl": pnl,
                    "unrealized_pnl_pct": pnl_pct,
                    "stop_loss": float(r["stop_loss"]) if r["stop_loss"] is not None else 0.0,
                    "take_profit": float(r["take_profit"]) if r["take_profit"] is not None else 0.0,
                }

            total_equity = cash + invested_value
            if total_equity > hwm:
                hwm = total_equity
                conn.execute("UPDATE account SET high_water_mark = ? WHERE id = 1", (hwm,))

            dd_pct = ((total_equity - hwm) / hwm) * 100.0 if hwm > 0 else 0.0
            prev_eq = float(prev_eq_row["total_equity"]) if prev_eq_row else total_equity
            daily_pnl_pct = ((total_equity / prev_eq) - 1.0) * 100.0 if prev_eq > 0 else 0.0
            unrealized_pnl = invested_value - total_cost_basis
            unrealized_pnl_pct = (unrealized_pnl / total_cost_basis) * 100.0 if total_cost_basis > 0 else 0.0
            total_ret_pct = ((total_equity / starting_cash) - 1.0) * 100.0 if starting_cash > 0 else 0.0

            if record_history:
                now = datetime.now(timezone.utc).isoformat()
                conn.execute(
                    "INSERT INTO equity_history (timestamp, total_equity, cash, invested_value, drawdown_pct) VALUES (?, ?, ?, ?, ?)",
                    (now, total_equity, cash, invested_value, dd_pct),
                )

        return PortfolioSnapshot(
            broker_name="Local Paper Portfolio (SQLite)",
            starting_cash=starting_cash,
            cash=cash,
            invested_value=invested_value,
            total_equity=total_equity,
            unrealized_pnl=unrealized_pnl,
            unrealized_pnl_pct=unrealized_pnl_pct,
            total_return_pct=total_ret_pct,
            daily_pnl_pct=daily_pnl_pct,
            drawdown_pct=dd_pct,
            positions=positions,
        )

    def execute_order(
        self,
        ticker: str,
        side: str,
        notional_dollars: float,
        price: float,
        fee_bps: float = 5.0,
        stop_loss: float | None = None,
        take_profit: float | None = None,
        source: str = "approved",
        rationale: str = "",
    ) -> dict[str, object]:
        """Execute a simulated market buy or sell order and persist to SQLite audit log."""
        sym = ticker.strip().upper()
        side_u = side.strip().upper()
        if side_u not in {"BUY", "SELL"}:
            raise ValueError(f"Unsupported side={side!r}")
        if price <= 0 or notional_dollars <= 0:
            raise ValueError("price and notional_dollars must be positive")

        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            acc = conn.execute("SELECT * FROM account WHERE id = 1").fetchone()
            cash = float(acc["cash"])
            pos = conn.execute("SELECT * FROM positions WHERE ticker = ?", (sym,)).fetchone()

            if side_u == "BUY":
                fee_rate = fee_bps / 10_000.0
                max_affordable = cash / (1.0 + fee_rate)
                exec_notional = min(float(notional_dollars), max_affordable)
                if exec_notional < 1.0:
                    raise ValueError(f"Insufficient paper cash (${cash:,.2f}) to buy {sym}.")
                fee = exec_notional * fee_rate
                shares_bought = exec_notional / price
                new_cash = cash - exec_notional - fee

                if pos is not None:
                    old_shares = float(pos["shares"])
                    old_cost = float(pos["avg_cost"])
                    total_shares = old_shares + shares_bought
                    new_avg = ((old_shares * old_cost) + (shares_bought * price)) / total_shares
                    conn.execute(
                        "UPDATE positions SET shares = ?, avg_cost = ?, stop_loss = ?, take_profit = ?, updated_at = ? WHERE ticker = ?",
                        (total_shares, new_avg, stop_loss, take_profit, now, sym),
                    )
                else:
                    conn.execute(
                        "INSERT INTO positions (ticker, shares, avg_cost, stop_loss, take_profit, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                        (sym, shares_bought, price, stop_loss, take_profit, now),
                    )

                conn.execute("UPDATE account SET cash = ? WHERE id = 1", (new_cash,))
                conn.execute(
                    "INSERT INTO orders (timestamp, ticker, side, shares, price, notional, fee, stop_loss, take_profit, source, rationale) VALUES (?, ?, 'BUY', ?, ?, ?, ?, ?, ?, ?, ?)",
                    (now, sym, shares_bought, price, exec_notional, fee, stop_loss, take_profit, source, rationale),
                )
                return {
                    "ticker": sym,
                    "side": "BUY",
                    "shares": round(shares_bought, 4),
                    "price": round(price, 2),
                    "notional": round(exec_notional, 2),
                    "fee": round(fee, 2),
                }

            # SELL
            if pos is None or float(pos["shares"]) <= 1e-8:
                raise ValueError(f"No open position in {sym} to sell.")
            held_shares = float(pos["shares"])
            held_value = held_shares * price
            exec_notional = min(float(notional_dollars), held_value)
            shares_sold = exec_notional / price
            fee = exec_notional * (fee_bps / 10_000.0)
            new_cash = cash + exec_notional - fee
            rem_shares = held_shares - shares_sold

            if rem_shares <= 1e-6:
                conn.execute("DELETE FROM positions WHERE ticker = ?", (sym,))
            else:
                conn.execute(
                    "UPDATE positions SET shares = ?, updated_at = ? WHERE ticker = ?",
                    (rem_shares, now, sym),
                )

            conn.execute("UPDATE account SET cash = ? WHERE id = 1", (new_cash,))
            conn.execute(
                "INSERT INTO orders (timestamp, ticker, side, shares, price, notional, fee, stop_loss, take_profit, source, rationale) VALUES (?, ?, 'SELL', ?, ?, ?, ?, ?, ?, ?, ?)",
                (now, sym, shares_sold, price, exec_notional, fee, stop_loss, take_profit, source, rationale),
            )
            return {
                "ticker": sym,
                "side": "SELL",
                "shares": round(shares_sold, 4),
                "price": round(price, 2),
                "notional": round(exec_notional, 2),
                "fee": round(fee, 2),
            }

    def check_and_execute_stops(self, live_prices: dict[str, float], fee_bps: float = 5.0) -> list[dict[str, object]]:
        """Trigger automatic paper exits if any open position hit its stop-loss or take-profit price."""
        triggered: list[dict[str, object]] = []
        positions = self.get_positions_raw()
        for sym, pos in positions.items():
            price = live_prices.get(sym)
            if price is None or price <= 0:
                continue
            stop = float(pos.get("stop_loss") or 0.0)
            target = float(pos.get("take_profit") or 0.0)
            notional = pos["shares"] * price

            if stop > 0 and price <= stop:
                res = self.execute_order(
                    sym,
                    "SELL",
                    notional,
                    price,
                    fee_bps=fee_bps,
                    source="stop_loss",
                    rationale=f"Auto stop-loss triggered at ${price:,.2f} (<= stop ${stop:,.2f}).",
                )
                triggered.append(res)
            elif target > 0 and price >= target:
                res = self.execute_order(
                    sym,
                    "SELL",
                    notional,
                    price,
                    fee_bps=fee_bps,
                    source="take_profit",
                    rationale=f"Auto take-profit triggered at ${price:,.2f} (>= target ${target:,.2f}).",
                )
                triggered.append(res)
        return triggered

    def get_order_history(self, limit: int = 100) -> pd.DataFrame:
        with self._connect() as conn:
            df = pd.read_sql_query(
                f"SELECT timestamp, ticker, side, shares, price, notional, fee, stop_loss, take_profit, source, rationale FROM orders ORDER BY id DESC LIMIT {int(limit)}",
                conn,
            )
        return df

    def get_equity_history(self) -> pd.DataFrame:
        with self._connect() as conn:
            df = pd.read_sql_query(
                "SELECT timestamp, total_equity, cash, invested_value, drawdown_pct FROM equity_history ORDER BY id ASC",
                conn,
            )
        return df


class AlpacaPaperBroker:
    """Optional Alpaca Paper Trading REST connector (strictly locked to paper-api.alpaca.markets)."""

    def __init__(self, api_key: str | None = None, secret_key: str | None = None) -> None:
        from src.trading.broker_bridge import load_broker_keys

        keys = load_broker_keys()
        self.api_key = (api_key or keys["alpaca_demo_api_key"] or os.environ.get("ALPACA_API_KEY") or "").strip()
        self.secret_key = (secret_key or keys["alpaca_demo_secret_key"] or os.environ.get("ALPACA_SECRET_KEY") or "").strip()

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.secret_key)

    def _headers(self) -> dict[str, str]:
        return {
            "APCA-API-KEY-ID": self.api_key,
            "APCA-API-SECRET-KEY": self.secret_key,
            "Content-Type": "application/json",
        }

    def get_snapshot(self) -> PortfolioSnapshot:
        if not self.is_configured:
            raise RuntimeError("Set ALPACA_API_KEY and ALPACA_SECRET_KEY in .env to use Alpaca Paper.")
        acc_resp = requests.get(f"{ALPACA_PAPER_BASE_URL}/account", headers=self._headers(), timeout=10)
        acc_resp.raise_for_status()
        acc = acc_resp.json()

        pos_resp = requests.get(f"{ALPACA_PAPER_BASE_URL}/positions", headers=self._headers(), timeout=10)
        pos_resp.raise_for_status()
        pos_list = pos_resp.json()

        equity = float(acc["equity"])
        last_equity = float(acc.get("last_equity") or equity)
        cash = float(acc["cash"])
        invested = max(equity - cash, 0.0)
        daily_pnl_pct = ((equity / last_equity) - 1.0) * 100.0 if last_equity > 0 else 0.0

        positions: dict[str, dict[str, float]] = {}
        unrealized_total = 0.0
        cost_total = 0.0
        for p in pos_list:
            sym = str(p["symbol"]).upper()
            qty = float(p["qty"])
            avg_cost = float(p["avg_entry_price"])
            live_p = float(p["current_price"])
            mkt_v = float(p["market_value"])
            u_pnl = float(p["unrealized_pl"])
            u_pct = float(p["unrealized_plpc"]) * 100.0
            unrealized_total += u_pnl
            cost_total += abs(qty * avg_cost)
            positions[sym] = {
                "shares": qty,
                "avg_cost": avg_cost,
                "live_price": live_p,
                "market_value": mkt_v,
                "unrealized_pnl": u_pnl,
                "unrealized_pnl_pct": u_pct,
                "stop_loss": 0.0,
                "take_profit": 0.0,
            }

        u_pct_total = (unrealized_total / cost_total) * 100.0 if cost_total > 0 else 0.0
        return PortfolioSnapshot(
            broker_name="Alpaca Paper Trading API",
            starting_cash=last_equity,
            cash=cash,
            invested_value=invested,
            total_equity=equity,
            unrealized_pnl=unrealized_total,
            unrealized_pnl_pct=u_pct_total,
            total_return_pct=daily_pnl_pct,
            daily_pnl_pct=daily_pnl_pct,
            drawdown_pct=min(daily_pnl_pct, 0.0),
            positions=positions,
        )

    def submit_market_order(self, ticker: str, side: str, notional_dollars: float) -> dict[str, object]:
        if not self.is_configured:
            raise RuntimeError("Alpaca Paper credentials are not configured.")
        payload = {
            "symbol": ticker.strip().upper(),
            "notional": str(round(float(notional_dollars), 2)),
            "side": side.strip().lower(),
            "type": "market",
            "time_in_force": "day",
        }
        resp = requests.post(
            f"{ALPACA_PAPER_BASE_URL}/orders",
            headers=self._headers(),
            json=payload,
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        return {
            "order_id": data.get("id"),
            "ticker": data.get("symbol"),
            "side": str(data.get("side", side)).upper(),
            "notional": float(notional_dollars),
            "status": data.get("status"),
        }
