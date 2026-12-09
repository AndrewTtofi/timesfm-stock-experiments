from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

DEFAULT_DERIV_DB = Path("data/derivatives_paper.db")


class DerivativesPaperJournal:
    """In-app SQLite paper book for tracking adopted Options & Futures plans."""

    def __init__(self, db_path: str | Path = DEFAULT_DERIV_DB) -> None:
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
                CREATE TABLE IF NOT EXISTS deriv_positions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    opened_at TEXT NOT NULL,
                    closed_at TEXT,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    asset_type TEXT NOT NULL,
                    plan_title TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    legs_summary TEXT NOT NULL,
                    expiration TEXT NOT NULL,
                    contracts REAL NOT NULL,
                    entry_spot REAL NOT NULL,
                    capital_reserved REAL NOT NULL,
                    max_profit REAL,
                    max_loss REAL,
                    stop_level REAL,
                    target_level REAL,
                    exit_spot REAL,
                    realized_pnl REAL,
                    management_rule TEXT NOT NULL
                );
                """
            )

    def open_position(
        self,
        asset_type: str,
        plan_title: str,
        ticker: str,
        strategy: str,
        direction: str,
        legs_summary: str,
        expiration: str,
        contracts: float,
        entry_spot: float,
        capital_reserved: float,
        max_profit: float | None,
        max_loss: float | None,
        stop_level: float | None,
        target_level: float | None,
        management_rule: str,
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO deriv_positions (
                    opened_at, status, asset_type, plan_title, ticker, strategy, direction,
                    legs_summary, expiration, contracts, entry_spot, capital_reserved,
                    max_profit, max_loss, stop_level, target_level, management_rule
                )
                VALUES (?, 'OPEN', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    asset_type,
                    plan_title,
                    ticker.upper(),
                    strategy,
                    direction,
                    legs_summary,
                    expiration,
                    float(contracts),
                    float(entry_spot),
                    float(capital_reserved),
                    None if max_profit is None else float(max_profit),
                    None if max_loss is None else float(max_loss),
                    None if stop_level is None else float(stop_level),
                    None if target_level is None else float(target_level),
                    management_rule,
                ),
            )
            return int(cur.lastrowid)

    def close_position(self, position_id: int, exit_spot: float, realized_pnl: float) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE deriv_positions
                SET status = 'CLOSED', closed_at = ?, exit_spot = ?, realized_pnl = ?
                WHERE id = ?
                """,
                (now, float(exit_spot), float(realized_pnl), int(position_id)),
            )

    def clear_all(self, asset_type: str | None = None) -> None:
        with self._connect() as conn:
            if asset_type:
                conn.execute("DELETE FROM deriv_positions WHERE asset_type = ?", (asset_type,))
            else:
                conn.execute("DELETE FROM deriv_positions")

    def list_positions(self, asset_type: str | None = None, status: str | None = None) -> pd.DataFrame:
        clauses: list[str] = []
        params: list[object] = []
        if asset_type:
            clauses.append("asset_type = ?")
            params.append(asset_type)
        if status:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM deriv_positions {where} ORDER BY id DESC",
                params,
            ).fetchall()
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame([dict(r) for r in rows])
