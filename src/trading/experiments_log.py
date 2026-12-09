from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_EXPERIMENTS_DB = Path("data/experiments_history.db")


class ExperimentsLog:
    """Persistent SQLite log of every interactive experiment run in the app."""

    def __init__(self, db_path: str | Path = DEFAULT_EXPERIMENTS_DB) -> None:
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
                CREATE TABLE IF NOT EXISTS experiments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    exp_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    budget REAL,
                    risk_profile TEXT,
                    horizon TEXT,
                    tickers TEXT,
                    headline TEXT NOT NULL,
                    key_metric TEXT,
                    inputs_json TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT ''
                );
                """
            )

    def log_experiment(
        self,
        exp_type: str,
        title: str,
        headline: str,
        inputs: dict[str, Any],
        details: dict[str, Any] | list[Any],
        budget: float | None = None,
        risk_profile: str = "",
        horizon: str = "",
        tickers: list[str] | None = None,
        key_metric: str = "",
        notes: str = "",
    ) -> int:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        tickers_str = ", ".join(dict.fromkeys(t.strip().upper() for t in (tickers or []) if t and t.strip()))
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO experiments (
                    created_at, exp_type, title, budget, risk_profile, horizon,
                    tickers, headline, key_metric, inputs_json, details_json, notes
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    exp_type,
                    title,
                    None if budget is None else float(budget),
                    risk_profile,
                    horizon,
                    tickers_str,
                    headline,
                    key_metric,
                    json.dumps(inputs, default=str),
                    json.dumps(details, default=str),
                    notes,
                ),
            )
            return int(cur.lastrowid)

    def list_experiments(self, exp_type: str | None = None, search: str = "") -> pd.DataFrame:
        clauses: list[str] = []
        params: list[object] = []
        if exp_type and exp_type != "All":
            clauses.append("exp_type = ?")
            params.append(exp_type)
        if search.strip():
            q = f"%{search.strip()}%"
            clauses.append("(title LIKE ? OR tickers LIKE ? OR headline LIKE ? OR notes LIKE ?)")
            params.extend([q, q, q, q])
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM experiments {where} ORDER BY id DESC",
                params,
            ).fetchall()
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame([dict(r) for r in rows])

    def get_experiment(self, exp_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM experiments WHERE id = ?", (int(exp_id),)).fetchone()
        if row is None:
            return None
        d = dict(row)
        try:
            d["inputs"] = json.loads(d["inputs_json"])
        except Exception:
            d["inputs"] = {}
        try:
            d["details"] = json.loads(d["details_json"])
        except Exception:
            d["details"] = {}
        return d

    def update_note(self, exp_id: int, notes: str) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE experiments SET notes = ? WHERE id = ?", (notes, int(exp_id)))

    def delete_experiment(self, exp_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM experiments WHERE id = ?", (int(exp_id),))

    def clear_all(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM experiments")
