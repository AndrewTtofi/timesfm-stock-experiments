from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_AUTOPILOT_CFG = Path("data/autopilot_config.json")
DEFAULT_AUTOPILOT_DB = Path("data/autopilot_state.db")


@dataclass
class AutopilotConfig:
    account_mode: str = "DEMO"  # "DEMO" (Paper / Virtual) | "LIVE" (Real Brokerage Money)
    live_trading_armed: bool = False  # Must explicitly type 'ENABLE LIVE' to arm real orders
    max_live_order_dollars: float = 250.0  # Hard per-order cap for LIVE real-money orders
    max_live_daily_dollars: float = 1_000.0  # Hard daily spend cap for LIVE real-money orders
    mode: str = "CO_PILOT"  # "PAUSED" | "CO_PILOT" | "FULL_AUTO_PAPER"
    kill_switch_active: bool = False
    kill_switch_reason: str = ""
    universe: list[str] | None = None
    horizon_days: int = 20
    # Hard safety circuit breakers
    daily_loss_limit_pct: float = 2.5
    max_drawdown_limit_pct: float = 10.0
    max_position_pct: float = 20.0
    min_cash_reserve_pct: float = 15.0
    target_annual_vol_pct: float = 15.0
    max_risk_per_trade_pct: float = 1.5
    # Autonomous exit & friction rules
    trailing_stop_pct: float = 4.0
    options_take_profit_pct: float = 50.0
    options_stop_loss_pct: float = 45.0
    options_close_dte: int = 21
    fee_bps: float = 5.0
    slippage_bps: float = 8.0
    # Intelligent market shields
    enable_macro_shield: bool = True
    enable_news_shield: bool = True
    enable_drift_guard: bool = True
    # Broker / notifications
    use_alpaca_paper: bool = False
    send_discord_alerts: bool = True
    cycle_interval_minutes: int = 15
    min_hold_hours: float = 12.0  # Anti-whipsaw cooldown before flipping a freshly traded ticker

    def __post_init__(self) -> None:
        if self.universe is None:
            self.universe = ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "GLD", "TLT", "SCHD", "SGOV"]


def load_autopilot_config(path: str | Path = DEFAULT_AUTOPILOT_CFG) -> AutopilotConfig:
    p = Path(path)
    if not p.exists():
        return AutopilotConfig()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        valid_fields = set(AutopilotConfig.__dataclass_fields__.keys())
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return AutopilotConfig(**filtered)
    except Exception:
        return AutopilotConfig()


def save_autopilot_config(cfg: AutopilotConfig, path: str | Path = DEFAULT_AUTOPILOT_CFG) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    os.replace(tmp, p)


class AutopilotStore:
    """SQLite store for Co-Pilot approval queue and permanent Autopilot audit events."""

    def __init__(self, db_path: str | Path = DEFAULT_AUTOPILOT_DB) -> None:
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
                CREATE TABLE IF NOT EXISTS pending_proposals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    ticker TEXT NOT NULL,
                    action TEXT NOT NULL,
                    notional_dollars REAL NOT NULL,
                    price REAL NOT NULL,
                    stop_loss REAL,
                    take_profit REAL,
                    confluence_score REAL,
                    news_status TEXT,
                    eli5_summary TEXT NOT NULL,
                    rationale TEXT NOT NULL,
                    decided_at TEXT
                );
                CREATE TABLE IF NOT EXISTS autopilot_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    category TEXT NOT NULL,
                    message TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS live_order_ledger (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trade_date TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    account_mode TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    side TEXT NOT NULL,
                    notional_dollars REAL NOT NULL,
                    broker_order_id TEXT
                );
                CREATE TABLE IF NOT EXISTS kv_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

    def log_event(self, category: str, message: str, severity: str = "INFO") -> int:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO autopilot_events (timestamp, severity, category, message) VALUES (?, ?, ?, ?)",
                (now, severity.upper(), category, message),
            )
            return int(cur.lastrowid)

    def list_events(self, limit: int = 100) -> pd.DataFrame:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM autopilot_events ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return pd.DataFrame([dict(r) for r in rows]) if rows else pd.DataFrame()

    def queue_proposal(
        self,
        ticker: str,
        action: str,
        notional_dollars: float,
        price: float,
        stop_loss: float | None,
        take_profit: float | None,
        confluence_score: float,
        news_status: str,
        eli5_summary: str,
        rationale: str,
    ) -> int:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        sym = ticker.strip().upper()
        with self._connect() as conn:
            # Replace any stale PENDING proposal for the same ticker+action to avoid duplicates
            conn.execute(
                "UPDATE pending_proposals SET status = 'SUPERSEDED', decided_at = ? WHERE ticker = ? AND action = ? AND status = 'PENDING'",
                (now, sym, action.upper()),
            )
            cur = conn.execute(
                """
                INSERT INTO pending_proposals (
                    created_at, status, ticker, action, notional_dollars, price,
                    stop_loss, take_profit, confluence_score, news_status, eli5_summary, rationale
                )
                VALUES (?, 'PENDING', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    sym,
                    action.upper(),
                    float(notional_dollars),
                    float(price),
                    None if stop_loss is None else float(stop_loss),
                    None if take_profit is None else float(take_profit),
                    float(confluence_score),
                    news_status,
                    eli5_summary,
                    rationale,
                ),
            )
            return int(cur.lastrowid)

    def has_pending_proposal(self, ticker: str, action: str) -> bool:
        """True if a PENDING proposal for this ticker+action is already awaiting a decision."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM pending_proposals WHERE ticker = ? AND action = ? AND status = 'PENDING' LIMIT 1",
                (ticker.strip().upper(), action.upper()),
            ).fetchone()
        return row is not None

    def list_proposals(self, status: str | None = "PENDING") -> pd.DataFrame:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM pending_proposals WHERE status = ? ORDER BY id DESC",
                    (status.upper(),),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM pending_proposals ORDER BY id DESC LIMIT 100").fetchall()
        return pd.DataFrame([dict(r) for r in rows]) if rows else pd.DataFrame()

    def get_proposal(self, prop_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM pending_proposals WHERE id = ?", (int(prop_id),)).fetchone()
        return dict(row) if row else None

    def mark_proposal(self, prop_id: int, status: str) -> None:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        with self._connect() as conn:
            conn.execute(
                "UPDATE pending_proposals SET status = ?, decided_at = ? WHERE id = ?",
                (status.upper(), now, int(prop_id)),
            )

    def cancel_all_pending(self) -> int:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE pending_proposals SET status = 'CANCELLED', decided_at = ? WHERE status = 'PENDING'",
                (now,),
            )
            return int(cur.rowcount)

    def record_broker_execution(
        self,
        account_mode: str,
        ticker: str,
        side: str,
        notional_dollars: float,
        broker_order_id: str = "",
    ) -> int:
        now_dt = datetime.now(timezone.utc)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO live_order_ledger (
                    trade_date, timestamp, account_mode, ticker, side, notional_dollars, broker_order_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_dt.strftime("%Y-%m-%d"),
                    now_dt.strftime("%Y-%m-%d %H:%M:%S UTC"),
                    account_mode.upper(),
                    ticker.strip().upper(),
                    side.upper(),
                    float(notional_dollars),
                    broker_order_id,
                ),
            )
            return int(cur.lastrowid)

    def get_today_live_notional(self) -> float:
        today_s = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(notional_dollars), 0.0) AS total FROM live_order_ledger WHERE trade_date = ? AND account_mode = 'LIVE'",
                (today_s,),
            ).fetchone()
        return float(row["total"]) if row else 0.0

    def get_state(self, key: str, default: str = "") -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM kv_state WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else default

    def set_state(self, key: str, value: str) -> None:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO kv_state (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (key, str(value), now),
            )

    def record_broker_equity_drawdown(self, account_mode: str, equity: float) -> tuple[float, float]:
        """Track persistent high-water mark for a broker account and return (hwm, drawdown_pct <= 0)."""
        eq = float(equity)
        if eq <= 0:
            return 0.0, 0.0
        hwm_key = f"broker_hwm_{account_mode.strip().upper()}"
        prev_raw = self.get_state(hwm_key, "")
        try:
            prev_hwm = float(prev_raw) if prev_raw else 0.0
        except ValueError:
            prev_hwm = 0.0
        hwm = max(prev_hwm, eq)
        if hwm != prev_hwm:
            self.set_state(hwm_key, f"{hwm:.4f}")
        dd_pct = ((eq / hwm) - 1.0) * 100.0 if hwm > 0 else 0.0
        return round(hwm, 2), round(min(dd_pct, 0.0), 2)

    def get_last_trade_timestamp(
        self,
        ticker: str,
        account_mode: str = "DEMO",
        side: str | None = None,
    ) -> datetime | None:
        """Return UTC timestamp of the most recent recorded broker execution for a ticker."""
        sym = ticker.strip().upper()
        mode_u = account_mode.strip().upper()
        with self._connect() as conn:
            if side:
                row = conn.execute(
                    """
                    SELECT timestamp FROM live_order_ledger
                    WHERE ticker = ? AND account_mode = ? AND side = ?
                    ORDER BY id DESC LIMIT 1
                    """,
                    (sym, mode_u, side.strip().upper()),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT timestamp FROM live_order_ledger
                    WHERE ticker = ? AND account_mode = ?
                    ORDER BY id DESC LIMIT 1
                    """,
                    (sym, mode_u),
                ).fetchone()
        if not row:
            return None
        ts_s = str(row["timestamp"] or "").strip()
        for fmt in ("%Y-%m-%d %H:%M:%S UTC", "%Y-%m-%d %H:%M UTC"):
            try:
                return datetime.strptime(ts_s, fmt).replace(tzinfo=timezone.utc)
            except ValueError:
                continue
        try:
            dt = datetime.fromisoformat(ts_s)
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
        except Exception:
            return None
