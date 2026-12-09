from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.loader import fetch_live_ohlcv

DEFAULT_LEDGER_PATH = Path("data/prediction_ledger.db")


class LivePredictionLedger:
    """Permanent forward-only forecast ledger: logs live predictions BEFORE outcomes and grades them later."""

    def __init__(self, db_path: str | Path = DEFAULT_LEDGER_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    origin_date TEXT NOT NULL,
                    horizon_days INTEGER NOT NULL,
                    target_date TEXT NOT NULL,
                    spot_price REAL NOT NULL,
                    pred_mid REAL NOT NULL,
                    pred_lo10 REAL NOT NULL,
                    pred_hi90 REAL NOT NULL,
                    pred_return_pct REAL NOT NULL,
                    source TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    graded_at TEXT,
                    actual_price REAL,
                    actual_return_pct REAL,
                    abs_error_pct REAL,
                    direction_correct INTEGER,
                    inside_80_band INTEGER
                )
                """
            )

    def log_prediction(
        self,
        ticker: str,
        origin_date: str | pd.Timestamp,
        horizon_days: int,
        spot_price: float,
        pred_mid: float,
        pred_lo10: float,
        pred_hi90: float,
        source: str = "ui",
    ) -> int:
        sym = ticker.strip().upper()
        orig_ts = pd.Timestamp(origin_date)
        target_ts = orig_ts + pd.offsets.BDay(int(horizon_days))
        pred_ret_pct = ((pred_mid / spot_price) - 1.0) * 100.0 if spot_price > 0 else 0.0
        now = datetime.now(timezone.utc).isoformat()

        with self._connect() as conn:
            # Avoid duplicate entries for the exact same (ticker, origin_date, horizon_days)
            dup = conn.execute(
                "SELECT id FROM predictions WHERE ticker = ? AND origin_date = ? AND horizon_days = ?",
                (sym, str(orig_ts.date()), int(horizon_days)),
            ).fetchone()
            if dup is not None:
                return int(dup["id"])

            cur = conn.execute(
                """
                INSERT INTO predictions (
                    created_at, ticker, origin_date, horizon_days, target_date,
                    spot_price, pred_mid, pred_lo10, pred_hi90, pred_return_pct, source, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING')
                """,
                (
                    now,
                    sym,
                    str(orig_ts.date()),
                    int(horizon_days),
                    str(target_ts.date()),
                    float(spot_price),
                    float(pred_mid),
                    float(pred_lo10),
                    float(pred_hi90),
                    float(pred_ret_pct),
                    source,
                ),
            )
            return int(cur.lastrowid)

    def grade_due_predictions(self, price_fetcher=None) -> int:
        """Grade all PENDING predictions whose target_date has passed using actual realized prices."""
        today_str = str(datetime.now(timezone.utc).date())
        with self._connect() as conn:
            due = conn.execute(
                "SELECT * FROM predictions WHERE status = 'PENDING' AND target_date <= ?",
                (today_str,),
            ).fetchall()

        if not due:
            return 0

        tickers = sorted({str(r["ticker"]) for r in due})
        price_series: dict[str, pd.Series] = {}
        for sym in tickers:
            try:
                if price_fetcher is not None:
                    price_series[sym] = price_fetcher(sym)
                else:
                    df = fetch_live_ohlcv(sym, interval="1d", period="1y", auto_adjust=True)
                    price_series[sym] = df["close"].astype(float)
            except Exception:
                continue

        graded_count = 0
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            for r in due:
                sym = str(r["ticker"])
                s = price_series.get(sym)
                if s is None or s.empty:
                    continue
                target_ts = pd.Timestamp(r["target_date"])
                # Find the first trading day on or after target_date
                eligible = s[s.index >= target_ts]
                if eligible.empty:
                    continue
                actual_p = float(eligible.iloc[0])
                spot_p = float(r["spot_price"])
                pred_mid = float(r["pred_mid"])
                pred_lo10 = float(r["pred_lo10"])
                pred_hi90 = float(r["pred_hi90"])

                actual_ret_pct = ((actual_p / spot_p) - 1.0) * 100.0 if spot_p > 0 else 0.0
                pred_ret_pct = float(r["pred_return_pct"])
                abs_err_pct = abs((actual_p - pred_mid) / max(actual_p, 1e-9)) * 100.0
                dir_ok = 1 if (np.sign(pred_ret_pct) == np.sign(actual_ret_pct) and actual_ret_pct != 0.0) else 0
                in_80 = 1 if (pred_lo10 <= actual_p <= pred_hi90) else 0

                conn.execute(
                    """
                    UPDATE predictions
                    SET status = 'GRADED',
                        graded_at = ?,
                        actual_price = ?,
                        actual_return_pct = ?,
                        abs_error_pct = ?,
                        direction_correct = ?,
                        inside_80_band = ?
                    WHERE id = ?
                    """,
                    (now, actual_p, actual_ret_pct, abs_err_pct, dir_ok, in_80, int(r["id"])),
                )
                graded_count += 1
        return graded_count

    def get_all(self, limit: int = 200) -> pd.DataFrame:
        with self._connect() as conn:
            df = pd.read_sql_query(
                f"""
                SELECT id, origin_date, target_date, ticker, horizon_days, spot_price,
                       pred_mid, pred_lo10, pred_hi90, pred_return_pct,
                       status, actual_price, actual_return_pct, abs_error_pct,
                       direction_correct, inside_80_band, source
                FROM predictions
                ORDER BY id DESC
                LIMIT {int(limit)}
                """,
                conn,
            )
        return df

    def get_scorecard(self) -> dict[str, object]:
        df = self.get_all(limit=10_000)
        total = len(df)
        if total == 0:
            return {
                "total": 0,
                "graded": 0,
                "pending": 0,
                "hit_rate_pct": None,
                "band_80_pct": None,
                "mean_abs_err_pct": None,
            }
        graded = df[df["status"] == "GRADED"]
        n_graded = len(graded)
        return {
            "total": total,
            "graded": n_graded,
            "pending": total - n_graded,
            "hit_rate_pct": round(float(graded["direction_correct"].mean() * 100.0), 1) if n_graded > 0 else None,
            "band_80_pct": round(float(graded["inside_80_band"].mean() * 100.0), 1) if n_graded > 0 else None,
            "mean_abs_err_pct": round(float(graded["abs_error_pct"].mean()), 2) if n_graded > 0 else None,
        }
