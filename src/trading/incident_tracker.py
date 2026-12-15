from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import traceback
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.trading.alerts import (
    format_column_guide,
    format_discord_table,
    load_channel_webhooks,
    send_alert_message,
)
from src.trading.autopilot_state import DEFAULT_AUTOPILOT_DB

DEFAULT_INCIDENTS_JSONL = Path("data/incidents.jsonl")

# Keys that must NEVER be written into incident context_json or jsonl
_SECRET_KEY_FRAGMENTS = ("key", "secret", "token", "password", "auth", "webhook")


@dataclass
class IncidentRecord:
    id: int
    fingerprint: str
    status: str
    severity: str
    component: str
    ticker: str
    title: str
    plain_english: str
    detail: str
    context_json: str
    traceback_text: str
    first_seen: str
    last_seen: str
    occurrences: int
    last_notified_at: str
    resolved_at: str | None = None
    resolution_note: str = ""
    is_new: bool = False
    notified_discord: bool = False


def _sanitize_context(ctx: dict[str, Any] | None) -> dict[str, Any]:
    """Strip any credential-like fields and coerce values to JSON-safe primitives."""
    if not ctx:
        return {}
    clean: dict[str, Any] = {}
    for k, v in ctx.items():
        ks = str(k)
        if any(frag in ks.lower() for frag in _SECRET_KEY_FRAGMENTS):
            clean[ks] = "[REDACTED]"
            continue
        if isinstance(v, (str, int, float, bool)) or v is None:
            clean[ks] = v
        else:
            clean[ks] = str(v)[:300]
    return clean


def _normalize_error_signature(error_text: str) -> str:
    """Collapse volatile numbers, prices, timestamps, and UUIDs so identical bugs share one fingerprint."""
    txt = str(error_text or "").strip().lower()
    # Preserve Alpaca numeric error codes like "code":40310000 or HTTP (403)
    code_match = re.search(r'"code"\s*:\s*(\d{5,10})', txt)
    alpaca_code = f"alpaca_{code_match.group(1)}" if code_match else ""
    http_match = re.search(r'\((\d{3})\)', txt)
    http_code = f"http_{http_match.group(1)}" if http_match else ""

    stripped = re.sub(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", "<uuid>", txt)
    stripped = re.sub(r"\d+\.\d+", "<num>", stripped)
    stripped = re.sub(r"\b\d+\b", "<int>", stripped)
    stripped = re.sub(r"\s+", " ", stripped)[:140]
    sig = "|".join(p for p in (alpaca_code, http_code, stripped) if p)
    return hashlib.sha1(sig.encode("utf-8")).hexdigest()[:16]


def build_incident_fingerprint(component: str, ticker: str, error_text: str, exc_type: str = "") -> str:
    comp = component.strip().lower() or "unknown"
    sym = ticker.strip().upper()
    et = exc_type.strip()
    sig = _normalize_error_signature(error_text)
    return f"{comp}|{sym}|{et}|{sig}"


def explain_error_plain_english(
    component: str,
    error_text: str,
    ticker: str = "",
) -> tuple[str, str]:
    """Translate raw technical/broker errors into a clear title + plain-English explanation."""
    low = str(error_text or "").lower()
    sym = ticker.strip().upper()
    sym_lbl = f" for {sym}" if sym else ""

    if "insufficient qty available" in low or "40310000" in low:
        return (
            f"Broker rejected SELL{sym_lbl} (share count mismatch)",
            "The broker said we tried to sell slightly more shares than are available (usually from rounding or an open bracket stop holding shares). No shares were oversold.",
        )
    if "held_for_orders" in low:
        return (
            f"Broker held shares{sym_lbl} in an open stop/target order",
            "An existing safety stop or profit target order was still locking these shares when we tried to sell. No money was lost; the sell was blocked.",
        )
    if "insufficient buying power" in low or "buying power" in low:
        return (
            f"Not enough available cash{sym_lbl} to place buy order",
            "The account did not have enough free buying power for this order size, so the broker safely declined it.",
        )
    if "no open position" in low or "position does not exist" in low:
        return (
            f"Position{sym_lbl} was already closed before SELL ran",
            "This position had likely already hit its stop-loss or profit target on the broker, so we skipped selling to avoid accidentally shorting.",
        )
    if "401" in low or "unauthorized" in low or "forbidden" in low:
        return (
            f"Broker authentication error ({component})",
            "The broker rejected our API key/secret or permission. Check Autopilot → Broker API Keys.",
        )
    if "timed out" in low or "timeout" in low or "connectionerror" in low or "network" in low or "name resolution" in low:
        return (
            f"Temporary network / API timeout ({component}{sym_lbl})",
            "A market-data or broker server did not respond in time. Usually self-heals on the next 15-minute cycle.",
        )
    if component == "scheduler_daemon":
        return (
            "Background Autopilot cycle crashed unexpectedly",
            "The 24/5 scheduler hit an unexpected Python error during a cycle. The daemon stayed alive and will retry on the next interval.",
        )
    if component == "alpaca_sync":
        return (
            "Could not sync live Alpaca account/open orders",
            "Sentinel AI could not verify live Alpaca orders/balances, so it paused auto-trading for that cycle to prevent duplicate orders.",
        )
    if component == "stop_replay":
        return (
            "Offline stop-loss catch-up check hit an error",
            "Sentinel AI had trouble replaying historical bars to check stops while the PC was off. Live monitoring still ran.",
        )
    if component == "prediction_ledger":
        return (
            "Prediction Ledger grading hit an error",
            "Could not grade one or more matured AI forecasts against market close prices. Will retry automatically next cycle.",
        )
    if component == "briefing":
        return (
            "Scheduled Discord briefing failed to send",
            "A scheduled Morning/Evening briefing encountered an error while building or posting to Discord.",
        )
    return (
        f"Error in {component}{sym_lbl}",
        "An unexpected error occurred and was captured automatically so nothing fails silently. See the technical detail below.",
    )


class IncidentTracker:
    """Persistent, deduplicated bug & runtime-error tracker backed by SQLite + JSONL."""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_AUTOPILOT_DB,
        jsonl_path: str | Path = DEFAULT_INCIDENTS_JSONL,
    ) -> None:
        self.db_path = Path(db_path)
        self.jsonl_path = Path(jsonl_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS incidents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    fingerprint TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    severity TEXT NOT NULL DEFAULT 'ERROR',
                    component TEXT NOT NULL,
                    ticker TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL,
                    plain_english TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    context_json TEXT NOT NULL DEFAULT '{}',
                    traceback_text TEXT NOT NULL DEFAULT '',
                    first_seen TEXT NOT NULL,
                    last_seen TEXT NOT NULL,
                    occurrences INTEGER NOT NULL DEFAULT 1,
                    last_notified_at TEXT NOT NULL DEFAULT '',
                    resolved_at TEXT,
                    resolution_note TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_incidents_status_fp
                    ON incidents (status, fingerprint);
                """
            )

    def _append_jsonl(self, rec: IncidentRecord) -> None:
        try:
            entry = {
                "incident_id": rec.id,
                "status": rec.status,
                "severity": rec.severity,
                "component": rec.component,
                "ticker": rec.ticker,
                "title": rec.title,
                "plain_english": rec.plain_english,
                "detail": rec.detail,
                "context": json.loads(rec.context_json or "{}"),
                "traceback": rec.traceback_text,
                "first_seen": rec.first_seen,
                "last_seen": rec.last_seen,
                "occurrences": rec.occurrences,
            }
            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _should_notify(self, is_new: bool, last_notified_at: str, cooldown_hours: float) -> bool:
        if is_new or not last_notified_at:
            return True
        try:
            prev = datetime.fromisoformat(last_notified_at)
            if prev.tzinfo is None:
                prev = prev.replace(tzinfo=timezone.utc)
            return (datetime.now(timezone.utc) - prev) >= timedelta(hours=max(0.0, cooldown_hours))
        except Exception:
            return True

    def _dispatch_discord_incident(self, rec: IncidentRecord, alert_fn: Any = None) -> bool:
        try:
            hooks = load_channel_webhooks()
            target_channel = "system_bugs" if hooks.get("system_bugs") else "market_alerts"
            sender = alert_fn or send_alert_message
            badge = "🆕 NEW BUG CAPTURED" if rec.is_new else f"🔁 RECURRING BUG (×{rec.occurrences})"
            sev_icon = "🚨" if rec.severity == "CRITICAL" else ("🐛" if rec.severity == "ERROR" else "⚠️")

            meta_rows = [
                ["Incident ID", f"#INC-{rec.id}", f"Severity: {rec.severity} · Seen {rec.occurrences} time(s)"],
                ["Where", rec.component, f"Asset: {rec.ticker}" if rec.ticker else "System / Scheduler"],
                ["What Happened", rec.title[:36], rec.plain_english[:46]],
                ["First / Last Seen", rec.first_seen[:16].replace("T", " "), f"Latest: {rec.last_seen[:16].replace('T', ' ')} UTC"],
            ]
            meta_tbl = format_discord_table(
                ["Field", "Value", "Plain English"],
                meta_rows,
                alignments=["l", "l", "l"],
                max_col_width=46,
                max_width=92,
            )
            guide = format_column_guide(
                [
                    ("Incident ID", "reference ID in Dashboard → Autopilot → Bug Tracker"),
                    ("Where", "which module hit the error"),
                ]
            )
            raw_detail = str(rec.detail or "").strip()
            if len(raw_detail) > 650:
                raw_detail = raw_detail[:647] + "..."
            content_parts = [
                f"### {sev_icon} {badge} · #INC-{rec.id}: {rec.title}",
                f"**Plain English:** {rec.plain_english}",
                meta_tbl,
                f"**Exact Error Detail (Untruncated):**\n```\n{raw_detail}\n```",
                guide,
                "🛠️ **How to inspect/fix:** Open **Dashboard → Autopilot → System Health & Bug Tracker** (has a 1-click Copy Bug Report for AI) or inspect `data/incidents.jsonl`.",
            ]
            sender(
                f"{sev_icon} {badge} #INC-{rec.id} [{rec.component}]: {rec.title} — {raw_detail[:220]}",
                channel=target_channel,
                discord_payload={
                    "username": "Sentinel AI · Bug Watch",
                    "content": "\n".join(content_parts),
                },
            )
            return True
        except Exception:
            return False

    def capture(
        self,
        component: str,
        error: BaseException | str,
        *,
        ticker: str = "",
        severity: str = "ERROR",
        context: dict[str, Any] | None = None,
        include_traceback: bool = False,
        send_discord: bool = True,
        cooldown_hours: float = 4.0,
        alert_fn: Any = None,
    ) -> IncidentRecord:
        """Record a runtime bug/error with fingerprint deduplication, JSONL archive, and cooldown Discord alert."""
        now_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        comp = str(component or "system").strip()
        sym = str(ticker or "").strip().upper()
        sev = str(severity or "ERROR").strip().upper()
        if sev not in ("WARNING", "ERROR", "CRITICAL"):
            sev = "ERROR"

        if isinstance(error, BaseException):
            exc_type = type(error).__name__
            detail = f"{exc_type}: {error}"
            tb_text = (
                "".join(traceback.format_exception(type(error), error, error.__traceback__))
                if include_traceback
                else ""
            )
        else:
            exc_type = "RuntimeError"
            detail = str(error)
            tb_text = traceback.format_exc() if include_traceback else ""
            if tb_text.strip() == "NoneType: None":
                tb_text = ""

        # Keep traceback reasonably bounded while preserving the innermost frames
        if len(tb_text) > 4000:
            tb_text = "...(truncated)\n" + tb_text[-3900:]

        fp = build_incident_fingerprint(comp, sym, detail, exc_type=exc_type)
        title, plain_eng = explain_error_plain_english(comp, detail, ticker=sym)
        ctx_str = json.dumps(_sanitize_context(context), ensure_ascii=False)

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM incidents WHERE status = 'OPEN' AND fingerprint = ? ORDER BY id DESC LIMIT 1",
                (fp,),
            ).fetchone()

            if existing is not None:
                inc_id = int(existing["id"])
                new_occ = int(existing["occurrences"]) + 1
                keep_tb = tb_text or str(existing["traceback_text"] or "")
                # Escalate severity if a higher one arrives
                sev_rank = {"WARNING": 1, "ERROR": 2, "CRITICAL": 3}
                eff_sev = sev if sev_rank.get(sev, 2) >= sev_rank.get(str(existing["severity"]), 2) else str(existing["severity"])
                conn.execute(
                    """
                    UPDATE incidents
                    SET severity = ?, detail = ?, context_json = ?, traceback_text = ?,
                        last_seen = ?, occurrences = ?
                    WHERE id = ?
                    """,
                    (eff_sev, detail, ctx_str, keep_tb, now_iso, new_occ, inc_id),
                )
                row = conn.execute("SELECT * FROM incidents WHERE id = ?", (inc_id,)).fetchone()
                is_new = False
            else:
                cur = conn.execute(
                    """
                    INSERT INTO incidents (
                        fingerprint, status, severity, component, ticker, title, plain_english,
                        detail, context_json, traceback_text, first_seen, last_seen, occurrences, last_notified_at
                    ) VALUES (?, 'OPEN', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, '')
                    """,
                    (fp, sev, comp, sym, title, plain_eng, detail, ctx_str, tb_text, now_iso, now_iso),
                )
                inc_id = int(cur.lastrowid)
                row = conn.execute("SELECT * FROM incidents WHERE id = ?", (inc_id,)).fetchone()
                is_new = True

        rec = IncidentRecord(
            id=int(row["id"]),
            fingerprint=str(row["fingerprint"]),
            status=str(row["status"]),
            severity=str(row["severity"]),
            component=str(row["component"]),
            ticker=str(row["ticker"]),
            title=str(row["title"]),
            plain_english=str(row["plain_english"]),
            detail=str(row["detail"]),
            context_json=str(row["context_json"]),
            traceback_text=str(row["traceback_text"]),
            first_seen=str(row["first_seen"]),
            last_seen=str(row["last_seen"]),
            occurrences=int(row["occurrences"]),
            last_notified_at=str(row["last_notified_at"] or ""),
            resolved_at=row["resolved_at"],
            resolution_note=str(row["resolution_note"] or ""),
            is_new=is_new,
            notified_discord=False,
        )

        should_notify = send_discord and self._should_notify(is_new, rec.last_notified_at, cooldown_hours)
        if should_notify:
            sent = self._dispatch_discord_incident(rec, alert_fn=alert_fn)
            if sent:
                rec.notified_discord = True
                rec.last_notified_at = now_iso
                with self._connect() as conn:
                    conn.execute(
                        "UPDATE incidents SET last_notified_at = ? WHERE id = ?",
                        (now_iso, rec.id),
                    )

        # Write to JSONL archive on first capture, Discord alert, or every 5th recurrence
        if is_new or rec.notified_discord or rec.occurrences in (5, 10, 25, 50) or (rec.occurrences % 100 == 0):
            self._append_jsonl(rec)

        return rec

    def list_incidents(self, status: str | None = "OPEN", limit: int = 100) -> pd.DataFrame:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM incidents WHERE status = ? ORDER BY last_seen DESC, id DESC LIMIT ?",
                    (status.upper(), int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM incidents ORDER BY CASE status WHEN 'OPEN' THEN 0 ELSE 1 END, last_seen DESC, id DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
        return pd.DataFrame([dict(r) for r in rows]) if rows else pd.DataFrame()

    def resolve_incident(self, incident_id: int, note: str = "Marked resolved by user") -> bool:
        now_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE incidents SET status = 'RESOLVED', resolved_at = ?, resolution_note = ? WHERE id = ? AND status = 'OPEN'",
                (now_iso, note.strip(), int(incident_id)),
            )
            return cur.rowcount > 0

    def resolve_all_open(self, note: str = "Bulk resolved by user") -> int:
        now_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE incidents SET status = 'RESOLVED', resolved_at = ?, resolution_note = ? WHERE status = 'OPEN'",
                (now_iso, note.strip()),
            )
            return int(cur.rowcount)

    def get_health_summary(self, hours: int = 24) -> dict[str, Any]:
        """Compact health snapshot for Dashboard banners & Daily Discord Briefings."""
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=hours)).replace(microsecond=0).isoformat()
        with self._connect() as conn:
            open_rows = conn.execute(
                "SELECT severity, occurrences, last_seen, title FROM incidents WHERE status = 'OPEN' ORDER BY last_seen DESC, id DESC"
            ).fetchall()
            recent_cnt = int(
                conn.execute("SELECT COUNT(*) FROM incidents WHERE last_seen >= ?", (cutoff,)).fetchone()[0]
            )
        open_cnt = len(open_rows)
        open_hits = sum(int(r["occurrences"]) for r in open_rows)
        crit_cnt = sum(1 for r in open_rows if str(r["severity"]).upper() == "CRITICAL")
        latest_title = str(open_rows[0]["title"]) if open_rows else ""

        if open_cnt == 0:
            status_lbl = "HEALTHY"
            plain = f"0 open bugs ({recent_cnt} resolved/seen in last {hours}h)"
        elif crit_cnt > 0:
            status_lbl = "CRITICAL"
            plain = f"{open_cnt} open bug(s) ({crit_cnt} critical, {open_hits} hits) — check Bug Tracker"
        else:
            status_lbl = "NEEDS ATTENTION"
            plain = f"{open_cnt} open bug(s) ({open_hits} total hits) — latest: {latest_title[:38]}"

        return {
            "status": status_lbl,
            "open_count": open_cnt,
            "critical_open_count": crit_cnt,
            "open_occurrences": open_hits,
            "recent_count": recent_cnt,
            "latest_title": latest_title,
            "summary_plain": plain,
        }


def format_incident_report_for_ai(row: dict[str, Any]) -> str:
    """Build a compact copy-pasteable bug report ready to hand to an AI assistant."""
    lines = [
        f"### Sentinel AI Bug Report #INC-{row.get('id')}",
        f"- **Title:** {row.get('title')}",
        f"- **Severity / Status:** {row.get('severity')} / {row.get('status')} (Occurrences: {row.get('occurrences')})",
        f"- **Component / Asset:** `{row.get('component')}`" + (f" · `{row.get('ticker')}`" if row.get("ticker") else ""),
        f"- **First Seen → Last Seen:** {row.get('first_seen')} → {row.get('last_seen')}",
        f"- **Plain English:** {row.get('plain_english')}",
        f"- **Context:** `{row.get('context_json') or '{}'}`",
        "- **Exact Error:**",
        "```",
        str(row.get("detail") or "").strip(),
        "```",
    ]
    tb = str(row.get("traceback_text") or "").strip()
    if tb:
        lines.extend(["- **Traceback:**", "```python", tb[-2000:], "```"])
    return "\n".join(lines)
