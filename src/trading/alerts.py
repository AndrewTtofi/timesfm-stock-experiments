from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from app.analytics import asset_links
from src.trading.signals import TradeSuggestion

ALERT_SETTINGS_PATH = Path("data/alert_settings.json")

# Logical Discord channels. Each maps to its own webhook in data/alert_settings.json
# under "channel_webhooks"; any channel without one falls back to discord_webhook_url.
ALERT_CHANNELS: dict[str, str] = {
    "market_alerts": "#market-alerts: Trade Desk signals and kill-switch alerts",
    "autopilot": "#autopilot: cycle reports, auto-trades, exits, new proposals",
    "daily_briefings": "#daily-briefings: morning game plan and end-of-day recap",
    "prediction_ledger": "#prediction-ledger: graded live forecasts",
    "stock_plans": "#stock-etf-plans: Investment Planner stock/ETF plans",
    "options": "#options-desk: options plans",
    "futures": "#futures-desk: futures plans",
    "leaderboard": "#model-leaderboard: experiment sweep rankings",
    "backtests": "#backtest-results: walk-forward experiment runs",
    "portfolio": "#portfolio-benchmarks: Trade Desk portfolio backtests",
    "system_bugs": "#bug-reports: captured runtime bugs & error incidents (falls back to #market-alerts if unmapped)",
    "code_updates": "#code-updates: commits, features, fixes and deploy notes",
    "bug_reports": "#bug-reports: bug reports and repro steps",
    "announcements": "#announcements: major launches, new challenges, and milestones",
}


def _read_raw_settings() -> dict[str, Any]:
    if ALERT_SETTINGS_PATH.exists():
        try:
            raw = json.loads(ALERT_SETTINGS_PATH.read_text(encoding="utf-8-sig"))
            if isinstance(raw, dict):
                return raw
        except Exception:
            pass
    return {}


def load_channel_webhooks() -> dict[str, str]:
    """Per-channel Discord webhooks (channel key -> URL) from data/alert_settings.json."""
    raw = _read_raw_settings().get("channel_webhooks")
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v).strip() for k, v in raw.items() if isinstance(v, str) and v.strip()}


def resolve_webhook(channel: str | None = None) -> str:
    """Webhook for a logical channel, falling back to the default Discord webhook."""
    if channel:
        hook = load_channel_webhooks().get(channel)
        if hook:
            return hook
    return load_alert_settings()["discord_webhook_url"].strip()


def load_alert_settings() -> dict[str, str]:
    """Load saved alert settings (local gitignored JSON, falling back to environment variables)."""
    saved = {str(k): str(v) for k, v in _read_raw_settings().items() if isinstance(v, str)}
    return {
        "discord_webhook_url": saved.get("discord_webhook_url") or os.environ.get("ALERT_WEBHOOK_URL", ""),
        "telegram_bot_token": saved.get("telegram_bot_token") or os.environ.get("TELEGRAM_BOT_TOKEN", ""),
        "telegram_chat_id": saved.get("telegram_chat_id") or os.environ.get("TELEGRAM_CHAT_ID", ""),
    }


def save_alert_settings(
    discord_webhook_url: str = "",
    telegram_bot_token: str = "",
    telegram_chat_id: str = "",
) -> None:
    """Persist webhook/Telegram credentials locally inside gitignored data/alert_settings.json."""
    ALERT_SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = _read_raw_settings()  # keep channel_webhooks and any other keys
    payload.update(
        {
            "discord_webhook_url": discord_webhook_url.strip(),
            "telegram_bot_token": telegram_bot_token.strip(),
            "telegram_chat_id": telegram_chat_id.strip(),
        }
    )
    tmp = ALERT_SETTINGS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, ALERT_SETTINGS_PATH)


def format_suggestions_message(
    suggestions: list[TradeSuggestion],
    equity: float,
    drawdown_pct: float,
    mode_label: str = "Paper Advisory",
) -> str:
    actionable = [s for s in suggestions if s.action != "HOLD"]
    header = (
        f"TimesFM Trade Desk ({mode_label})\n"
        f"Equity: ${equity:,.2f} | Drawdown: {drawdown_pct:.1f}% | Actionable Ideas: {len(actionable)}"
    )
    if not actionable:
        return header + "\nNo actionable trades right now (all tracked assets within target bands)."

    lines = [header, ""]
    for s in actionable[:8]:
        sign = "+" if s.suggested_dollars >= 0 else "-"
        lines.append(
            f"• {s.action} {s.ticker} ({sign}${abs(s.suggested_dollars):,.0f} @ ${s.current_price:,.2f}) | "
            f"Score {s.confluence_score:.0f}/100 | Stop ${s.stop_loss_price:,.2f} | Target ${s.take_profit_price:,.2f} | "
            f"[{s.guardrail_status}] | {s.yahoo_url}"
        )
    return "\n".join(lines)


def fmt_signed_usd(value: float, decimals: int = 2) -> str:
    """Format signed USD cleanly as +$123.45 or -$123.45 (sign before the dollar symbol)."""
    sign = "+" if value >= 0 else "-"
    return f"{sign}${abs(value):,.{decimals}f}"


def format_origin_story(
    start_date: str,
    initial_capital: float,
    current_value: float,
    day_number: int,
    duration_days: int,
    today_pnl_dollars: float | None = None,
    today_pnl_pct: float | None = None,
    benchmark_ticker: str = "SPY",
    alpha_vs_benchmark_pct: float | None = None,
    label: str = "The Story So Far",
) -> str:
    """One plain-English sentence summarizing where we started and where we stand right now."""
    diff = current_value - initial_capital
    ret_pct = (diff / initial_capital * 100.0) if initial_capital > 0 else 0.0
    tot_word = "up" if diff >= 0 else "down"
    bits = [f"**{tot_word} {fmt_signed_usd(diff, 0)} ({ret_pct:+.2f}%)** overall"]
    if today_pnl_dollars is not None and today_pnl_pct is not None:
        t_word = "up" if today_pnl_dollars >= 0 else "down"
        bits.append(f"**{t_word} {fmt_signed_usd(today_pnl_dollars, 0)} ({today_pnl_pct:+.2f}%)** today")
    if alpha_vs_benchmark_pct is not None:
        if alpha_vs_benchmark_pct >= 0:
            bits.append(f"**ahead of {benchmark_ticker} by +{alpha_vs_benchmark_pct:.2f}%**")
        else:
            bits.append(f"**behind {benchmark_ticker} by {alpha_vs_benchmark_pct:.2f}%**")
    return (
        f"📖 **{label} (Day {day_number} of {duration_days}):** "
        f"Started on **{start_date}** with **${initial_capital:,.0f}** → "
        f"now worth **${current_value:,.2f}** (" + " · ".join(bits) + ")."
    )


def format_discord_table(
    headers: list[str],
    rows: list[list[object]],
    alignments: list[str] | None = None,
    max_col_width: int = 38,
    empty_text: str = "(none)",
    max_width: int = 92,
) -> str:
    """Render a crisp, aligned monospaced table inside a Discord code block.

    Defaults to ``max_width=92`` for full-width Discord messages (``content``). Pass
    ``max_width=52`` when placing a table inside a narrow Discord Embed card.
    """
    if not headers:
        return f"```\n{empty_text}\n```"

    def _clean(val: object, limit: int) -> str:
        s = " ".join(str(val if val is not None else "—").split())
        if len(s) > limit:
            return s[: max(limit - 1, 1)] + "…"
        return s

    n_cols = len(headers)
    aligns = list(alignments) if alignments else ["l"] * n_cols
    while len(aligns) < n_cols:
        aligns.append("l")

    hdrs = [_clean(h, max_col_width) for h in headers]
    cleaned_rows: list[list[str]] = []
    for row in rows:
        r_list = list(row)[:n_cols]
        while len(r_list) < n_cols:
            r_list.append("—")
        cleaned_rows.append([_clean(cell, max_col_width) for cell in r_list])

    if not cleaned_rows:
        cleaned_rows = [[empty_text] + [""] * (n_cols - 1)]

    widths = [len(h) for h in hdrs]
    for r in cleaned_rows:
        for i, cell in enumerate(r):
            if len(cell) > widths[i]:
                widths[i] = len(cell)

    gap = 2
    if n_cols > 1 and (sum(widths) + gap * (n_cols - 1)) > max_width:
        gap = 1

    # Shrink widest columns proportionally until guaranteed <= max_width
    while n_cols > 0 and (sum(widths) + gap * max(n_cols - 1, 0)) > max_width:
        widest = max(range(n_cols), key=lambda idx: widths[idx])
        if widths[widest] <= 4:
            break
        widths[widest] -= 1

    hdrs = [_clean(h, widths[i]) for i, h in enumerate(hdrs)]
    cleaned_rows = [[_clean(cell, widths[i]) for i, cell in enumerate(r)] for r in cleaned_rows]

    sep_str = " " * gap

    def _fmt_row(cells: list[str]) -> str:
        parts = []
        for i, cell in enumerate(cells):
            w = widths[i]
            parts.append(cell.rjust(w) if aligns[i] == "r" else cell.ljust(w))
        return sep_str.join(parts).rstrip()

    total_w = min(max_width, sum(widths) + gap * max(n_cols - 1, 0))
    sep = "─" * total_w
    lines = [_fmt_row(hdrs), sep] + [_fmt_row(r) for r in cleaned_rows]
    return "```\n" + "\n".join(lines) + "\n```"


def format_column_guide(columns: list[tuple[str, str]]) -> str:
    """Render a concise plain-English legend explaining every column in a Discord table."""
    if not columns:
        return ""
    items = [f"`{name}` = {desc}" for name, desc in columns]
    return "📖 **Columns:** " + " · ".join(items)


def split_discord_content(content: str, limit: int = 1950) -> list[str]:
    """Split a long full-width Discord message into chunks <= limit without breaking ``` code blocks."""
    text = content.strip()
    if len(text) <= limit:
        return [text]

    chunks: list[str] = []
    cur_lines: list[str] = []
    cur_len = 0
    in_code = False

    def _flush() -> None:
        nonlocal cur_lines, cur_len
        if not cur_lines:
            return
        body = "\n".join(cur_lines).rstrip()
        if in_code:
            body += "\n```"
        chunks.append(body)
        cur_lines = ["```"] if in_code else []
        cur_len = len(cur_lines[0]) if cur_lines else 0

    for line in text.splitlines():
        is_fence = line.strip().startswith("```")
        extra = len(line) + (1 if cur_lines else 0) + (4 if in_code else 0)
        if cur_lines and (cur_len + extra) > limit:
            _flush()
        cur_lines.append(line)
        cur_len += len(line) + (1 if len(cur_lines) > 1 else 0)
        if is_fence:
            in_code = not in_code

    if cur_lines:
        body = "\n".join(cur_lines).rstrip()
        if in_code:
            body += "\n```"
        chunks.append(body)
    return [c for c in chunks if c and c != "```\n```"]


def _trim_embed_text(text: str, limit: int = 1020) -> str:
    """Safely trim text to Discord's embed field (1024) or description (4096) limit without breaking code fences."""
    if len(text) <= limit:
        return text
    cut = text[: max(limit - 8, 10)].rstrip()
    if cut.count("```") % 2 == 1:
        cut += "\n```"
    return cut + "\n…"


def build_discord_suggestions_payload(
    suggestions: list[TradeSuggestion],
    equity: float,
    cash: float,
    drawdown_pct: float,
    mode_label: str = "Paper Advisory",
    fills: list[dict[str, object]] | None = None,
) -> dict[str, Any]:
    """Build a rich, color-coded Discord Webhook embed payload with aligned tables & plain-English column guides."""
    actionable = [s for s in suggestions if s.action != "HOLD"]
    has_sell = any(s.action == "SELL" for s in actionable)
    has_buy = any(s.action in ("BUY", "ADD") for s in actionable)
    has_blocked = any(not s.can_execute for s in actionable)

    if has_blocked or has_sell:
        color = 0xF43F5E  # Red / Alert
    elif has_buy:
        color = 0x10B981  # Emerald / Constructive
    else:
        color = 0x38BDF8  # Cyan / Neutral

    invested = max(equity - cash, 0.0)
    cash_pct = (cash / equity * 100.0) if equity > 0 else 0.0
    snap_tbl = format_discord_table(
        ["Metric", "Value", "Plain English"],
        [
            ["Total Value", f"${equity:,.2f}", "Total account worth right now"],
            ["Safe Cash", f"${cash:,.2f}", f"{cash_pct:.0f}% sitting safely in cash"],
            ["Invested", f"${invested:,.2f}", "Money currently in stocks & ETFs"],
            ["Drawdown", f"{drawdown_pct:+.1f}%", "Drop from account peak (0% = at high)"],
            ["Ideas Now", f"{len(actionable)}", "Actionable buy/sell trades found"],
        ],
        alignments=["l", "r", "l"],
        max_col_width=40,
        max_width=92,
    )
    snap_embed_tbl = format_discord_table(
        ["Metric", "Value", "Note"],
        [
            ["Total Value", f"${equity:,.2f}", "Worth now"],
            ["Safe Cash", f"${cash:,.2f}", f"{cash_pct:.0f}% cash"],
            ["Drawdown", f"{drawdown_pct:+.1f}%", "From peak"],
        ],
        alignments=["l", "r", "l"],
        max_col_width=18,
        max_width=52,
    )
    fields: list[dict[str, Any]] = [
        {
            "name": "💼 Portfolio Snapshot",
            "value": _trim_embed_text(snap_embed_tbl, 1020),
            "inline": False,
        }
    ]

    content_parts: list[str] = [
        f"### 📡 Sentinel AI Market Recommendations · {mode_label}",
        snap_tbl,
    ]

    if not actionable:
        fields.append(
            {
                "name": "📋 Trade Recommendations",
                "value": "All tracked assets are within target volatility-adjusted bands. No trades recommended right now.",
                "inline": False,
            }
        )
        content_parts.append("All tracked assets are within target bands — no trades recommended right now.")
    else:
        act_labels = {"BUY": "OPEN", "ADD": "ADD", "TRIM": "TRIM", "SELL": "CLOSE"}
        rec_rows: list[list[object]] = []
        link_bits: list[str] = []
        for s in actionable[:8]:
            links = asset_links(s.ticker)
            sign = "+" if s.suggested_dollars >= 0 else "-"
            goal_pct = ((s.take_profit_price / s.current_price) - 1.0) * 100.0 if s.current_price > 0 else 0.0
            stop_pct = ((s.stop_loss_price / s.current_price) - 1.0) * 100.0 if s.current_price > 0 else 0.0
            rec_rows.append(
                [
                    act_labels.get(s.action, s.action),
                    s.ticker,
                    f"{sign}${abs(s.suggested_dollars):,.0f}",
                    f"${s.current_price:,.2f}",
                    f"${s.take_profit_price:,.2f} ({goal_pct:+.1f}%)",
                    f"${s.stop_loss_price:,.2f} ({stop_pct:+.1f}%)",
                    f"{s.confluence_score:.0f}/100",
                ]
            )
            link_bits.append(f"[{s.ticker}]({links['yahoo']})")

        rec_tbl = format_discord_table(
            ["Action", "Ticker", "Order $", "Price", "Profit Goal", "Safety Stop", "Score"],
            rec_rows,
            alignments=["l", "l", "r", "r", "r", "r", "r"],
            max_col_width=18,
            max_width=92,
        )
        guide = format_column_guide(
            [
                ("Action", "OPEN (new buy), ADD (buy more), TRIM (sell part), CLOSE (sell all) — ideas until filled"),
                ("Profit Goal", "target sell price & % upside"),
                ("Safety Stop", "auto-sell price & % risk cap"),
                ("Score", "AI conviction /100"),
            ]
        )
        links_line = "🔗 **Charts:** " + " · ".join(link_bits)
        content_parts.extend([rec_tbl, guide])
        fields.append(
            {
                "name": f"🔗 Quick Links ({len(actionable)} Ideas)",
                "value": _trim_embed_text(links_line, 1020),
                "inline": False,
            }
        )

    if fills:
        fill_rows = [
            [
                "OPENED (BUY)" if str(f.get("side", "")).upper() == "BUY" else "CLOSED (SELL)",
                str(f.get("ticker", "")),
                f"${float(f.get('notional', 0)):,.2f}",
                f"${float(f.get('price', 0)):,.2f}",
                f"${float(f.get('fee', 0)):.2f}",
            ]
            for f in fills[:8]
        ]
        fill_tbl = format_discord_table(
            ["Status", "Ticker", "Amount", "Price", "Fee"],
            fill_rows,
            alignments=["l", "l", "r", "r", "r"],
            max_col_width=16,
            max_width=92,
        )
        content_parts.extend(
            [
                "**✅ Paper Orders Executed (Opened / Closed):**",
                fill_tbl,
                format_column_guide([("Status", "OPENED = bought, CLOSED = sold"), ("Amount", "total $ traded"), ("Price", "fill price")]),
            ]
        )
        fields.append(
            {
                "name": "✅ Paper Orders Executed",
                "value": f"{len(fills)} paper order(s) filled — see full-width table above.",
                "inline": False,
            }
        )

    return {
        "username": "Sentinel AI · Trade Desk",
        "content": "\n".join(content_parts),
        "embeds": [
            {
                "title": f"Sentinel AI Market Recommendations · {mode_label}",
                "description": (
                    "Volatility-targeted suggestions powered by **Google TimesFM 2.5** (strictly paper/research — not financial advice)."
                ),
                "color": color,
                "fields": fields[:25],
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "footer": {"text": "Sentinel AI · Local GPU Market Intelligence"},
            }
        ],
    }


def send_discord_test_message(webhook_url: str) -> str:
    """Send a quick rich embed test message to verify a Discord Webhook URL."""
    url = webhook_url.strip()
    if not url:
        raise ValueError("Paste a Discord Webhook URL first.")
    payload = {
        "username": "Sentinel AI · Trade Desk",
        "embeds": [
            {
                "title": "✅ Sentinel AI Discord Alerts Connected!",
                "description": (
                    "Your local **Sentinel AI** container is now connected to this channel. "
                    "Trade recommendations, stop-loss alerts, and scheduled paper digests will post here."
                ),
                "color": 0x10B981,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "footer": {"text": "Sentinel AI · Test Ping"},
            }
        ],
    }
    resp = requests.post(url, json=payload, timeout=10)
    resp.raise_for_status()
    return "Discord test embed delivered!"


def send_alert_message(
    text: str,
    webhook_url: str | None = None,
    telegram_bot_token: str | None = None,
    telegram_chat_id: str | None = None,
    discord_payload: dict[str, Any] | None = None,
    channel: str | None = None,
) -> list[str]:
    """Send alerts to Discord/Slack webhook and/or Telegram.

    ``channel`` picks a logical Discord channel (see ALERT_CHANNELS); an explicit
    ``webhook_url`` wins, and an unmapped channel falls back to the default webhook.
    """
    settings = load_alert_settings()
    statuses: list[str] = []
    hook = (webhook_url or resolve_webhook(channel) or "").strip()
    tg_token = (telegram_bot_token or settings["telegram_bot_token"] or "").strip()
    tg_chat = (telegram_chat_id or settings["telegram_chat_id"] or "").strip()

    if hook:
        if "discord.com" in hook or "discordapp.com" in hook:
            payload = dict(discord_payload) if discord_payload is not None else {"username": "Sentinel AI", "content": text}
            raw_content = str(payload.get("content") or "")
            if len(raw_content) > 1950:
                chunks = split_discord_content(raw_content, limit=1950)
                embeds = payload.get("embeds")
                username = payload.get("username", "Sentinel AI")
                for idx, chunk in enumerate(chunks):
                    part: dict[str, Any] = {"username": username, "content": chunk}
                    if idx == len(chunks) - 1 and embeds:
                        part["embeds"] = embeds
                    resp = requests.post(hook, json=part, timeout=10)
                    resp.raise_for_status()
            else:
                resp = requests.post(hook, json=payload, timeout=10)
                resp.raise_for_status()
        else:
            payload = {"text": text}
            resp = requests.post(hook, json=payload, timeout=10)
            resp.raise_for_status()
        statuses.append("Discord delivered" if ("discord" in hook and discord_payload) else "Webhook delivered")

    if tg_token and tg_chat:
        url = f"https://api.telegram.org/bot{tg_token}/sendMessage"
        resp = requests.post(url, json={"chat_id": tg_chat, "text": text}, timeout=10)
        resp.raise_for_status()
        statuses.append("Telegram delivered")

    if not statuses:
        statuses.append("No Discord webhook or Telegram configured yet (add your Discord Webhook URL in the UI or .env)")
    return statuses


def send_discord_files(
    payload: dict[str, Any],
    files: list[Path] | None = None,
    channel: str | None = None,
    webhook_url: str | None = None,
) -> str:
    """Post an embed payload plus image attachments (max 10) to a channel webhook.

    Reference an attachment inside an embed with ``{"image": {"url": "attachment://name.png"}}``.
    """
    hook = (webhook_url or resolve_webhook(channel) or "").strip()
    if not hook:
        return "No Discord webhook configured"
    paths = [Path(f) for f in (files or []) if Path(f).exists()][:10]
    raw_content = str(payload.get("content") or "")
    if len(raw_content) > 1950:
        chunks = split_discord_content(raw_content, limit=1950)
        username = payload.get("username", "Sentinel AI")
        for chunk in chunks[:-1]:
            r_pre = requests.post(hook, json={"username": username, "content": chunk}, timeout=15)
            r_pre.raise_for_status()
        final_payload = dict(payload)
        final_payload["content"] = chunks[-1]
    else:
        final_payload = payload

    handles = [fp.open("rb") for fp in paths]
    try:
        multipart = {f"files[{i}]": (fp.name, fh, "image/png") for i, (fp, fh) in enumerate(zip(paths, handles))}
        resp = requests.post(hook, data={"payload_json": json.dumps(final_payload)}, files=multipart or None, timeout=60)
        resp.raise_for_status()
    finally:
        for fh in handles:
            fh.close()
    return f"Discord post delivered ({len(paths)} attachment(s))"


def send_code_update(
    title: str,
    summary: str,
    changes: list[tuple[str, str, str]],
    *,
    version: str = "",
    commit_sha: str = "",
    tests_note: str = "",
    channel: str = "code_updates",
    webhook_url: str | None = None,
) -> list[str]:
    """Post a plain-English code release / improvement changelog table to #code-updates."""
    rows = [[area, what, why] for area, what, why in changes]
    tbl = format_discord_table(
        ["Area", "Update", "Plain-English Impact"],
        rows,
        alignments=["l", "l", "l"],
        max_col_width=40,
        max_width=92,
    )
    guide = format_column_guide(
        [
            ("Area", "which part of Sentinel AI was updated"),
            ("Update", "what changed in code"),
            ("Plain-English Impact", "how this helps stability, safety, or accuracy"),
        ]
    )
    meta_bits: list[str] = []
    if version:
        meta_bits.append(f"Release `{version}`")
    if commit_sha:
        meta_bits.append(f"Commit `{commit_sha[:8]}`")
    if tests_note:
        meta_bits.append(tests_note)
    meta_line = (" · ".join(meta_bits) + "\n") if meta_bits else ""
    content = (
        f"### 🚀 Code Update · {title}\n"
        f"{meta_line}"
        f"**Overview:** {summary}\n"
        f"{tbl}\n{guide}"
    )
    return send_alert_message(
        f"Code Update: {title} — {summary}",
        webhook_url=webhook_url,
        channel=channel,
        discord_payload={
            "username": "Sentinel AI · Code Updates",
            "content": content,
        },
    )


def send_bug_fix_update(
    title: str,
    summary: str,
    fixes: list[tuple[str, str, str, str]],
    *,
    commit_sha: str = "",
    tests_note: str = "",
    channel: str = "bug_reports",
    webhook_url: str | None = None,
) -> list[str]:
    """Post a plain-English resolved-bugs report table to #bug-reports."""
    rows = [[sev, area, bug, fix] for sev, area, bug, fix in fixes]
    tbl = format_discord_table(
        ["Priority", "Area", "What Was Broken", "Fix Applied"],
        rows,
        alignments=["l", "l", "l", "l"],
        max_col_width=32,
        max_width=92,
    )
    guide = format_column_guide(
        [
            ("Priority", "HIGH (risk/trading impact) or MED (data/ops reliability)"),
            ("What Was Broken", "the exact bug we spotted"),
            ("Fix Applied", "how it was permanently fixed & verified"),
        ]
    )
    meta_bits: list[str] = []
    if commit_sha:
        meta_bits.append(f"Commit `{commit_sha[:8]}`")
    if tests_note:
        meta_bits.append(tests_note)
    meta_line = (" · ".join(meta_bits) + "\n") if meta_bits else ""
    content = (
        f"### 🛠️ Bug Fix Report · {title}\n"
        f"{meta_line}"
        f"**Summary:** {summary}\n"
        f"{tbl}\n{guide}"
    )
    return send_alert_message(
        f"Bug Fix Report: {title} — {summary}",
        webhook_url=webhook_url,
        channel=channel,
        discord_payload={
            "username": "Sentinel AI · Bug Fixes",
            "content": content,
        },
    )
