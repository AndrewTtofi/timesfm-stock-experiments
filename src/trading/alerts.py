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
    ALERT_SETTINGS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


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


def build_discord_suggestions_payload(
    suggestions: list[TradeSuggestion],
    equity: float,
    cash: float,
    drawdown_pct: float,
    mode_label: str = "Paper Advisory",
    fills: list[dict[str, object]] | None = None,
) -> dict[str, Any]:
    """Build a rich, color-coded Discord Webhook embed payload with clickable links & risk guardrails."""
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

    fields: list[dict[str, Any]] = [
        {
            "name": "Portfolio Snapshot",
            "value": (
                f"**Equity:** `${equity:,.2f}` · **Cash:** `${cash:,.2f}` · "
                f"**Drawdown:** `{drawdown_pct:.1f}%` · **Actionable:** `{len(actionable)}`"
            ),
            "inline": False,
        }
    ]

    if not actionable:
        fields.append(
            {
                "name": "Status",
                "value": "All tracked assets are within target volatility-adjusted bands. No trades recommended right now.",
                "inline": False,
            }
        )
    else:
        emoji_map = {"BUY": "🟢", "ADD": "🔵", "TRIM": "🟠", "SELL": "🔴"}
        for s in actionable[:10]:
            links = asset_links(s.ticker)
            sign = "+" if s.suggested_dollars >= 0 else "-"
            icon = emoji_map.get(s.action, "⚪")
            earn_line = f"\n⚠️ **{s.earnings_warning}**" if s.earnings_warning != "None" else ""
            val = (
                f"**Order:** `{sign}${abs(s.suggested_dollars):,.0f}` ({abs(s.suggested_shares):.3f} sh @ `${s.current_price:,.2f}`)\n"
                f"**Score:** `{s.confluence_score:.0f}/100` · **Trend:** {s.trend} · **Projected:** `{s.projected_move_pct:+.2f}%`\n"
                f"**Stop-Loss:** `${s.stop_loss_price:,.2f}` · **Target:** `${s.take_profit_price:,.2f}` · **Guardrail:** `{s.guardrail_status}`"
                f"{earn_line}\n"
                f"*{s.what_it_is[:130]}*\n"
                f"[Yahoo Finance]({links['yahoo']}) · [Google Finance]({links['google']}) · [TradingView]({links['tradingview']})"
            )
            fields.append(
                {
                    "name": f"{icon} {s.action} {s.ticker} ({s.name})",
                    "value": val[:1020],
                    "inline": False,
                }
            )

    if fills:
        fill_lines = [
            f"• **{f.get('side')} {f.get('ticker')}** — `${float(f.get('notional', 0)):,.2f}` @ `${float(f.get('price', 0)):,.2f}` (fee `${float(f.get('fee', 0)):.2f}`)"
            for f in fills[:8]
        ]
        fields.append(
            {
                "name": "✅ Paper Orders Executed",
                "value": "\n".join(fill_lines)[:1020],
                "inline": False,
            }
        )

    return {
        "username": "Sentinel AI · Trade Desk",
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
                    "Your local **Sentinel AI** container on your RTX 5080 is now connected to this channel. "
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
            payload = discord_payload if discord_payload is not None else {"username": "Sentinel AI", "content": text}
        else:
            payload = {"text": text}
        resp = requests.post(hook, json=payload, timeout=10)
        resp.raise_for_status()
        statuses.append("Discord embed delivered" if ("discord" in hook and discord_payload) else "Webhook delivered")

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
    handles = [fp.open("rb") for fp in paths]
    try:
        multipart = {f"files[{i}]": (fp.name, fh, "image/png") for i, (fp, fh) in enumerate(zip(paths, handles))}
        resp = requests.post(hook, data={"payload_json": json.dumps(payload)}, files=multipart or None, timeout=60)
        resp.raise_for_status()
    finally:
        for fh in handles:
            fh.close()
    return f"Discord post delivered ({len(paths)} attachment(s))"
