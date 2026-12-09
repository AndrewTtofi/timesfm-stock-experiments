from __future__ import annotations

import os

import requests

from src.trading.signals import TradeSuggestion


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
            f"[{s.guardrail_status}]"
        )
    return "\n".join(lines)


def send_alert_message(
    text: str,
    webhook_url: str | None = None,
    telegram_bot_token: str | None = None,
    telegram_chat_id: str | None = None,
) -> list[str]:
    """Send trade suggestion alerts to configured Discord/Slack webhook and/or Telegram bot."""
    statuses: list[str] = []
    hook = (webhook_url or os.environ.get("ALERT_WEBHOOK_URL") or "").strip()
    tg_token = (telegram_bot_token or os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
    tg_chat = (telegram_chat_id or os.environ.get("TELEGRAM_CHAT_ID") or "").strip()

    if hook:
        payload = {"content": text} if "discord.com" in hook else {"text": text}
        resp = requests.post(hook, json=payload, timeout=10)
        resp.raise_for_status()
        statuses.append("Webhook delivered")

    if tg_token and tg_chat:
        url = f"https://api.telegram.org/bot{tg_token}/sendMessage"
        resp = requests.post(url, json={"chat_id": tg_chat, "text": text}, timeout=10)
        resp.raise_for_status()
        statuses.append("Telegram delivered")

    if not statuses:
        statuses.append("No webhook/Telegram configured in .env (logged locally only)")
    return statuses
