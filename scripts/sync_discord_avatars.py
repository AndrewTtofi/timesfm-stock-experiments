#!/usr/bin/env python3
"""Sync unique Sentinel AI hexagonal-shield profile pictures & names to all Discord webhooks.

Uses Discord's native Webhook PATCH API (`PATCH {webhook_url}`) with base64 PNG avatars,
so each channel webhook permanently displays its own unique Sentinel AI icon without
requiring external image hosting.
"""

from __future__ import annotations

import base64
import time
from pathlib import Path

import requests

from src.trading.alerts import load_alert_settings, load_channel_webhooks

AVATARS_DIR = Path("assets/avatars")

CHANNEL_PERSONAS: dict[str, tuple[str, str]] = {
    "market_alerts": ("Sentinel AI · Market Alerts", "sentinel_alerts.png"),
    "stock_plans": ("Sentinel AI · Stocks Desk", "sentinel_stocks.png"),
    "options": ("Sentinel AI · Options Desk", "sentinel_options.png"),
    "futures": ("Sentinel AI · Futures Desk", "sentinel_futures.png"),
    "autopilot": ("Sentinel AI · Autopilot", "sentinel_autopilot.png"),
    "daily_briefings": ("Sentinel AI · Daily Briefings", "sentinel_briefings.png"),
    "leaderboard": ("Sentinel AI · Leaderboard", "sentinel_leaderboard.png"),
    "prediction_ledger": ("Sentinel AI · Prediction Ledger", "sentinel_ledger.png"),
    "backtests": ("Sentinel AI · Backtest Lab", "sentinel_backtests.png"),
    "portfolio": ("Sentinel AI · Portfolio Benchmarks", "sentinel_portfolio.png"),
    "code_updates": ("Sentinel AI · Code Updates", "sentinel_code_updates.png"),
    "bug_reports": ("Sentinel AI · Bug Fixes", "sentinel_bug_reports.png"),
    "system_bugs": ("Sentinel AI · Bug Watch", "sentinel_system_bugs.png"),
    "announcements": ("Sentinel AI · Announcements", "sentinel_announcements.png"),
}


def _to_data_uri(img_path: Path) -> str:
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def sync_all_webhook_avatars(send_intro_ping: bool = False) -> dict[str, str]:
    channel_hooks = load_channel_webhooks()
    default_hook = load_alert_settings().get("discord_webhook_url", "").strip()
    if default_hook and "market_alerts" not in channel_hooks:
        channel_hooks["market_alerts"] = default_hook

    results: dict[str, str] = {}
    seen_urls: set[str] = set()

    for ch_key, (bot_name, filename) in CHANNEL_PERSONAS.items():
        url = channel_hooks.get(ch_key, "").strip()
        if not url:
            results[ch_key] = "SKIPPED (no webhook configured)"
            continue
        if url in seen_urls:
            results[ch_key] = "SKIPPED (shared webhook URL already updated)"
            continue
        img_p = AVATARS_DIR / filename
        if not img_p.exists():
            results[ch_key] = f"MISSING avatar file ({img_p})"
            continue

        try:
            resp = requests.patch(
                url,
                json={"name": bot_name, "avatar": _to_data_uri(img_p)},
                timeout=15,
            )
            if resp.status_code == 429:
                retry_after = float(resp.json().get("retry_after", 2.0))
                time.sleep(retry_after + 0.3)
                resp = requests.patch(
                    url,
                    json={"name": bot_name, "avatar": _to_data_uri(img_p)},
                    timeout=15,
                )
            resp.raise_for_status()
            seen_urls.add(url)
            results[ch_key] = f"UPDATED ({bot_name})"
            if send_intro_ping:
                requests.post(
                    url,
                    json={
                        "username": bot_name,
                        "embeds": [
                            {
                                "title": f"✨ {bot_name} Online",
                                "description": f"Unique **Sentinel AI** profile avatar activated for `#{ch_key}`.",
                                "color": 0x10B981,
                            }
                        ],
                    },
                    timeout=10,
                )
            time.sleep(0.4)
        except Exception as exc:
            results[ch_key] = f"ERROR: {exc}"

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--ping", action="store_true", help="Send a short intro embed after updating each webhook avatar.")
    args = parser.parse_args()
    out = sync_all_webhook_avatars(send_intro_ping=args.ping)
    for k, v in out.items():
        print(f"{k:20s} -> {v}")
