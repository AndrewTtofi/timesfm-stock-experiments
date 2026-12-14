#!/usr/bin/env python3
"""24/5 Autonomous TimesFM Autopilot Scheduler (runs strictly inside Docker).

Reads live configuration from data/autopilot_config.json every cycle so Mode switches
(PAUSED / CO_PILOT / FULL_AUTO_PAPER), Guardrails, and the Master Kill-Switch set in
the Streamlit UI take effect immediately without restarting the container.

Features:
- Continuous position monitoring (Stock trailing stops + hard stops, OptionsANIMAL
  50% profit / 45% loss / 21-DTE auto-exits, Futures bracket stops)
- Live VIX/Macro/News/Model-Drift shields
- Automatic Live Prediction Ledger grading
- Morning Briefing (09:20 ET) & Evening Recap (16:10 ET) sent to Discord
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from zoneinfo import ZoneInfo

from src.config import ModelConfig
from src.models.timesfm_2p5 import TimesFM2p5Forecaster
from src.trading.autopilot_engine import (
    run_autopilot_cycle,
    send_daily_discord_briefing,
)
from src.trading.autopilot_state import AutopilotStore, load_autopilot_config
from src.trading.incident_tracker import IncidentTracker
from src.trading.parallel_challenges import dispatch_all_parallel_challenges_to_discord

NY_TZ = ZoneInfo("America/New_York")


def _build_forecaster() -> TimesFM2p5Forecaster:
    cfg = ModelConfig(
        name="timesfm_2p5",
        repo_id="google/timesfm-2.5-200m-pytorch",
        max_context=512,
        max_horizon=128,
        normalize_inputs=True,
        use_continuous_quantile_head=True,
        force_flip_invariance=True,
        infer_is_positive=False,
        fix_quantile_crossing=True,
        torch_compile=False,
        batch_size=32,
    )
    fm = TimesFM2p5Forecaster(cfg, infer_is_positive=False)
    fm._ensure_loaded(128)
    return fm


def main() -> None:
    parser = argparse.ArgumentParser(description="TimesFM 24/5 Autonomous Paper Scheduler")
    parser.add_argument("--once", action="store_true", help="Run a single Autopilot cycle and exit.")
    args = parser.parse_args()

    print("[autopilot-daemon] Loading TimesFM 2.5 on GPU...", flush=True)
    forecaster = _build_forecaster()
    store = AutopilotStore()
    tracker = IncidentTracker()
    store.log_event("DAEMON", "Background 24/5 Autopilot Scheduler started inside Docker.", severity="INFO")

    last_morning_date = ""
    last_evening_date = ""

    while True:
        cfg = load_autopilot_config()
        now_ny = datetime.now(NY_TZ)
        today_ny = now_ny.strftime("%Y-%m-%d")
        is_weekday = now_ny.weekday() < 5

        try:
            # 1. Morning Briefing around 09:20 ET (weekdays)
            if (
                is_weekday
                and cfg.send_discord_alerts
                and last_morning_date != today_ny
                and (now_ny.hour == 9 and now_ny.minute >= 20)
            ):
                try:
                    send_daily_discord_briefing("Morning Market & Autopilot Game Plan", cfg=cfg)
                    dispatch_all_parallel_challenges_to_discord("Morning Parallel Challenges Update")
                    last_morning_date = today_ny
                    store.log_event("BRIEFING", "Sent Morning Discord Briefing + All Parallel Channel Updates.", severity="INFO")
                except Exception as b_exc:
                    inc = tracker.capture(
                        "briefing",
                        b_exc,
                        severity="ERROR",
                        context={"briefing": "morning", "date_ny": today_ny},
                        include_traceback=True,
                        send_discord=cfg.send_discord_alerts,
                    )
                    store.log_event("ERROR", f"Morning briefing error (#INC-{inc.id}): {b_exc}", severity="ERROR")

            # 2. Evening Recap around 16:10 ET (weekdays)
            if (
                is_weekday
                and cfg.send_discord_alerts
                and last_evening_date != today_ny
                and (now_ny.hour == 16 and now_ny.minute >= 10)
            ):
                try:
                    send_daily_discord_briefing("End-of-Day Paper P&L & Ledger Recap", cfg=cfg)
                    dispatch_all_parallel_challenges_to_discord("End-of-Day Parallel Challenges Recap")
                    last_evening_date = today_ny
                    store.log_event("BRIEFING", "Sent Evening Discord Recap + All Parallel Channel Updates.", severity="INFO")
                except Exception as b_exc:
                    inc = tracker.capture(
                        "briefing",
                        b_exc,
                        severity="ERROR",
                        context={"briefing": "evening", "date_ny": today_ny},
                        include_traceback=True,
                        send_discord=cfg.send_discord_alerts,
                    )
                    store.log_event("ERROR", f"Evening briefing error (#INC-{inc.id}): {b_exc}", severity="ERROR")

            # 3. Core Autopilot Monitoring, Shield & Signal Cycle
            res = run_autopilot_cycle(forecaster=forecaster, cfg=cfg, store=store)
            print(
                f"[autopilot-daemon] {res.timestamp} | mode={res.mode} | market={'OPEN' if res.market_open else 'CLOSED'} | "
                f"shield={res.combined_risk_multiplier:.2f}x | "
                f"trails={res.trailing_stops_updated} exits={res.stock_exits_triggered + res.deriv_exits_triggered} "
                f"queued={res.proposals_queued}({res.new_proposals}new) auto={res.auto_trades_executed} "
                f"skipped={res.skipped_pending_orders} errs={res.execution_errors} graded={res.predictions_graded}",
                flush=True,
            )
        except Exception as exc:
            inc = tracker.capture(
                "scheduler_daemon",
                exc,
                severity="CRITICAL",
                context={"mode": cfg.mode, "account_mode": cfg.account_mode},
                include_traceback=True,
                send_discord=cfg.send_discord_alerts,
            )
            err_msg = f"Daemon cycle error (#INC-{inc.id}): {exc}"
            print(f"[autopilot-daemon] ERROR: {err_msg}", flush=True)
            store.log_event("ERROR", err_msg, severity="ERROR")

        if args.once:
            break

        sleep_mins = max(5, int(cfg.cycle_interval_minutes or 15))
        time.sleep(sleep_mins * 60)


if __name__ == "__main__":
    main()
