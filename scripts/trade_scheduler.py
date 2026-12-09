from __future__ import annotations

import argparse
import os
import time
from datetime import datetime, timezone

from src.config import ModelConfig
from src.data.loader import fetch_live_ohlcv
from src.evaluation.prediction_ledger import LivePredictionLedger
from src.models.timesfm_2p5 import TimesFM2p5Forecaster
from src.trading.alerts import (
    build_discord_suggestions_payload,
    format_suggestions_message,
    send_alert_message,
)
from src.trading.paper_broker import LocalPaperBroker
from src.trading.signals import RiskGuardrails, generate_trade_suggestions


def run_cycle(
    tickers: list[str],
    forecaster: TimesFM2p5Forecaster,
    broker: LocalPaperBroker,
    auto_execute_paper: bool = False,
    horizon_days: int = 20,
) -> None:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"\n[{now}] Running scheduled TimesFM Trade Desk scan ({', '.join(tickers)})...")

    held = broker.get_positions_raw()
    live_prices: dict[str, float] = {}
    for sym in set(tickers) | set(held.keys()):
        try:
            df = fetch_live_ohlcv(sym, interval="1d", period="5d", auto_adjust=True)
            live_prices[sym] = float(df["close"].iloc[-1])
        except Exception as exc:
            print(f"  Warning: could not fetch price for {sym}: {exc}")

    # 1. Check stop-loss / take-profit triggers on open paper positions & grade any due ledger forecasts
    stops_hit = broker.check_and_execute_stops(live_prices)
    for hit in stops_hit:
        print(f"  Triggered exit: {hit}")

    ledger = LivePredictionLedger()
    graded_now = ledger.grade_due_predictions()
    if graded_now:
        print(f"  Graded {graded_now} matured live prediction(s) in prediction_ledger.db")

    # 2. Take current portfolio snapshot
    snap = broker.get_snapshot(live_prices, record_history=True)
    print(
        f"  Portfolio Equity: ${snap.total_equity:,.2f} | Cash: ${snap.cash:,.2f} | "
        f"Drawdown: {snap.drawdown_pct:.2f}%"
    )

    # 3. Generate volatility-targeted suggestions with hard guardrails
    guardrails = RiskGuardrails()
    suggestions, errs = generate_trade_suggestions(
        tickers=tickers,
        forecaster=forecaster,
        portfolio_equity=snap.total_equity,
        current_positions=snap.positions,
        current_daily_pnl_pct=snap.daily_pnl_pct,
        current_drawdown_pct=snap.drawdown_pct,
        horizon_days=horizon_days,
        guardrails=guardrails,
        check_earnings=True,
    )
    if errs:
        print("  Scan warnings:", "; ".join(errs))

    # Log forward predictions into the irreversible prediction ledger
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    for s in suggestions:
        pred_mid = s.current_price * (1.0 + s.projected_move_pct / 100.0)
        ledger.log_prediction(
            ticker=s.ticker,
            origin_date=today_str,
            horizon_days=horizon_days,
            spot_price=s.current_price,
            pred_mid=pred_mid,
            pred_lo10=s.stop_loss_price,
            pred_hi90=s.take_profit_price,
            source="scheduler",
        )

    # 4. Optional Auto-Paper execution (never touches real money!)
    executed_fills: list[dict[str, object]] = list(stops_hit)
    if auto_execute_paper:
        for s in suggestions:
            if not s.can_execute or s.action == "HOLD":
                continue
            side = "BUY" if s.action in ("BUY", "ADD") else "SELL"
            try:
                fill = broker.execute_order(
                    ticker=s.ticker,
                    side=side,
                    notional_dollars=abs(s.suggested_dollars),
                    price=s.current_price,
                    fee_bps=guardrails.fee_bps,
                    stop_loss=s.stop_loss_price,
                    take_profit=s.take_profit_price,
                    source="auto_paper",
                    rationale=s.rationale,
                )
                executed_fills.append(fill)
                print(f"  AUTO-PAPER FILLED: {fill}")
            except Exception as exc:
                print(f"  Auto-paper skipped {s.ticker}: {exc}")
        snap = broker.get_snapshot(live_prices, record_history=True)

    # 5. Send optional rich Discord embed / Slack / Telegram alert
    mode_lbl = "Auto-Paper" if auto_execute_paper else "Advisory Only"
    msg = format_suggestions_message(suggestions, snap.total_equity, snap.drawdown_pct, mode_label=mode_lbl)
    discord_payload = build_discord_suggestions_payload(
        suggestions=suggestions,
        equity=snap.total_equity,
        cash=snap.cash,
        drawdown_pct=snap.drawdown_pct,
        mode_label=mode_lbl,
        fills=executed_fills or None,
    )
    print(msg)
    try:
        statuses = send_alert_message(msg, discord_payload=discord_payload)
        print("  Alerts:", ", ".join(statuses))
    except Exception as exc:
        print(f"  Alert delivery warning: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Scheduled TimesFM paper trade suggestion & alert worker.")
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=os.environ.get("SCHEDULER_TICKERS", "SPY QQQ AAPL MSFT NVDA GLD TLT").split(),
    )
    parser.add_argument(
        "--interval-minutes",
        type=int,
        default=int(os.environ.get("SCHEDULER_INTERVAL_MINUTES", "60")),
        help="Minutes between scans (use --once for a single run).",
    )
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument(
        "--auto-paper",
        action="store_true",
        default=os.environ.get("AUTO_EXECUTE_PAPER", "false").lower() == "true",
        help="Automatically execute passing suggestions on the local SQLite paper portfolio.",
    )
    parser.add_argument("--once", action="store_true", help="Run one scan cycle and exit.")
    args = parser.parse_args()

    forecaster = TimesFM2p5Forecaster(
        ModelConfig(max_context=512, max_horizon=128, infer_is_positive=False),
        infer_is_positive=False,
    )
    broker = LocalPaperBroker()

    while True:
        run_cycle(
            tickers=args.tickers,
            forecaster=forecaster,
            broker=broker,
            auto_execute_paper=args.auto_paper,
            horizon_days=args.horizon,
        )
        if args.once:
            break
        time.sleep(max(60, args.interval_minutes * 60))


if __name__ == "__main__":
    main()
