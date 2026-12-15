from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf

from app.analytics import (
    analyze_asset_behavior,
    asset_description,
    asset_links,
    asset_name,
    compute_implied_price_cone,
)
from src.data.loader import fetch_live_ohlcv
from src.models.timesfm_2p5 import TimesFM2p5Forecaster


@dataclass
class RiskGuardrails:
    """Hard safety limits applied before any trade suggestion can be approved or executed."""

    max_position_pct: float = 20.0       # Max portfolio weight in any single asset
    min_cash_reserve_pct: float = 10.0   # Minimum cash buffer always kept uninvested
    target_annual_vol_pct: float = 15.0  # Volatility target for position sizing
    max_risk_per_trade_pct: float = 1.5  # Max portfolio % risked between entry and stop-loss
    max_daily_loss_pct: float = 3.0      # Circuit-breaker halting new buys on sharp daily loss
    max_drawdown_pct: float = 12.0       # Kill-switch halting new buys in deep portfolio drawdown
    min_trade_dollars: float = 100.0     # Avoid tiny fee-burning rebalance orders
    rebalance_drift_pct: float = 2.0     # Only rebalance if target vs current weight differs by >= this %
    fee_bps: float = 5.0                 # Simulated brokerage/slippage fee in basis points


@dataclass
class TradeSuggestion:
    ticker: str
    name: str
    action: str  # "BUY" | "ADD" | "TRIM" | "SELL" | "HOLD"
    current_price: float
    current_weight_pct: float
    target_weight_pct: float
    suggested_dollars: float
    suggested_shares: float
    estimated_fee: float
    stop_loss_price: float
    take_profit_price: float
    confluence_score: float  # 0..100
    trend: str
    predicted_vol_pct: float
    projected_move_pct: float
    reward_risk_ratio: float
    earnings_warning: str
    guardrail_status: str  # "PASS" | "CAPPED: ..." | "BLOCKED: ..."
    can_execute: bool
    rationale: str
    what_it_is: str
    yahoo_url: str
    raw_lo10_price: float = 0.0
    raw_hi90_price: float = 0.0


def _upcoming_earnings_warning(ticker: str) -> str:
    """Check if an equity has an upcoming earnings report within 7 days (best-effort)."""
    if "-" in ticker or ticker in {"SPY", "VOO", "VTI", "QQQ", "DIA", "IWM", "GLD", "SLV", "TLT", "IEF", "SHY", "SGOV", "BND", "HYG", "VGK", "VXUS", "EEM", "EWJ", "SMH", "SCHD", "TIP", "USO", "DBC"}:
        return "None"
    try:
        cal = yf.Ticker(ticker).calendar
        if not cal:
            return "None"
        dates = cal.get("Earnings Date") if isinstance(cal, dict) else None
        if not dates:
            return "None"
        first_dt = dates[0] if isinstance(dates, (list, tuple)) else dates
        earn_ts = pd.Timestamp(first_dt)
        if earn_ts.tz is not None:
            earn_ts = earn_ts.tz_localize(None)
        now = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))
        days_away = int((earn_ts - now).days)
        if 0 <= days_away <= 7:
            return f"Earnings in {days_away}d ({earn_ts.strftime('%Y-%m-%d')}) — size halved"
        if 7 < days_away <= 14:
            return f"Earnings in {days_away}d ({earn_ts.strftime('%Y-%m-%d')})"
    except Exception:
        pass
    return "None"


def generate_trade_suggestions(
    tickers: list[str],
    forecaster: TimesFM2p5Forecaster,
    portfolio_equity: float,
    current_positions: dict[str, dict[str, float]],
    current_daily_pnl_pct: float = 0.0,
    current_drawdown_pct: float = 0.0,
    horizon_days: int = 20,
    guardrails: RiskGuardrails | None = None,
    check_earnings: bool = True,
    live_prices: dict[str, float] | None = None,
) -> tuple[list[TradeSuggestion], list[str]]:
    """Generate volatility-targeted, confluence-scored trade tickets with hard risk guardrails.

    Uses TimesFM 2.5's calibrated 10%-90% uncertainty bands to size positions inversely to
    predicted volatility, combined with 50d/200d trend structure and upside/downside skew.
    """
    gr = guardrails or RiskGuardrails()
    unique_tickers = list(dict.fromkeys([t.strip().upper() for t in tickers if t.strip()]))
    # Ensure any currently held positions are also evaluated (so we can recommend TRIM/SELL!)
    for held in current_positions.keys():
        if held.upper() not in unique_tickers:
            unique_tickers.append(held.upper())

    if portfolio_equity <= 0:
        return [], ["Portfolio equity must be positive."]

    contexts: list[np.ndarray] = []
    asset_info: list[tuple[str, pd.DataFrame, dict[str, object]]] = []
    errors: list[str] = []

    for sym in unique_tickers:
        try:
            df = fetch_live_ohlcv(sym, interval="1d", period="5y", auto_adjust=True)
            close = df["close"].astype(float)
            lr = np.log(close / close.shift(1)).dropna()
            if len(lr) < 60:
                errors.append(f"{sym}: insufficient history ({len(lr)} days)")
                continue
            beh = analyze_asset_behavior(df, interval="1d")
            contexts.append(lr.to_numpy(dtype=np.float32)[-512:])
            asset_info.append((sym, df, beh))
        except Exception as exc:
            errors.append(f"{sym}: {exc}")

    if not contexts:
        return [], errors

    fc = forecaster.predict_batch(contexts=contexts, horizon=horizon_days)
    z90 = 1.2815515655446004

    circuit_breaker_reason: str | None = None
    if current_daily_pnl_pct <= -abs(gr.max_daily_loss_pct):
        circuit_breaker_reason = f"Daily loss circuit-breaker hit ({current_daily_pnl_pct:.1f}% <= -{gr.max_daily_loss_pct:.1f}%)"
    elif current_drawdown_pct <= -abs(gr.max_drawdown_pct):
        circuit_breaker_reason = f"Portfolio drawdown kill-switch hit ({current_drawdown_pct:.1f}% <= -{gr.max_drawdown_pct:.1f}%)"

    # Pass 1: score each asset and compute raw volatility-targeted desired weights
    _CASH_LIKE_ETFS = {"SGOV", "BIL", "SHY", "USFR", "TFLO"}
    scored: list[dict[str, object]] = []
    for idx, (sym, _df, beh) in enumerate(asset_info):
        pt = fc.point[idx]
        qs = fc.quantiles[idx]
        yahoo_p = float(beh["last_price"])
        override_p = float((live_prices or {}).get(sym) or 0.0)
        last_p = override_p if override_p > 0 else yahoo_p
        cone = compute_implied_price_cone(last_p, pt, qs)

        end_mid = float(cone["mid"][-1])
        end_lo = float(cone["lo10"][-1])
        end_hi = float(cone["hi90"][-1])
        proj_pct = ((end_mid / last_p) - 1.0) * 100.0
        lo_pct = ((end_lo / last_p) - 1.0) * 100.0
        hi_pct = ((end_hi / last_p) - 1.0) * 100.0
        rr_ratio = max(hi_pct, 0.01) / max(abs(min(lo_pct, -0.01)), 0.01)

        # Predicted annualized volatility directly from TimesFM's calibrated 10%-90% band
        step_sigma = np.mean((qs[:, 8] - qs[:, 0]) / (2.0 * z90))
        pred_ann_vol_pct = max(float(step_sigma * np.sqrt(252.0) * 100.0), 4.0)

        # Multi-factor confluence score (0..100)
        trend_str = str(beh["trend"])
        trend_pts = {
            "Strong Uptrend": 40.0,
            "Mild Uptrend": 28.0,
            "Sideways / Choppy": 14.0,
            "Downtrend": 0.0,
        }.get(trend_str, 12.0)

        # TimesFM projection & quantile skew score (0..35)
        tfm_pts = 0.0
        if proj_pct > 0:
            tfm_pts += min(20.0, 8.0 + proj_pct * 3.0)
            if rr_ratio >= 1.15:
                tfm_pts += 15.0
            elif rr_ratio >= 0.95:
                tfm_pts += 9.0
            else:
                tfm_pts += 3.0
        else:
            # Penalize negative TimesFM forecasts so we don't buy into predicted drops
            tfm_pts += max(0.0, 4.0 + proj_pct * 3.0)
            if rr_ratio >= 1.25:
                tfm_pts += 4.0

        # Momentum & volatility sanity score (0..25)
        mom_pts = 15.0 if float(beh["ret_6m"]) > 0 else 5.0
        vol_pts = 10.0 if pred_ann_vol_pct < 25.0 else (5.0 if pred_ann_vol_pct < 40.0 else 0.0)
        score = round(min(100.0, max(0.0, trend_pts + tfm_pts + mom_pts + vol_pts)), 1)

        earn_warn = _upcoming_earnings_warning(sym) if check_earnings else "None"

        # Stop-loss anchored to TimesFM downside band (clamped between -2% and -15%)
        stop_dist_pct = float(np.clip(abs(min(lo_pct, -2.0)), 2.0, 15.0))
        stop_price = round(last_p * (1.0 - stop_dist_pct / 100.0), 2)
        target_price = round(max(end_hi, last_p * 1.02), 2)

        pos = current_positions.get(sym)
        held_shares = float(pos["shares"]) if pos else 0.0
        held_val = held_shares * last_p
        curr_w = (held_val / portfolio_equity) * 100.0 if portfolio_equity > 0 else 0.0

        # Positive forecast requirement + entry/exit hysteresis (enter >= 58, hold until < 45)
        min_proj = -0.05 if sym in _CASH_LIKE_ETFS else 0.0
        forecast_supports_buy = proj_pct > min_proj
        if score >= 58.0 and trend_str != "Downtrend" and forecast_supports_buy:
            # Volatility-targeted weight scaled by conviction score
            base_w = (gr.target_annual_vol_pct / pred_ann_vol_pct) * (score / 100.0) * 18.0
            # Risk-per-trade cap: position_weight * stop_dist_pct <= max_risk_per_trade_pct * 100
            risk_cap_w = (gr.max_risk_per_trade_pct / (stop_dist_pct / 100.0))
            raw_w = min(base_w, risk_cap_w, gr.max_position_pct)
            if "size halved" in earn_warn:
                raw_w *= 0.5
        elif held_shares > 1e-8 and score >= 45.0 and trend_str != "Downtrend":
            # Hysteresis hold zone: do NOT add into weak/negative forecast, but do NOT whipsaw-exit either
            raw_w = min(curr_w, gr.max_position_pct)
        else:
            raw_w = 0.0

        scored.append(
            {
                "sym": sym,
                "beh": beh,
                "last_p": last_p,
                "proj_pct": proj_pct,
                "lo_pct": lo_pct,
                "hi_pct": hi_pct,
                "raw_lo10": round(end_lo, 4),
                "raw_hi90": round(end_hi, 4),
                "rr_ratio": rr_ratio,
                "pred_vol": pred_ann_vol_pct,
                "score": score,
                "earn_warn": earn_warn,
                "stop_price": stop_price,
                "target_price": target_price,
                "raw_w": raw_w,
            }
        )

    # Pass 2: normalize total invested weight so cash reserve guardrail is always honored
    max_invested_pct = max(0.0, 100.0 - gr.min_cash_reserve_pct)
    sum_raw = sum(float(x["raw_w"]) for x in scored)
    scale = (max_invested_pct / sum_raw) if (sum_raw > max_invested_pct and sum_raw > 0) else 1.0

    suggestions: list[TradeSuggestion] = []
    for item in scored:
        sym = str(item["sym"])
        last_p = float(item["last_p"])
        target_w = round(min(float(item["raw_w"]) * scale, gr.max_position_pct), 2)

        pos = current_positions.get(sym)
        held_shares = float(pos["shares"]) if pos else 0.0
        held_val = held_shares * last_p
        curr_w = round((held_val / portfolio_equity) * 100.0, 2)

        diff_w = target_w - curr_w
        diff_dollars = (diff_w / 100.0) * portfolio_equity
        capped_note = ""
        if target_w >= gr.max_position_pct - 0.05 and float(item["raw_w"]) >= gr.max_position_pct:
            capped_note = f"Capped at {gr.max_position_pct:.0f}% max position"

        # Determine plain-English action
        if held_shares <= 1e-8 and target_w >= gr.rebalance_drift_pct and diff_dollars >= gr.min_trade_dollars:
            action = "BUY"
        elif held_shares > 1e-8 and target_w == 0.0 and held_val >= gr.min_trade_dollars:
            action = "SELL"
            diff_dollars = -held_val
        elif diff_w >= gr.rebalance_drift_pct and diff_dollars >= gr.min_trade_dollars:
            action = "ADD"
        elif diff_w <= -gr.rebalance_drift_pct and abs(diff_dollars) >= gr.min_trade_dollars:
            action = "TRIM"
        else:
            action = "HOLD"
            diff_dollars = 0.0

        est_shares = round(diff_dollars / last_p, 4) if last_p > 0 else 0.0
        est_fee = round(abs(diff_dollars) * (gr.fee_bps / 10_000.0), 2)

        # Apply circuit-breakers on buys/adds (sells/trims are always allowed to reduce risk!)
        can_exec = action in ("BUY", "ADD", "TRIM", "SELL")
        if circuit_breaker_reason and action in ("BUY", "ADD"):
            guardrail_status = f"BLOCKED: {circuit_breaker_reason}"
            can_exec = False
        elif capped_note:
            guardrail_status = f"CAPPED: {capped_note}"
        else:
            guardrail_status = "PASS"

        beh = item["beh"]
        rationale_parts = [
            f"Score {item['score']:.0f}/100 ({beh['trend']}, 6M {beh['ret_6m']:+.1f}%).",
            f"TimesFM {horizon_days}d projection: {item['proj_pct']:+.2f}% (Reward/Risk {item['rr_ratio']:.2f}x, predicted vol {item['pred_vol']:.1f}%/yr).",
        ]
        if action in ("BUY", "ADD"):
            rationale_parts.append(
                f"Volatility-targeted sizing sets weight to {target_w:.1f}% with stop near ${item['stop_price']:,.2f} (TimesFM 10% downside band)."
            )
        elif action == "SELL":
            rationale_parts.append("Trend weakened or confluence dropped below threshold — exit to protect capital.")
        elif action == "TRIM":
            rationale_parts.append(f"Current weight ({curr_w:.1f}%) exceeds volatility-adjusted target ({target_w:.1f}%) — trim risk.")
        else:
            rationale_parts.append("Already near target allocation or below minimum trade size — no action needed.")

        if item["earn_warn"] != "None":
            rationale_parts.append(f"Alert: {item['earn_warn']}.")

        suggestions.append(
            TradeSuggestion(
                ticker=sym,
                name=asset_name(sym),
                action=action,
                current_price=round(last_p, 2),
                current_weight_pct=curr_w,
                target_weight_pct=target_w,
                suggested_dollars=round(diff_dollars, 2),
                suggested_shares=est_shares,
                estimated_fee=est_fee,
                stop_loss_price=float(item["stop_price"]),
                take_profit_price=float(item["target_price"]),
                confluence_score=float(item["score"]),
                trend=str(beh["trend"]),
                predicted_vol_pct=round(float(item["pred_vol"]), 1),
                projected_move_pct=round(float(item["proj_pct"]), 2),
                reward_risk_ratio=round(float(item["rr_ratio"]), 2),
                earnings_warning=str(item["earn_warn"]),
                guardrail_status=guardrail_status,
                can_execute=can_exec,
                rationale=" ".join(rationale_parts),
                what_it_is=asset_description(sym),
                yahoo_url=asset_links(sym)["yahoo"],
                raw_lo10_price=float(item["raw_lo10"]),
                raw_hi90_price=float(item["raw_hi90"]),
            )
        )

    # Sort actionable ideas first (SELL/TRIM/BUY/ADD), then by confluence score
    action_rank = {"SELL": 0, "TRIM": 1, "BUY": 2, "ADD": 3, "HOLD": 4}
    suggestions.sort(key=lambda s: (action_rank.get(s.action, 5), -s.confluence_score))
    return suggestions, errors
