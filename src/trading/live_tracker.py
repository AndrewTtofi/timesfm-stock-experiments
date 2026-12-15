from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import yfinance as yf

from src.data.loader import fetch_live_ohlcv
from src.markets.derivatives import FUTURES_DIRECTORY
from src.trading.derivatives_planner import FUTURES_PLAN_SPECS

_MICRO_MULT_BY_SYM: dict[str, float] = {
    str(spec["micro_symbol"]): float(spec["micro_mult"]) for spec in FUTURES_PLAN_SPECS.values()
}
_ROOT_BY_MICRO: dict[str, str] = {
    str(spec["micro_symbol"]): root for root, spec in FUTURES_PLAN_SPECS.items()
}


@dataclass
class LivePositionOutcome:
    invested: float
    current_value: float
    pnl_dollars: float
    pnl_pct: float
    live_underlying_price: float
    underlying_move_pct: float
    valuation_method: str


def fetch_latest_price_safe(symbol: str, fallback: float = 0.0) -> float:
    """Fetch freshest Yahoo Finance close/last price for a stock, ETF, or futures root."""
    sym = symbol.strip().upper()
    query_sym = _ROOT_BY_MICRO.get(sym, sym)
    try:
        df = fetch_live_ohlcv(query_sym, interval="1d", period="5d", auto_adjust=True)
        if not df.empty:
            return float(df["close"].iloc[-1])
    except Exception:
        pass
    try:
        hist = yf.Ticker(query_sym).history(period="5d")
        if hist is not None and not hist.empty:
            return float(hist["Close"].iloc[-1])
    except Exception:
        pass
    return float(fallback)


def _parse_option_legs(legs_summary: str) -> list[tuple[str, float, str]]:
    """Parse legs like 'Long $130P / Short $120P' or 'Short $83C / Long $86C' -> [(side, strike, C/P)]."""
    matches = re.findall(r"(Long|Short)\s+\$([0-9]+(?:\.[0-9]+)?)\s*([CP])", legs_summary, flags=re.IGNORECASE)
    legs: list[tuple[str, float, str]] = []
    for side, strike_s, cp in matches:
        legs.append((side.capitalize(), float(strike_s), cp.upper()))
    return legs


def estimate_option_spread_delta(legs_summary: str, entry_spot: float) -> float:
    """Estimate realistic net spread delta from parsed strikes & spot price (avoids harsh flat 0.35 stop-outs)."""
    legs = _parse_option_legs(legs_summary)
    if len(legs) == 1:
        return 0.45
    if len(legs) == 2 and entry_spot > 0:
        width = abs(legs[0][1] - legs[1][1])
        if width > 0:
            # Narrow OTM vertical spreads (~1-2% of spot) have net delta ~0.08-0.16; wider spreads up to 0.25
            return round(min(0.25, max(0.08, (width / entry_spot) * 5.0)), 3)
    return 0.18


def _lookup_chain_mid(chain_df: pd.DataFrame, strike: float) -> float | None:
    if chain_df is None or chain_df.empty:
        return None
    sub = chain_df[np.isclose(chain_df["strike"].astype(float), strike, atol=0.05)]
    if sub.empty:
        return None
    row = sub.iloc[0]
    b = float(row["bid"]) if pd.notna(row["bid"]) else 0.0
    a = float(row["ask"]) if pd.notna(row["ask"]) else 0.0
    last = float(row["lastPrice"]) if pd.notna(row["lastPrice"]) else 0.0
    if b > 0 and a >= b:
        return 0.5 * (b + a)
    return last if last > 0 else None


def mark_derivatives_position_live(
    pos: dict[str, object],
    price_cache: dict[str, float] | None = None,
) -> LivePositionOutcome:
    """Compute live current value & P&L for an adopted Options or Futures/ETF-Proxy paper position."""
    invested = float(pos.get("capital_reserved") or 0.0)
    entry_spot = float(pos.get("entry_spot") or 0.0)
    contracts = float(pos.get("contracts") or 1.0)
    ticker = str(pos.get("ticker") or "").upper()
    asset_type = str(pos.get("asset_type") or "")
    strategy = str(pos.get("strategy") or "")
    direction = str(pos.get("direction") or "LONG").upper()
    status = str(pos.get("status") or "OPEN").upper()

    if price_cache is not None and ticker in price_cache:
        live_spot = price_cache[ticker]
    else:
        live_spot = fetch_latest_price_safe(ticker, fallback=entry_spot)
        if price_cache is not None:
            price_cache[ticker] = live_spot

    move_pct = ((live_spot / entry_spot) - 1.0) * 100.0 if entry_spot > 0 else 0.0

    # If already closed, return exact realized P&L
    if status == "CLOSED":
        realized = float(pos.get("realized_pnl") or 0.0)
        cur_val = max(invested + realized, 0.0)
        pnl_pct = (realized / invested) * 100.0 if invested > 0 else 0.0
        return LivePositionOutcome(
            invested=round(invested, 2),
            current_value=round(cur_val, 2),
            pnl_dollars=round(realized, 2),
            pnl_pct=round(pnl_pct, 2),
            live_underlying_price=round(live_spot, 2),
            underlying_move_pct=round(move_pct, 2),
            valuation_method="Closed (Realized P&L)",
        )

    # --- OPTIONS MARK-TO-MARKET ---
    if asset_type == "Options":
        legs = _parse_option_legs(str(pos.get("legs_summary") or ""))
        expiration = str(pos.get("expiration") or "")
        is_credit = "Credit" in strategy or "Credit $" in str(pos.get("legs_summary") or "")
        max_profit = float(pos["max_profit"]) if pos.get("max_profit") is not None and pd.notna(pos.get("max_profit")) else None
        max_loss = float(pos["max_loss"]) if pos.get("max_loss") is not None and pd.notna(pos.get("max_loss")) else invested

        # 1. Try live Yahoo Finance option chain mark for the exact strikes & expiration
        if legs and expiration and len(expiration) == 10:
            try:
                chain = yf.Ticker(ticker).option_chain(expiration)
                net_leg_val = 0.0
                all_found = True
                for side, strike, cp in legs:
                    df_leg = chain.calls if cp == "C" else chain.puts
                    mid = _lookup_chain_mid(df_leg, strike)
                    if mid is None:
                        all_found = False
                        break
                    net_leg_val += mid if side == "Long" else -mid

                if all_found:
                    if is_credit:
                        # Credit spread: net_leg_val is negative cost to close; original credit = max_profit
                        credit_init = max_profit if max_profit is not None else 0.0
                        cost_to_close = max(-net_leg_val * 100.0 * contracts, 0.0)
                        pnl = credit_init - cost_to_close
                    else:
                        # Debit spread / long option: net_leg_val * 100 * contracts is live market value
                        live_val = max(net_leg_val * 100.0 * contracts, 0.0)
                        pnl = live_val - invested

                    pnl = max(pnl, -max_loss)
                    if max_profit is not None:
                        pnl = min(pnl, max_profit)
                    cur_val = max(invested + pnl, 0.0)
                    pnl_pct = (pnl / invested) * 100.0 if invested > 0 else 0.0
                    return LivePositionOutcome(
                        invested=round(invested, 2),
                        current_value=round(cur_val, 2),
                        pnl_dollars=round(pnl, 2),
                        pnl_pct=round(pnl_pct, 2),
                        live_underlying_price=round(live_spot, 2),
                        underlying_move_pct=round(move_pct, 2),
                        valuation_method="Live Yahoo Options Chain Mid",
                    )
            except Exception:
                pass

        # 2. Fallback: smooth directional delta approximation from live underlying spot move
        dir_sign = 1.0 if direction == "BULLISH" else (-1.0 if direction == "BEARISH" else 0.0)
        if dir_sign != 0.0 and entry_spot > 0:
            approx_delta = estimate_option_spread_delta(str(pos.get("legs_summary") or ""), entry_spot)
            raw_pnl = dir_sign * (live_spot - entry_spot) * approx_delta * 100.0 * contracts
            pnl = max(raw_pnl, -max_loss)
            if max_profit is not None:
                pnl = min(pnl, max_profit)
        else:
            # Neutral Iron Condor: stays profitable near entry, loses if underlying moves >5%
            pnl = 0.0 if abs(move_pct) < 5.0 else -min(max_loss, invested * (abs(move_pct) - 5.0) / 10.0)
        cur_val = max(invested + pnl, 0.0)
        pnl_pct = (pnl / invested) * 100.0 if invested > 0 else 0.0
        return LivePositionOutcome(
            invested=round(invested, 2),
            current_value=round(cur_val, 2),
            pnl_dollars=round(pnl, 2),
            pnl_pct=round(pnl_pct, 2),
            live_underlying_price=round(live_spot, 2),
            underlying_move_pct=round(move_pct, 2),
            valuation_method="Estimated from Live Underlying Spot",
        )

    # --- FUTURES / ETF PROXY MARK-TO-MARKET ---
    side_sign = -1.0 if direction == "SHORT" else 1.0
    if "Proxy" in strategy:
        pnl = side_sign * (live_spot - entry_spot) * contracts
        method = "Live ETF Proxy Price"
    else:
        if ticker in _MICRO_MULT_BY_SYM:
            mult = _MICRO_MULT_BY_SYM[ticker]
        else:
            mult = float(FUTURES_DIRECTORY.get(ticker, {}).get("multiplier", 1.0))
        pnl = side_sign * (live_spot - entry_spot) * mult * contracts
        method = "Live Futures Price × Multiplier"

    cur_val = invested + pnl
    pnl_pct = (pnl / invested) * 100.0 if invested > 0 else 0.0
    return LivePositionOutcome(
        invested=round(invested, 2),
        current_value=round(cur_val, 2),
        pnl_dollars=round(pnl, 2),
        pnl_pct=round(pnl_pct, 2),
        live_underlying_price=round(live_spot, 2),
        underlying_move_pct=round(move_pct, 2),
        valuation_method=method,
    )
