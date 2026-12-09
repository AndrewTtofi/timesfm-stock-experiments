from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm

from app.analytics import (
    analyze_asset_behavior,
    asset_links,
    compute_implied_price_cone,
    plain_stance,
)
from src.data.loader import fetch_live_ohlcv
from src.models.timesfm_2p5 import TimesFM2p5Forecaster

FUTURES_DIRECTORY: dict[str, dict[str, object]] = {
    "ES=F": {
        "name": "E-mini S&P 500 Futures",
        "category": "Equity Index",
        "multiplier": 50.0,
        "micro_symbol": "MES=F",
        "micro_multiplier": 5.0,
        "unit": "pts ($50/pt)",
        "description": "Flagship CME futures tracking the S&P 500 nearly 23 hours/day (Sun–Fri). High liquidity; 1 point = $50.",
    },
    "NQ=F": {
        "name": "E-mini Nasdaq 100 Futures",
        "category": "Equity Index",
        "multiplier": 20.0,
        "micro_symbol": "MNQ=F",
        "micro_multiplier": 2.0,
        "unit": "pts ($20/pt)",
        "description": "Tech-heavy Nasdaq 100 futures trading nearly 24/5. Faster swings than S&P 500; 1 point = $20.",
    },
    "YM=F": {
        "name": "E-mini Dow Jones Futures",
        "category": "Equity Index",
        "multiplier": 5.0,
        "micro_symbol": "MYM=F",
        "micro_multiplier": 0.5,
        "unit": "pts ($5/pt)",
        "description": "Futures on the 30 blue-chip Dow Jones Industrial stocks; 1 point = $5.",
    },
    "RTY=F": {
        "name": "E-mini Russell 2000 Futures",
        "category": "Equity Index",
        "multiplier": 50.0,
        "micro_symbol": "M2K=F",
        "micro_multiplier": 5.0,
        "unit": "pts ($50/pt)",
        "description": "US small-cap equity futures sensitive to domestic growth and Federal Reserve rates; 1 point = $50.",
    },
    "GC=F": {
        "name": "Gold Futures (COMEX)",
        "category": "Metals",
        "multiplier": 100.0,
        "micro_symbol": "MGC=F",
        "micro_multiplier": 10.0,
        "unit": "100 troy oz",
        "description": "Global benchmark gold bullion futures (100 troy oz per contract). Classic inflation & geopolitical hedge.",
    },
    "SI=F": {
        "name": "Silver Futures (COMEX)",
        "category": "Metals",
        "multiplier": 5000.0,
        "micro_symbol": "SIL=F",
        "micro_multiplier": 1000.0,
        "unit": "5,000 troy oz",
        "description": "Precious and industrial metal futures; substantially higher volatility than gold.",
    },
    "HG=F": {
        "name": "Copper Futures (COMEX)",
        "category": "Metals",
        "multiplier": 25000.0,
        "micro_symbol": "MHG=F",
        "micro_multiplier": 2500.0,
        "unit": "25,000 lbs",
        "description": "Key industrial barometer ('Dr. Copper') linked to global manufacturing, EVs, and power grids.",
    },
    "CL=F": {
        "name": "WTI Crude Oil Futures (NYMEX)",
        "category": "Energy",
        "multiplier": 1000.0,
        "micro_symbol": "MCL=F",
        "micro_multiplier": 100.0,
        "unit": "1,000 barrels",
        "description": "Benchmark US crude oil futures (1,000 barrels/contract); reactive to OPEC+, inventory data, and geopolitics.",
    },
    "NG=F": {
        "name": "Natural Gas Futures (NYMEX)",
        "category": "Energy",
        "multiplier": 10000.0,
        "micro_symbol": "MNG=F",
        "micro_multiplier": 1000.0,
        "unit": "10,000 MMBtu",
        "description": "Notoriously volatile energy futures driven by weather forecasts, storage reports, and LNG exports.",
    },
    "ZN=F": {
        "name": "10-Year US Treasury Note Futures",
        "category": "Interest Rates",
        "multiplier": 1000.0,
        "micro_symbol": "10Y=F",
        "micro_multiplier": 100.0,
        "unit": "$100k face",
        "description": "Core US government bond futures; price rises when 10-year yields fall.",
    },
    "ZB=F": {
        "name": "30-Year US Treasury Bond Futures",
        "category": "Interest Rates",
        "multiplier": 1000.0,
        "micro_symbol": "30Y=F",
        "micro_multiplier": 100.0,
        "unit": "$100k face",
        "description": "Long-duration US Treasury bond futures with higher sensitivity to long-term interest rates.",
    },
    "ZC=F": {
        "name": "Corn Futures (CBOT)",
        "category": "Agriculture",
        "multiplier": 50.0,
        "micro_symbol": "XC=F",
        "micro_multiplier": 10.0,
        "unit": "5,000 bushels (cents/bu)",
        "description": "Major agricultural grain futures driven by crop reports, planting weather, and biofuel demand.",
    },
    "BTC=F": {
        "name": "CME Bitcoin Futures",
        "category": "Crypto Futures",
        "multiplier": 5.0,
        "micro_symbol": "MBT=F",
        "micro_multiplier": 0.1,
        "unit": "5 BTC",
        "description": "Regulated CME institutional Bitcoin futures (5 BTC/contract; Micro MBT=F is 0.1 BTC).",
    },
    "EURUSD=X": {
        "name": "EUR / USD Spot FX",
        "category": "FX / Macro",
        "multiplier": 100000.0,
        "micro_symbol": "M6E=F",
        "micro_multiplier": 12500.0,
        "unit": "€100k standard lot",
        "description": "World's most traded currency pair reflecting Eurozone vs. US interest-rate and growth differentials.",
    },
}

DEFAULT_FUTURES_UNIVERSE: list[str] = ["ES=F", "NQ=F", "YM=F", "RTY=F", "GC=F", "SI=F", "CL=F", "NG=F", "ZN=F", "ZB=F", "BTC=F"]

OPTIONABLE_PRESETS: list[str] = ["SPY", "QQQ", "AAPL", "NVDA", "MSFT", "TSLA", "AMZN", "META", "AMD", "IWM", "GLD", "TLT"]


@dataclass
class OptionsChainSnapshot:
    ticker: str
    spot_price: float
    expiration: str
    dte_calendar: int
    dte_trading: int
    atm_strike: float
    atm_call_mid: float
    atm_put_mid: float
    atm_straddle_dollars: float
    market_implied_move_pct: float
    atm_iv_pct: float
    put_call_oi_ratio: float
    put_call_vol_ratio: float
    atm_spread_pct: float
    strike_spacing_pct: float
    liquidity_grade: str
    ex_dividend_warning: str
    earnings_warning: str
    calls: pd.DataFrame
    puts: pd.DataFrame


def list_option_expirations(ticker: str) -> list[str]:
    t = yf.Ticker(ticker.strip().upper())
    exps = list(t.options or [])
    return exps


def _mid_price(df: pd.DataFrame) -> pd.Series:
    bid = df["bid"].fillna(0.0).astype(float)
    ask = df["ask"].fillna(0.0).astype(float)
    last = df["lastPrice"].fillna(0.0).astype(float)
    mid = np.where((bid > 0) & (ask > 0), 0.5 * (bid + ask), last)
    return pd.Series(mid, index=df.index, dtype=float)


def fetch_options_snapshot(ticker: str, expiration: str) -> OptionsChainSnapshot:
    """Fetch live Yahoo Finance calls/puts for a specific expiration and compute ATM expected move & skew."""
    sym = ticker.strip().upper()
    t = yf.Ticker(sym)
    hist = fetch_live_ohlcv(sym, interval="1d", period="5d", auto_adjust=True)
    spot = float(hist["close"].iloc[-1])

    chain = t.option_chain(expiration)
    calls = chain.calls.copy()
    puts = chain.puts.copy()

    calls["mid"] = _mid_price(calls)
    puts["mid"] = _mid_price(puts)

    now_date = pd.Timestamp(datetime.now(timezone.utc).date())
    exp_date = pd.Timestamp(expiration)
    dte_cal = max(int((exp_date - now_date).days), 1)
    dte_trading = max(int(round(dte_cal * (252.0 / 365.0))), 1)

    # Nearest-to-spot (ATM) strike
    common_strikes = np.intersect1d(calls["strike"].to_numpy(), puts["strike"].to_numpy())
    if len(common_strikes) > 0:
        atm_strike = float(common_strikes[np.argmin(np.abs(common_strikes - spot))])
    else:
        atm_strike = float(calls["strike"].iloc[np.argmin(np.abs(calls["strike"] - spot))])

    atm_c = calls[calls["strike"] == atm_strike]
    atm_p = puts[puts["strike"] == atm_strike]

    c_mid = float(atm_c["mid"].iloc[0]) if not atm_c.empty else 0.0
    p_mid = float(atm_p["mid"].iloc[0]) if not atm_p.empty else 0.0
    straddle = c_mid + p_mid
    implied_move_pct = (straddle / spot) * 100.0 if spot > 0 else 0.0

    c_iv = float(atm_c["impliedVolatility"].iloc[0]) if (not atm_c.empty and pd.notna(atm_c["impliedVolatility"].iloc[0])) else 0.0
    p_iv = float(atm_p["impliedVolatility"].iloc[0]) if (not atm_p.empty and pd.notna(atm_p["impliedVolatility"].iloc[0])) else 0.0
    valid_ivs = [v for v in (c_iv, p_iv) if 0.02 < v < 5.0]
    if valid_ivs:
        atm_iv_pct = float(np.mean(valid_ivs)) * 100.0
    elif spot > 0 and straddle > 0:
        # Fallback when Yahoo blanks overnight IV: Brenner-Subrahmanyam ATM straddle approximation
        t_years = max(dte_cal / 365.0, 1.0 / 365.0)
        atm_iv_pct = float((straddle / (spot * 0.79788456 * np.sqrt(t_years))) * 100.0)
    else:
        atm_iv_pct = 0.0

    call_oi = float(calls["openInterest"].fillna(0).sum())
    put_oi = float(puts["openInterest"].fillna(0).sum())
    call_vol = float(calls["volume"].fillna(0).sum())
    put_vol = float(puts["volume"].fillna(0).sum())

    pc_oi = (put_oi / call_oi) if call_oi > 0 else 1.0
    pc_vol = (put_vol / call_vol) if call_vol > 0 else 1.0

    # OptionsANIMAL L6 6.5 liquidity & chain quality audit (Bid-Ask % and Strike Spacing %)
    spread_pcts: list[float] = []
    for row_df in (atm_c, atm_p):
        if not row_df.empty:
            b = float(row_df["bid"].fillna(0).iloc[0])
            a = float(row_df["ask"].fillna(0).iloc[0])
            if b > 0 and a >= b:
                spread_pcts.append(((a - b) / b) * 100.0)
    atm_spread_pct = float(np.mean(spread_pcts)) if spread_pcts else 0.0

    unique_strikes = np.sort(calls["strike"].dropna().unique())
    near_strikes = unique_strikes[(unique_strikes >= spot * 0.90) & (unique_strikes <= spot * 1.10)]
    if len(near_strikes) >= 2 and spot > 0:
        spacing_pct = float((np.median(np.diff(near_strikes)) / spot) * 100.0)
    else:
        spacing_pct = 0.0

    if not spread_pcts:
        liq_grade = "UNVERIFIED (Market Closed · Zero Overnight Bid/Ask)"
    elif atm_spread_pct <= 2.0 and (call_oi + put_oi) >= 500:
        liq_grade = f"EXCELLENT ({atm_spread_pct:.1f}% spread)"
    elif atm_spread_pct <= 5.0:
        liq_grade = f"USABLE ({atm_spread_pct:.1f}% spread)"
    elif atm_spread_pct <= 10.0:
        liq_grade = f"CAUTION ({atm_spread_pct:.1f}% spread — noticeable slippage)"
    else:
        liq_grade = f"REJECT ({atm_spread_pct:.1f}% spread — too illiquid)"

    # Ex-Dividend & Earnings warnings prior to expiration
    ex_div_warn = "None before expiration"
    earn_warn = "None before expiration"
    try:
        cal = t.calendar
        if isinstance(cal, dict):
            ex_d = cal.get("Ex-Dividend Date")
            if ex_d is not None:
                ex_ts = pd.Timestamp(ex_d)
                if ex_ts.tz is not None:
                    ex_ts = ex_ts.tz_localize(None)
                if now_date <= ex_ts <= exp_date:
                    ex_div_warn = f"Ex-Dividend on {ex_ts.strftime('%Y-%m-%d')} — ITM short calls risk early assignment!"
            ed = cal.get("Earnings Date")
            if ed:
                first_ed = ed[0] if isinstance(ed, (list, tuple)) else ed
                ed_ts = pd.Timestamp(first_ed)
                if ed_ts.tz is not None:
                    ed_ts = ed_ts.tz_localize(None)
                if now_date <= ed_ts <= exp_date:
                    earn_warn = f"Earnings on {ed_ts.strftime('%Y-%m-%d')} — binary gap / IV crush risk!"
    except Exception:
        pass

    return OptionsChainSnapshot(
        ticker=sym,
        spot_price=spot,
        expiration=expiration,
        dte_calendar=dte_cal,
        dte_trading=dte_trading,
        atm_strike=atm_strike,
        atm_call_mid=c_mid,
        atm_put_mid=p_mid,
        atm_straddle_dollars=straddle,
        market_implied_move_pct=implied_move_pct,
        atm_iv_pct=atm_iv_pct,
        put_call_oi_ratio=pc_oi,
        put_call_vol_ratio=pc_vol,
        atm_spread_pct=atm_spread_pct,
        strike_spacing_pct=spacing_pct,
        liquidity_grade=liq_grade,
        ex_dividend_warning=ex_div_warn,
        earnings_warning=earn_warn,
        calls=calls,
        puts=puts,
    )


@dataclass
class OptionStrategyPayoff:
    strategy: str
    spot_price: float
    contracts: int
    net_cash_flow: float  # negative = debit paid, positive = credit received
    max_profit: float | None  # None = unlimited
    max_loss: float | None    # None = unlimited
    breakeven: float
    breakeven_upper: float | None
    assignment_capital: float
    risk_reward_ratio: float | None  # abs(max_loss) / max_profit when both bounded
    prob_profit_pct: float
    price_grid: np.ndarray
    pnl_grid: np.ndarray
    summary: str
    is_credit: bool


def compute_option_payoff(
    strategy: str,
    spot_price: float,
    strike_primary: float,
    premium_primary: float,
    contracts: int = 1,
    strike_secondary: float | None = None,
    premium_secondary: float = 0.0,
    strike_third: float | None = None,
    premium_third: float = 0.0,
    strike_fourth: float | None = None,
    premium_fourth: float = 0.0,
    tfm_mid_price: float | None = None,
    tfm_lo10_price: float | None = None,
    tfm_hi90_price: float | None = None,
) -> OptionStrategyPayoff:
    """Compute expiration P&L curve, break-even(s), assignment capital, and TimesFM profit probability."""
    mult = 100.0 * max(1, int(contracts))
    grid = np.linspace(spot_price * 0.72, spot_price * 1.28, 240)
    be_upper: float | None = None
    is_credit = False
    assignment_cap = 0.0

    if strategy == "Long Call":
        pnl = (np.maximum(grid - strike_primary, 0.0) - premium_primary) * mult
        net_cf = -premium_primary * mult
        max_loss = -premium_primary * mult
        max_profit = None
        be = strike_primary + premium_primary
        prob_mode = "above"
        summary = f"Pay ${abs(net_cf):,.0f} for {contracts} call(s) at ${strike_primary:,.2f}. Profits if price finishes above ${be:,.2f}."
    elif strategy == "Long Put":
        pnl = (np.maximum(strike_primary - grid, 0.0) - premium_primary) * mult
        net_cf = -premium_primary * mult
        max_loss = -premium_primary * mult
        max_profit = (strike_primary - premium_primary) * mult
        be = strike_primary - premium_primary
        prob_mode = "below"
        summary = f"Pay ${abs(net_cf):,.0f} for {contracts} put(s) at ${strike_primary:,.2f}. Profits if price drops below ${be:,.2f}."
    elif strategy == "Covered Call":
        pnl = ((grid - spot_price) + premium_primary - np.maximum(grid - strike_primary, 0.0)) * mult
        net_cf = premium_primary * mult
        max_profit = ((strike_primary - spot_price) + premium_primary) * mult
        max_loss = -(spot_price - premium_primary) * mult
        be = spot_price - premium_primary
        assignment_cap = spot_price * mult
        is_credit = True
        prob_mode = "above"
        summary = f"Collect ${net_cf:,.0f} income on {int(mult)} shares (${assignment_cap:,.0f} stock capital). Profit capped at ${max_profit:,.0f} above ${strike_primary:,.2f}; break-even ${be:,.2f}."
    elif strategy == "Cash-Secured Put":
        pnl = (premium_primary - np.maximum(strike_primary - grid, 0.0)) * mult
        net_cf = premium_primary * mult
        max_profit = premium_primary * mult
        max_loss = -(strike_primary - premium_primary) * mult
        be = strike_primary - premium_primary
        assignment_cap = strike_primary * mult
        is_credit = True
        prob_mode = "above"
        summary = f"Collect ${net_cf:,.0f} income to wait to buy shares at ${strike_primary:,.2f} (${assignment_cap:,.0f} assignment cash required). Profitable above ${be:,.2f}."
    elif strategy == "Bull Call Spread":
        k2 = strike_secondary if (strike_secondary is not None and strike_secondary > strike_primary) else strike_primary * 1.05
        debit = max(premium_primary - premium_secondary, 0.05)
        pnl = (np.maximum(grid - strike_primary, 0.0) - np.maximum(grid - k2, 0.0) - debit) * mult
        net_cf = -debit * mult
        max_loss = -debit * mult
        max_profit = ((k2 - strike_primary) - debit) * mult
        be = strike_primary + debit
        prob_mode = "above"
        summary = f"Pay ${abs(net_cf):,.0f} debit (Long ${strike_primary:,.2f} / Short ${k2:,.2f} Call). Max profit ${max_profit:,.0f}; break-even ${be:,.2f}."
    elif strategy == "Bear Put Spread":
        # Long higher put (primary) + Short lower put (secondary)
        k_short = strike_secondary if (strike_secondary is not None and strike_secondary < strike_primary) else strike_primary * 0.95
        debit = max(premium_primary - premium_secondary, 0.05)
        width = max(strike_primary - k_short, 0.5)
        pnl = (np.maximum(strike_primary - grid, 0.0) - np.maximum(k_short - grid, 0.0) - debit) * mult
        net_cf = -debit * mult
        max_loss = -debit * mult
        max_profit = max(width - debit, 0.05) * mult
        be = strike_primary - debit
        prob_mode = "below"
        summary = f"Pay ${abs(net_cf):,.0f} debit (Long ${strike_primary:,.2f} / Short ${k_short:,.2f} Put). Max profit ${max_profit:,.0f}; break-even ${be:,.2f}."
    elif strategy == "Bull Put Spread (Credit)":
        # Short higher put (primary) + Long lower put (secondary)
        k_long = strike_secondary if (strike_secondary is not None and strike_secondary < strike_primary) else strike_primary * 0.95
        credit = max(premium_primary - premium_secondary, 0.05)
        width = max(strike_primary - k_long, 0.5)
        pnl = (credit - np.maximum(strike_primary - grid, 0.0) + np.maximum(k_long - grid, 0.0)) * mult
        net_cf = credit * mult
        max_profit = credit * mult
        max_loss = -(width - credit) * mult
        be = strike_primary - credit
        assignment_cap = strike_primary * mult
        is_credit = True
        prob_mode = "above"
        summary = (
            f"Collect ${net_cf:,.0f} credit (Short ${strike_primary:,.2f} / Long ${k_long:,.2f} Put). "
            f"Max risk ${abs(max_loss):,.0f}; break-even ${be:,.2f}. Close before expiry to avoid ${assignment_cap:,.0f} pin/assignment exposure."
        )
    elif strategy == "Bear Call Spread (Credit)":
        # Short lower call (primary) + Long higher call (secondary)
        k_long = strike_secondary if (strike_secondary is not None and strike_secondary > strike_primary) else strike_primary * 1.05
        credit = max(premium_primary - premium_secondary, 0.05)
        width = max(k_long - strike_primary, 0.5)
        pnl = (credit - np.maximum(grid - strike_primary, 0.0) + np.maximum(grid - k_long, 0.0)) * mult
        net_cf = credit * mult
        max_profit = credit * mult
        max_loss = -(width - credit) * mult
        be = strike_primary + credit
        assignment_cap = strike_primary * mult
        is_credit = True
        prob_mode = "below"
        summary = (
            f"Collect ${net_cf:,.0f} credit (Short ${strike_primary:,.2f} / Long ${k_long:,.2f} Call). "
            f"Max risk ${abs(max_loss):,.0f}; break-even ${be:,.2f}. Close before expiry to eliminate short-stock pin risk."
        )
    elif strategy == "Iron Condor (Credit)":
        # Primary = Short Put, Secondary = Long Put (< primary), Third = Short Call (> primary), Fourth = Long Call (> third)
        k_sp = strike_primary
        k_lp = strike_secondary if (strike_secondary is not None and strike_secondary < k_sp) else k_sp * 0.96
        k_sc = strike_third if (strike_third is not None and strike_third > k_sp) else spot_price * 1.05
        k_lc = strike_fourth if (strike_fourth is not None and strike_fourth > k_sc) else k_sc * 1.04
        credit = max((premium_primary - premium_secondary) + (premium_third - premium_fourth), 0.10)
        put_w = max(k_sp - k_lp, 0.5)
        call_w = max(k_lc - k_sc, 0.5)
        max_w = max(put_w, call_w)
        pnl = (
            credit
            - np.maximum(k_sp - grid, 0.0)
            + np.maximum(k_lp - grid, 0.0)
            - np.maximum(grid - k_sc, 0.0)
            + np.maximum(grid - k_lc, 0.0)
        ) * mult
        net_cf = credit * mult
        max_profit = credit * mult
        max_loss = -(max_w - credit) * mult
        be = k_sp - credit
        be_upper = k_sc + credit
        assignment_cap = max(k_sp, k_sc) * mult
        is_credit = True
        prob_mode = "between"
        summary = (
            f"Collect ${net_cf:,.0f} total credit (Put Spread ${k_lp:,.0f}/${k_sp:,.0f} + Call Spread ${k_sc:,.0f}/${k_lc:,.0f}). "
            f"Profits if price stays between ${be:,.2f} and ${be_upper:,.2f}. Max risk ${abs(max_loss):,.0f}."
        )
    elif strategy == "Collar (Same-Expiry Protective)":
        # Own 100 shares at spot + Long Put at strike_primary (cost premium_primary) + Short Call at strike_secondary (credit premium_secondary)
        k_put = strike_primary
        k_call = strike_secondary if (strike_secondary is not None and strike_secondary > k_put) else spot_price * 1.05
        net_opt_cf = premium_secondary - premium_primary  # positive = net credit, negative = net debit
        net_basis = spot_price - net_opt_cf
        pnl = ((grid - spot_price) + np.maximum(k_put - grid, 0.0) - np.maximum(grid - k_call, 0.0) + net_opt_cf) * mult
        net_cf = net_opt_cf * mult
        max_profit = (k_call - net_basis) * mult
        max_loss = -(net_basis - k_put) * mult
        be = net_basis
        assignment_cap = spot_price * mult
        is_credit = net_opt_cf > 0
        prob_mode = "above"
        summary = (
            f"True same-expiry Collar on {int(mult)} shares (${assignment_cap:,.0f} stock): Long ${k_put:,.2f} Put + Short ${k_call:,.2f} Call. "
            f"Hard floor at ${k_put:,.2f} (true max loss ${abs(max_loss):,.0f}), capped upside ${max_profit:,.0f} above ${k_call:,.2f}."
        )
    else:
        raise ValueError(f"Unsupported strategy={strategy!r}")

    # Modeled probability of profit calibrated to TimesFM's 10%-90% price cone
    mid_p = tfm_mid_price if (tfm_mid_price and tfm_mid_price > 0) else spot_price
    lo_p = tfm_lo10_price if (tfm_lo10_price and tfm_lo10_price > 0) else spot_price * 0.92
    hi_p = tfm_hi90_price if (tfm_hi90_price and tfm_hi90_price > 0) else spot_price * 1.08
    z90 = 1.2815515655446004
    log_sigma = max((np.log(hi_p) - np.log(lo_p)) / (2.0 * z90), 1e-4)
    log_mu = np.log(mid_p)

    if prob_mode == "between" and be > 0 and be_upper is not None and be_upper > be:
        p_lo = norm.cdf((np.log(be) - log_mu) / log_sigma)
        p_hi = norm.cdf((np.log(be_upper) - log_mu) / log_sigma)
        prob = (p_hi - p_lo) * 100.0
    elif be > 0:
        z_be = (np.log(be) - log_mu) / log_sigma
        prob = (1.0 - norm.cdf(z_be)) * 100.0 if prob_mode == "above" else norm.cdf(z_be) * 100.0
    else:
        prob = 100.0 if prob_mode == "above" else 0.0

    rr_val: float | None = None
    if max_profit is not None and max_profit > 0 and max_loss is not None:
        rr_val = round(abs(max_loss) / max_profit, 2)

    return OptionStrategyPayoff(
        strategy=strategy,
        spot_price=spot_price,
        contracts=contracts,
        net_cash_flow=float(net_cf),
        max_profit=None if max_profit is None else float(max_profit),
        max_loss=None if max_loss is None else float(max_loss),
        breakeven=float(be),
        breakeven_upper=None if be_upper is None else float(be_upper),
        assignment_capital=float(assignment_cap),
        risk_reward_ratio=rr_val,
        prob_profit_pct=float(np.clip(prob, 0.0, 100.0)),
        price_grid=grid,
        pnl_grid=pnl,
        summary=summary,
        is_credit=is_credit,
    )


def scan_futures_with_timesfm(
    symbols: list[str],
    forecaster: TimesFM2p5Forecaster,
    interval: str = "1d",
    period: str = "5y",
    horizon: int = 20,
    context_len: int = 512,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], list[str]]:
    """Run one batched GPU TimesFM forecast across global futures contracts."""
    contexts: list[np.ndarray] = []
    meta: list[tuple[str, pd.DataFrame, dict[str, object]]] = []
    ohlcv_map: dict[str, pd.DataFrame] = {}
    errors: list[str] = []

    for sym in symbols:
        sym_u = sym.strip().upper()
        if not sym_u:
            continue
        try:
            df = fetch_live_ohlcv(sym_u, interval=interval, period=period, auto_adjust=True)
            close = df["close"].astype(float)
            lr = np.log(close / close.shift(1)).dropna()
            if len(lr) < 32:
                errors.append(f"{sym_u}: insufficient bars ({len(lr)})")
                continue
            beh = analyze_asset_behavior(df, interval=interval)
            contexts.append(lr.to_numpy(dtype=np.float32)[-context_len:])
            meta.append((sym_u, df, beh))
            ohlcv_map[sym_u] = df
        except Exception as exc:
            errors.append(f"{sym_u}: {exc}")

    if not contexts:
        return pd.DataFrame(), ohlcv_map, errors

    fc = forecaster.predict_batch(contexts=contexts, horizon=horizon)
    rows: list[dict[str, object]] = []
    for idx, (sym_u, _df, beh) in enumerate(meta):
        info = FUTURES_DIRECTORY.get(sym_u, {})
        mult = float(info.get("multiplier", 1.0))
        pt = fc.point[idx]
        qs = fc.quantiles[idx]
        last_p = float(beh["last_price"])
        cone = compute_implied_price_cone(last_p, pt, qs)

        end_mid = float(cone["mid"][-1])
        end_lo = float(cone["lo10"][-1])
        end_hi = float(cone["hi90"][-1])
        proj_pct = ((end_mid / last_p) - 1.0) * 100.0
        notional = last_p * mult
        daily_dollar_swing = notional * (float(beh["daily_swing_pct"]) / 100.0)

        rows.append(
            {
                "Ticker": sym_u,
                "Name": str(info.get("name", sym_u)),
                "Category": str(info.get("category", "Futures")),
                "What Is It?": str(info.get("description", f"Futures contract ({sym_u}).")),
                "Research": asset_links(sym_u)["yahoo"],
                "Latest Bar": pd.Timestamp(beh["last_ts"]).strftime("%Y-%m-%d %H:%M") if interval != "1d" else pd.Timestamp(beh["last_ts"]).strftime("%Y-%m-%d"),
                "Current Price ($)": round(last_p, 2),
                "Last Move (%)": round(float(beh["last_bar_pct"]), 2),
                "Trend": str(beh["trend"]),
                "Risk Level": str(beh["risk_label"]),
                "Annual Risk (%)": round(float(beh["ann_vol"]), 1),
                "Projected Move (%)": round(proj_pct, 2),
                "Expected Low ($)": round(end_lo, 2),
                "Expected High ($)": round(end_hi, 2),
                "80% Likely Range": f"{end_lo:,.2f} – {end_hi:,.2f}",
                "Contract Unit": str(info.get("unit", "1x")),
                "1-Contract Notional ($)": round(notional, 0),
                "Daily $ Swing / Contract": round(daily_dollar_swing, 0),
                "6M Return (%)": round(float(beh["ret_6m"]), 1),
                "Stance": plain_stance(str(beh["trend"]), str(beh["risk_label"]), proj_pct),
            }
        )

    return pd.DataFrame(rows), ohlcv_map, errors
