from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from app.analytics import (
    analyze_asset_behavior,
    asset_description,
    asset_links,
    asset_name,
    compute_implied_price_cone,
)
from src.data.loader import fetch_live_ohlcv
from src.markets.derivatives import (
    FUTURES_DIRECTORY,
    OptionStrategyPayoff,
    OptionsChainSnapshot,
    compute_option_payoff,
    fetch_options_snapshot,
    list_option_expirations,
    scan_futures_with_timesfm,
)
from src.models.timesfm_2p5 import TimesFM2p5Forecaster

# =============================================================================
# OPTIONS 3-PLANNER
# =============================================================================

OPTIONS_TIMELINE_MAP: dict[str, dict[str, int | str]] = {
    "Short-Term (14–25 DTE)": {"min_dte": 12, "target_dte": 20, "max_dte": 32, "trading_days": 14, "label": "2–3 Weeks"},
    "Sweet Spot (30–45 DTE · OptionsANIMAL)": {"min_dte": 26, "target_dte": 38, "max_dte": 55, "trading_days": 26, "label": "30–45 DTE"},
    "Swing / Position (60–90 DTE)": {"min_dte": 50, "target_dte": 75, "max_dte": 115, "trading_days": 52, "label": "60–90 DTE"},
}

DEFAULT_OPTIONS_CANDIDATES: list[str] = [
    "SPY",
    "QQQ",
    "IWM",
    "GLD",
    "TLT",
    "AAPL",
    "MSFT",
    "AMD",
    "NVDA",
]


@dataclass
class OptionsPlannerInputs:
    budget: float = 1_000.0
    risk_appetite: str = "Balanced"  # "Conservative" | "Balanced" | "Growth" | "Aggressive"
    timeline_key: str = "Sweet Spot (30–45 DTE · OptionsANIMAL)"
    market_bias: str = "Auto (Follow TimesFM)"  # "Auto (Follow TimesFM)" | "Bullish" | "Neutral / Income" | "Bearish"
    etfs_only: bool = False
    avoid_earnings: bool = True
    custom_tickers: list[str] | None = None


@dataclass
class OptionTradeLeg:
    ticker: str
    name: str
    strategy: str
    direction: str  # "Bullish" | "Neutral" | "Bearish"
    expiration: str
    dte_calendar: int
    contracts: int
    legs_summary: str
    spot_price: float
    capital_required: float
    max_profit: float | None
    max_loss: float
    breakeven_text: str
    prob_profit_pct: float
    atm_iv_pct: float
    liquidity_grade: str
    earnings_warning: str
    ex_dividend_warning: str
    tfm_mid_price: float
    tfm_lo10_price: float
    tfm_hi90_price: float
    tfm_move_pct: float
    yahoo_url: str
    payoff: OptionStrategyPayoff
    management_rule: str


@dataclass
class RecommendedOptionsPlan:
    plan_id: str
    title: str
    subtitle: str
    accent_color: str
    is_best_match: bool
    why_this_plan: str
    entry_advice: str
    exit_advice: str
    budget: float
    capital_deployed: float
    cash_reserve: float
    total_max_profit: float | None
    total_max_loss: float
    avg_prob_profit: float
    trades: list[OptionTradeLeg]


def _pick_expiration_for_dte(exps: list[str], min_dte: int, target_dte: int, max_dte: int) -> str | None:
    if not exps:
        return None
    now = pd.Timestamp.utcnow().tz_localize(None).normalize()
    scored: list[tuple[float, int, str]] = []
    for e in exps:
        try:
            dte = int((pd.Timestamp(e) - now).days)
        except Exception:
            continue
        if dte < 5:
            continue
        in_window = min_dte <= dte <= max_dte
        penalty = 0.0 if in_window else 500.0
        scored.append((penalty + abs(dte - target_dte), dte, e))
    if not scored:
        return exps[0]
    scored.sort(key=lambda x: x[0])
    return scored[0][2]


def _nearest_row(df: pd.DataFrame, target_strike: float) -> pd.Series | None:
    valid = df[df["mid"] > 0.01].copy()
    if valid.empty:
        return None
    idx = (valid["strike"] - target_strike).abs().idxmin()
    return valid.loc[idx]


def _build_affordable_option_trade(
    snap: OptionsChainSnapshot,
    strategy: str,
    max_capital: float,
    tfm_mid: float,
    tfm_lo10: float,
    tfm_hi90: float,
) -> OptionTradeLeg | None:
    """Build a real, live-strike, budget-valid defined-risk option trade from Yahoo Finance chain data."""
    spot = snap.spot_price
    calls = snap.calls
    puts = snap.puts
    if spot <= 0 or calls.empty or puts.empty or max_capital < 50.0:
        return None

    # Candidate spread widths scaled to spot price and budget
    max_width_by_budget = max(1.0, max_capital / 100.0)
    raw_widths = [w for w in (1.0, 2.0, 2.5, 3.0, 5.0, 10.0) if w <= max_width_by_budget * 1.35]
    if not raw_widths:
        raw_widths = [1.0]

    chosen_payoff: OptionStrategyPayoff | None = None
    chosen_legs_text = ""
    chosen_cap_per_contract = 0.0
    chosen_dir = "Neutral"
    chosen_rule = ""

    if strategy == "Bull Put Spread (Credit)":
        chosen_dir = "Bullish"
        # Place short put ~3-5% OTM (below spot)
        sp_target = min(spot * 0.965, max(tfm_lo10 * 1.01, spot * 0.92))
        sp_row = _nearest_row(puts, sp_target)
        if sp_row is None:
            return None
        k_sp = float(sp_row["strike"])
        p_sp = float(sp_row["mid"])
        for w in reversed(raw_widths):
            lp_candidates = puts[(puts["strike"] < k_sp) & (puts["mid"] > 0.01)]
            if lp_candidates.empty:
                continue
            lp_row = lp_candidates.iloc[(lp_candidates["strike"] - (k_sp - w)).abs().argmin()]
            k_lp = float(lp_row["strike"])
            p_lp = float(lp_row["mid"])
            credit = p_sp - p_lp
            width = k_sp - k_lp
            if credit <= 0.08 or width <= 0.25 or credit >= width * 0.90:
                continue
            cap_req = (width - credit) * 100.0
            if cap_req <= max_capital:
                chosen_payoff = compute_option_payoff(
                    strategy="Bull Put Spread (Credit)",
                    spot_price=spot,
                    strike_primary=k_sp,
                    premium_primary=p_sp,
                    contracts=1,
                    strike_secondary=k_lp,
                    premium_secondary=p_lp,
                    tfm_mid_price=tfm_mid,
                    tfm_lo10_price=tfm_lo10,
                    tfm_hi90_price=tfm_hi90,
                )
                chosen_legs_text = f"Short ${k_sp:g}P / Long ${k_lp:g}P (Credit ${credit:.2f})"
                chosen_cap_per_contract = cap_req
                chosen_rule = "Take profit at 50% of max credit; close or roll at 21 DTE; hard stop if spread reaches 2× credit."
                break

    elif strategy == "Bear Call Spread (Credit)":
        chosen_dir = "Bearish"
        sc_target = max(spot * 1.035, min(tfm_hi90 * 0.99, spot * 1.08))
        sc_row = _nearest_row(calls, sc_target)
        if sc_row is None:
            return None
        k_sc = float(sc_row["strike"])
        p_sc = float(sc_row["mid"])
        for w in reversed(raw_widths):
            lc_candidates = calls[(calls["strike"] > k_sc) & (calls["mid"] > 0.01)]
            if lc_candidates.empty:
                continue
            lc_row = lc_candidates.iloc[(lc_candidates["strike"] - (k_sc + w)).abs().argmin()]
            k_lc = float(lc_row["strike"])
            p_lc = float(lc_row["mid"])
            credit = p_sc - p_lc
            width = k_lc - k_sc
            if credit <= 0.08 or width <= 0.25 or credit >= width * 0.90:
                continue
            cap_req = (width - credit) * 100.0
            if cap_req <= max_capital:
                chosen_payoff = compute_option_payoff(
                    strategy="Bear Call Spread (Credit)",
                    spot_price=spot,
                    strike_primary=k_sc,
                    premium_primary=p_sc,
                    contracts=1,
                    strike_secondary=k_lc,
                    premium_secondary=p_lc,
                    tfm_mid_price=tfm_mid,
                    tfm_lo10_price=tfm_lo10,
                    tfm_hi90_price=tfm_hi90,
                )
                chosen_legs_text = f"Short ${k_sc:g}C / Long ${k_lc:g}C (Credit ${credit:.2f})"
                chosen_cap_per_contract = cap_req
                chosen_rule = "Take profit at 50% of max credit; close/roll by 21 DTE; exit if underlying breaks above short call."
                break

    elif strategy == "Iron Condor (Credit)":
        chosen_dir = "Neutral"
        sp_row = _nearest_row(puts, spot * 0.95)
        sc_row = _nearest_row(calls, spot * 1.05)
        if sp_row is None or sc_row is None:
            return None
        k_sp, p_sp = float(sp_row["strike"]), float(sp_row["mid"])
        k_sc, p_sc = float(sc_row["strike"]), float(sc_row["mid"])
        if k_sc <= k_sp:
            return None
        for w in reversed(raw_widths):
            lp_cands = puts[(puts["strike"] < k_sp) & (puts["mid"] > 0.01)]
            lc_cands = calls[(calls["strike"] > k_sc) & (calls["mid"] > 0.01)]
            if lp_cands.empty or lc_cands.empty:
                continue
            lp_row = lp_cands.iloc[(lp_cands["strike"] - (k_sp - w)).abs().argmin()]
            lc_row = lc_cands.iloc[(lc_cands["strike"] - (k_sc + w)).abs().argmin()]
            k_lp, p_lp = float(lp_row["strike"]), float(lp_row["mid"])
            k_lc, p_lc = float(lc_row["strike"]), float(lc_row["mid"])
            credit = (p_sp - p_lp) + (p_sc - p_lc)
            max_w = max(k_sp - k_lp, k_lc - k_sc)
            if credit <= 0.15 or max_w <= 0.5 or credit >= max_w * 0.90:
                continue
            cap_req = (max_w - credit) * 100.0
            if cap_req <= max_capital:
                chosen_payoff = compute_option_payoff(
                    strategy="Iron Condor (Credit)",
                    spot_price=spot,
                    strike_primary=k_sp,
                    premium_primary=p_sp,
                    contracts=1,
                    strike_secondary=k_lp,
                    premium_secondary=p_lp,
                    strike_third=k_sc,
                    premium_third=p_sc,
                    strike_fourth=k_lc,
                    premium_fourth=p_lc,
                    tfm_mid_price=tfm_mid,
                    tfm_lo10_price=tfm_lo10,
                    tfm_hi90_price=tfm_hi90,
                )
                chosen_legs_text = f"Put ${k_lp:g}/${k_sp:g} + Call ${k_sc:g}/${k_lc:g} (Credit ${credit:.2f})"
                chosen_cap_per_contract = cap_req
                chosen_rule = "Close at 50% max profit or 21 DTE; adjust untested wing if price breaches either short strike."
                break

    elif strategy == "Bull Call Spread":
        chosen_dir = "Bullish"
        lc_row = _nearest_row(calls, spot * 0.995)
        if lc_row is None:
            return None
        k_lc, p_lc = float(lc_row["strike"]), float(lc_row["mid"])
        for w in reversed(raw_widths):
            sc_cands = calls[(calls["strike"] > k_lc) & (calls["mid"] > 0.01)]
            if sc_cands.empty:
                continue
            sc_row = sc_cands.iloc[(sc_cands["strike"] - (k_lc + w)).abs().argmin()]
            k_sc, p_sc = float(sc_row["strike"]), float(sc_row["mid"])
            debit = p_lc - p_sc
            width = k_sc - k_lc
            if debit <= 0.10 or debit >= width * 0.85:
                continue
            cap_req = debit * 100.0
            if cap_req <= max_capital:
                chosen_payoff = compute_option_payoff(
                    strategy="Bull Call Spread",
                    spot_price=spot,
                    strike_primary=k_lc,
                    premium_primary=p_lc,
                    contracts=1,
                    strike_secondary=k_sc,
                    premium_secondary=p_sc,
                    tfm_mid_price=tfm_mid,
                    tfm_lo10_price=tfm_lo10,
                    tfm_hi90_price=tfm_hi90,
                )
                chosen_legs_text = f"Long ${k_lc:g}C / Short ${k_sc:g}C (Debit ${debit:.2f})"
                chosen_cap_per_contract = cap_req
                chosen_rule = "Take profit at +60–80% of max spread value; cut loss at -45% of debit paid or 14 DTE."
                break

    elif strategy == "Bear Put Spread":
        chosen_dir = "Bearish"
        lp_row = _nearest_row(puts, spot * 1.005)
        if lp_row is None:
            return None
        k_lp, p_lp = float(lp_row["strike"]), float(lp_row["mid"])
        for w in reversed(raw_widths):
            sp_cands = puts[(puts["strike"] < k_lp) & (puts["mid"] > 0.01)]
            if sp_cands.empty:
                continue
            sp_row = sp_cands.iloc[(sp_cands["strike"] - (k_lp - w)).abs().argmin()]
            k_sp, p_sp = float(sp_row["strike"]), float(sp_row["mid"])
            debit = p_lp - p_sp
            width = k_lp - k_sp
            if debit <= 0.10 or debit >= width * 0.85:
                continue
            cap_req = debit * 100.0
            if cap_req <= max_capital:
                chosen_payoff = compute_option_payoff(
                    strategy="Bear Put Spread",
                    spot_price=spot,
                    strike_primary=k_lp,
                    premium_primary=p_lp,
                    contracts=1,
                    strike_secondary=k_sp,
                    premium_secondary=p_sp,
                    tfm_mid_price=tfm_mid,
                    tfm_lo10_price=tfm_lo10,
                    tfm_hi90_price=tfm_hi90,
                )
                chosen_legs_text = f"Long ${k_lp:g}P / Short ${k_sp:g}P (Debit ${debit:.2f})"
                chosen_cap_per_contract = cap_req
                chosen_rule = "Take profit at +60–80% of max spread value; cut loss at -45% of debit paid or 14 DTE."
                break

    elif strategy in ("Long Call", "Long Put"):
        is_call = strategy == "Long Call"
        chosen_dir = "Bullish" if is_call else "Bearish"
        chain = calls if is_call else puts
        target_k = spot * (1.02 if is_call else 0.98)
        row = _nearest_row(chain, target_k)
        if row is None:
            return None
        k1, p1 = float(row["strike"]), float(row["mid"])
        cap_req = p1 * 100.0
        if cap_req <= max_capital and p1 >= 0.15:
            chosen_payoff = compute_option_payoff(
                strategy=strategy,
                spot_price=spot,
                strike_primary=k1,
                premium_primary=p1,
                contracts=1,
                tfm_mid_price=tfm_mid,
                tfm_lo10_price=tfm_lo10,
                tfm_hi90_price=tfm_hi90,
            )
            side_ch = "C" if is_call else "P"
            chosen_legs_text = f"Long ${k1:g}{side_ch} (Debit ${p1:.2f})"
            chosen_cap_per_contract = cap_req
            chosen_rule = "Scale out half at +50% gain; strict stop-loss at -40% premium paid; never hold inside 14 DTE."

    if chosen_payoff is None or chosen_cap_per_contract <= 0:
        return None

    contracts = max(1, min(10, int(max_capital // chosen_cap_per_contract)))
    # Re-scale payoff cleanly for chosen contract count
    scale = float(contracts)
    scaled_payoff = OptionStrategyPayoff(
        strategy=chosen_payoff.strategy,
        spot_price=chosen_payoff.spot_price,
        contracts=contracts,
        net_cash_flow=chosen_payoff.net_cash_flow * scale,
        max_profit=None if chosen_payoff.max_profit is None else chosen_payoff.max_profit * scale,
        max_loss=None if chosen_payoff.max_loss is None else chosen_payoff.max_loss * scale,
        breakeven=chosen_payoff.breakeven,
        breakeven_upper=chosen_payoff.breakeven_upper,
        assignment_capital=chosen_payoff.assignment_capital * scale,
        risk_reward_ratio=chosen_payoff.risk_reward_ratio,
        prob_profit_pct=chosen_payoff.prob_profit_pct,
        price_grid=chosen_payoff.price_grid,
        pnl_grid=chosen_payoff.pnl_grid * scale,
        summary=chosen_payoff.summary,
        is_credit=chosen_payoff.is_credit,
    )

    cap_total = round(chosen_cap_per_contract * scale, 2)
    max_loss_abs = round(abs(scaled_payoff.max_loss) if scaled_payoff.max_loss is not None else cap_total, 2)
    be_txt = (
        f"${scaled_payoff.breakeven:,.2f} – ${scaled_payoff.breakeven_upper:,.2f}"
        if scaled_payoff.breakeven_upper is not None
        else f"${scaled_payoff.breakeven:,.2f}"
    )

    return OptionTradeLeg(
        ticker=snap.ticker,
        name=asset_name(snap.ticker),
        strategy=strategy,
        direction=chosen_dir,
        expiration=snap.expiration,
        dte_calendar=snap.dte_calendar,
        contracts=contracts,
        legs_summary=chosen_legs_text,
        spot_price=round(spot, 2),
        capital_required=cap_total,
        max_profit=None if scaled_payoff.max_profit is None else round(scaled_payoff.max_profit, 2),
        max_loss=max_loss_abs,
        breakeven_text=be_txt,
        prob_profit_pct=round(scaled_payoff.prob_profit_pct, 1),
        atm_iv_pct=round(snap.atm_iv_pct, 1),
        liquidity_grade=snap.liquidity_grade,
        earnings_warning=snap.earnings_warning,
        ex_dividend_warning=snap.ex_dividend_warning,
        tfm_mid_price=round(tfm_mid, 2),
        tfm_lo10_price=round(tfm_lo10, 2),
        tfm_hi90_price=round(tfm_hi90, 2),
        tfm_move_pct=round(((tfm_mid / spot) - 1.0) * 100.0, 2),
        yahoo_url=asset_links(snap.ticker)["yahoo"],
        payoff=scaled_payoff,
        management_rule=chosen_rule,
    )


def generate_three_options_plans(
    inputs: OptionsPlannerInputs,
    forecaster: TimesFM2p5Forecaster,
) -> list[RecommendedOptionsPlan]:
    """Scan live options chains + GPU TimesFM forecasts to generate 3 defined-risk Options plans."""
    tl = OPTIONS_TIMELINE_MAP.get(inputs.timeline_key, OPTIONS_TIMELINE_MAP["Sweet Spot (30–45 DTE · OptionsANIMAL)"])
    horizon = int(tl["trading_days"])
    min_dte, target_dte, max_dte = int(tl["min_dte"]), int(tl["target_dte"]), int(tl["max_dte"])

    if inputs.custom_tickers:
        candidates = [t.strip().upper() for t in inputs.custom_tickers if t.strip()]
    elif inputs.etfs_only:
        candidates = ["SPY", "QQQ", "IWM", "GLD", "TLT"]
    else:
        candidates = list(DEFAULT_OPTIONS_CANDIDATES)

    # 1. Batched GPU TimesFM forecast across candidates
    contexts: list[np.ndarray] = []
    meta: list[tuple[str, dict[str, object]]] = []
    for sym in candidates:
        try:
            df = fetch_live_ohlcv(sym, interval="1d", period="3y", auto_adjust=True)
            close = df["close"].astype(float)
            lr = np.log(close / close.shift(1)).dropna()
            if len(lr) < 40:
                continue
            beh = analyze_asset_behavior(df, interval="1d")
            contexts.append(lr.to_numpy(dtype=np.float32)[-512:])
            meta.append((sym, beh))
        except Exception:
            continue

    if not contexts:
        raise RuntimeError("Could not fetch live market data for any optionable candidate.")

    fc = forecaster.predict_batch(contexts=contexts, horizon=horizon)
    forecasts: list[dict[str, object]] = []
    for idx, (sym, beh) in enumerate(meta):
        last_p = float(beh["last_price"])
        cone = compute_implied_price_cone(last_p, fc.point[idx], fc.quantiles[idx])
        mid_p = float(cone["mid"][-1])
        lo_p = float(cone["lo10"][-1])
        hi_p = float(cone["hi90"][-1])
        proj_pct = ((mid_p / last_p) - 1.0) * 100.0
        ann_vol = float(beh["ann_vol"])
        trend = str(beh["trend"])
        score = abs(proj_pct) * (1.2 if ("Uptrend" in trend and proj_pct > 0) or ("Downtrend" in trend and proj_pct < 0) else 0.8)
        forecasts.append(
            {
                "ticker": sym,
                "spot": last_p,
                "mid": mid_p,
                "lo10": lo_p,
                "hi90": hi_p,
                "proj_pct": proj_pct,
                "ann_vol": ann_vol,
                "trend": trend,
                "conviction": score,
            }
        )

    # 2. Fetch live options chains for top candidates (sorted to include calm ETFs + top conviction)
    calm_sorted = sorted(forecasts, key=lambda x: float(x["ann_vol"]))
    conv_sorted = sorted(forecasts, key=lambda x: float(x["conviction"]), reverse=True)
    fetch_order = list(dict.fromkeys([f["ticker"] for f in calm_sorted[:3]] + [f["ticker"] for f in conv_sorted[:5]]))
    fc_map = {str(f["ticker"]): f for f in forecasts}

    snaps: dict[str, OptionsChainSnapshot] = {}
    for sym in fetch_order:
        try:
            exps = list_option_expirations(sym)
            exp = _pick_expiration_for_dte(exps, min_dte, target_dte, max_dte)
            if not exp:
                continue
            snap = fetch_options_snapshot(sym, exp)
            if inputs.avoid_earnings and snap.earnings_warning != "None before expiration":
                # Keep as backup only if no clean tickers exist
                continue
            snaps[sym] = snap
        except Exception:
            continue

    # Fallback if avoid_earnings filtered out too many tickers
    if not snaps:
        for sym in fetch_order[:4]:
            try:
                exps = list_option_expirations(sym)
                exp = _pick_expiration_for_dte(exps, min_dte, target_dte, max_dte)
                if exp:
                    snaps[sym] = fetch_options_snapshot(sym, exp)
            except Exception:
                continue

    if not snaps:
        raise RuntimeError("Could not load live Yahoo Finance options chains for the selected expiration window.")

    avail_calm = [fc_map[s] for s in snaps if s in fc_map]
    avail_calm.sort(key=lambda x: float(x["ann_vol"]))
    avail_conv = sorted(avail_calm, key=lambda x: float(x["conviction"]), reverse=True)

    def _direction_for(f: dict[str, object]) -> str:
        if inputs.market_bias == "Bullish":
            return "Bullish"
        if inputs.market_bias == "Bearish":
            return "Bearish"
        if inputs.market_bias == "Neutral / Income":
            return "Neutral"
        return "Bullish" if float(f["proj_pct"]) >= 0 else "Bearish"

    budget = max(float(inputs.budget), 100.0)

    # --- PLAN A: High-Probability Income (Conservative) ---
    cap_a = budget * 0.45  # Keep ~55% cash reserve
    trades_a: list[OptionTradeLeg] = []
    for f in avail_calm:
        sym = str(f["ticker"])
        d = _direction_for(f)
        strat = "Iron Condor (Credit)" if d == "Neutral" else ("Bull Put Spread (Credit)" if d == "Bullish" else "Bear Call Spread (Credit)")
        leg = _build_affordable_option_trade(
            snaps[sym],
            strategy=strat,
            max_capital=cap_a,
            tfm_mid=float(f["mid"]),
            tfm_lo10=float(f["lo10"]),
            tfm_hi90=float(f["hi90"]),
        )
        if leg is not None:
            trades_a.append(leg)
            break
    if not trades_a:
        for f in avail_calm:
            sym = str(f["ticker"])
            for fallback_s in ("Bull Put Spread (Credit)", "Bull Call Spread", "Bear Put Spread"):
                leg = _build_affordable_option_trade(
                    snaps[sym], fallback_s, budget * 0.65, float(f["mid"]), float(f["lo10"]), float(f["hi90"])
                )
                if leg is not None:
                    trades_a.append(leg)
                    break
            if trades_a:
                break

    # --- PLAN B: Defined-Risk Vertical Core (Balanced) ---
    cap_b_total = budget * 0.65  # Keep ~35% cash reserve
    trades_b: list[OptionTradeLeg] = []
    used_b: set[str] = set()
    # Try up to 2 diversified defined-risk trades if budget >= $800
    target_legs_b = 2 if budget >= 800.0 and len(avail_conv) >= 2 else 1
    per_leg_b = cap_b_total / target_legs_b
    for idx_f, f in enumerate(avail_conv):
        if len(trades_b) >= target_legs_b:
            break
        sym = str(f["ticker"])
        if sym in used_b:
            continue
        d = _direction_for(f)
        if idx_f == 0:
            strat = "Iron Condor (Credit)" if d == "Neutral" else ("Bull Call Spread" if d == "Bullish" else "Bear Put Spread")
        else:
            strat = "Bull Put Spread (Credit)" if d != "Bearish" else "Bear Call Spread (Credit)"
        leg = _build_affordable_option_trade(
            snaps[sym], strat, per_leg_b, float(f["mid"]), float(f["lo10"]), float(f["hi90"])
        )
        if leg is not None:
            trades_b.append(leg)
            used_b.add(sym)
    if not trades_b and trades_a:
        trades_b = list(trades_a)

    # --- PLAN C: Asymmetric Conviction (Growth / Aggressive) ---
    cap_c_total = budget * 0.78  # Keep >=22% cash buffer
    trades_c: list[OptionTradeLeg] = []
    used_c: set[str] = set()
    target_legs_c = 2 if budget >= 1_200.0 and len(avail_conv) >= 2 else 1
    per_leg_c = cap_c_total / target_legs_c
    for f in avail_conv:
        if len(trades_c) >= target_legs_c:
            break
        sym = str(f["ticker"])
        if sym in used_c:
            continue
        d = _direction_for(f)
        strat_order = (
            ("Bull Call Spread", "Long Call")
            if d != "Bearish"
            else ("Bear Put Spread", "Long Put")
        )
        if inputs.risk_appetite == "Aggressive":
            strat_order = (strat_order[1], strat_order[0])
        for s_try in strat_order:
            leg = _build_affordable_option_trade(
                snaps[sym], s_try, per_leg_c, float(f["mid"]), float(f["lo10"]), float(f["hi90"])
            )
            if leg is not None:
                trades_c.append(leg)
                used_c.add(sym)
                break
    if not trades_c and trades_b:
        trades_c = list(trades_b)

    best_id = {
        "Conservative": "opt_a",
        "Balanced": "opt_b",
        "Growth": "opt_c",
        "Aggressive": "opt_c",
    }.get(inputs.risk_appetite, "opt_b")

    def _package_plan(
        pid: str,
        title: str,
        subtitle: str,
        color: str,
        why: str,
        entry: str,
        exit_r: str,
        legs: list[OptionTradeLeg],
    ) -> RecommendedOptionsPlan:
        deployed = round(sum(t.capital_required for t in legs), 2)
        cash_left = round(max(budget - deployed, 0.0), 2)
        has_unlimited = any(t.max_profit is None for t in legs)
        tot_mp = None if has_unlimited else round(sum(float(t.max_profit or 0.0) for t in legs), 2)
        tot_ml = round(sum(t.max_loss for t in legs), 2)
        avg_pop = round(float(np.mean([t.prob_profit_pct for t in legs])) if legs else 0.0, 1)
        return RecommendedOptionsPlan(
            plan_id=pid,
            title=title,
            subtitle=subtitle,
            accent_color=color,
            is_best_match=(pid == best_id),
            why_this_plan=why,
            entry_advice=entry,
            exit_advice=exit_r,
            budget=budget,
            capital_deployed=deployed,
            cash_reserve=cash_left,
            total_max_profit=tot_mp,
            total_max_loss=tot_ml,
            avg_prob_profit=avg_pop,
            trades=legs,
        )

    return [
        _package_plan(
            pid="opt_a",
            title="Plan A · High-Probability Income",
            subtitle="Defined-risk credit spread + large cash reserve",
            color="#38BDF8",
            why=(
                "Uses a capped-risk credit spread on the calmest liquid market so time decay (theta) works for you, "
                "while keeping over half your capital untouched in cash/T-bills."
            ),
            entry="Always enter as a single multi-leg LIMIT order near the mid-price during regular US market hours (9:45 AM – 3:45 PM ET).",
            exit_r="OptionsANIMAL rule: close at 50% of max profit, exit or roll by 21 DTE, and never risk assignment on expiration Friday.",
            legs=trades_a,
        ),
        _package_plan(
            pid="opt_b",
            title="Plan B · Defined-Risk Vertical Core",
            subtitle="Balanced TimesFM directional spread with strict max loss",
            color="#10B981",
            why=(
                "Pairs a TimesFM-aligned vertical spread (cutting IV crush & theta drag) with capped downside so you know "
                "your exact worst-case dollar loss before entering."
            ),
            entry="Use a LIMIT order at or $0.05 below the mid-price; confirm live Bid-Ask spread is ≤5% before submitting.",
            exit_r="Take profits around +60% of max gain; cut losers at -45% of debit paid or 14–21 DTE to avoid steep late decay.",
            legs=trades_b,
        ),
        _package_plan(
            pid="opt_c",
            title="Plan C · Asymmetric Conviction",
            subtitle="Higher-upside directional option play on top GPU signal",
            color="#F59E0B",
            why=(
                "Targets the strongest TimesFM directional move for higher upside leverage per dollar risked, while still "
                "enforcing 100% defined risk (zero naked shorts) and keeping a cash reserve."
            ),
            entry="Enter strictly on pullbacks with a LIMIT order — avoid chasing wide overnight spreads.",
            exit_r="Scale out half at +50% to +75% gain, trail stop on the rest, and hard-exit at -40% loss or 14 DTE.",
            legs=trades_c,
        ),
    ]


# =============================================================================
# FUTURES 3-PLANNER
# =============================================================================

FUTURES_TIMELINE_MAP: dict[str, dict[str, int | str]] = {
    "Short-Term Swing (5 Trading Days / 1 Week)": {"days": 5, "label": "1 Week"},
    "Medium-Term Swing (20 Trading Days / 1 Month)": {"days": 20, "label": "1 Month"},
    "Position Trend (60 Trading Days / 3 Months)": {"days": 60, "label": "3 Months"},
}

# Realistic CME Micro & E-mini specs + liquid ETF proxies for under-margined budgets
FUTURES_PLAN_SPECS: dict[str, dict[str, object]] = {
    "ES=F": {
        "micro_symbol": "MES=F",
        "micro_name": "Micro E-mini S&P 500",
        "micro_mult": 5.0,
        "micro_margin": 1_500.0,
        "mini_mult": 50.0,
        "mini_margin": 15_000.0,
        "etf_proxy": "SPY",
        "bucket": "equity",
    },
    "NQ=F": {
        "micro_symbol": "MNQ=F",
        "micro_name": "Micro E-mini Nasdaq 100",
        "micro_mult": 2.0,
        "micro_margin": 2_100.0,
        "mini_mult": 20.0,
        "mini_margin": 21_000.0,
        "etf_proxy": "QQQ",
        "bucket": "equity",
    },
    "YM=F": {
        "micro_symbol": "MYM=F",
        "micro_name": "Micro E-mini Dow",
        "micro_mult": 0.5,
        "micro_margin": 1_100.0,
        "mini_mult": 5.0,
        "mini_margin": 11_000.0,
        "etf_proxy": "DIA",
        "bucket": "equity",
    },
    "RTY=F": {
        "micro_symbol": "M2K=F",
        "micro_name": "Micro E-mini Russell 2000",
        "micro_mult": 5.0,
        "micro_margin": 850.0,
        "mini_mult": 50.0,
        "mini_margin": 8_500.0,
        "etf_proxy": "IWM",
        "bucket": "equity",
    },
    "GC=F": {
        "micro_symbol": "MGC=F",
        "micro_name": "Micro Gold (10 troy oz)",
        "micro_mult": 10.0,
        "micro_margin": 1_250.0,
        "mini_mult": 100.0,
        "mini_margin": 12_500.0,
        "etf_proxy": "GLD",
        "bucket": "commodity",
    },
    "CL=F": {
        "micro_symbol": "MCL=F",
        "micro_name": "Micro WTI Crude Oil (100 bbl)",
        "micro_mult": 100.0,
        "micro_margin": 750.0,
        "mini_mult": 1000.0,
        "mini_margin": 7_500.0,
        "etf_proxy": "USO",
        "bucket": "commodity",
    },
    "ZN=F": {
        "micro_symbol": "10Y=F",
        "micro_name": "Micro 10-Year Treasury Yield/Note",
        "micro_mult": 100.0,
        "micro_margin": 600.0,
        "mini_mult": 1000.0,
        "mini_margin": 2_400.0,
        "etf_proxy": "IEF",
        "bucket": "rates",
    },
    "BTC=F": {
        "micro_symbol": "MBT=F",
        "micro_name": "Micro Bitcoin Futures (0.1 BTC)",
        "micro_mult": 0.1,
        "micro_margin": 1_800.0,
        "mini_mult": 5.0,
        "mini_margin": 90_000.0,
        "etf_proxy": "IBIT",
        "bucket": "crypto",
    },
}


@dataclass
class FuturesPlannerInputs:
    budget: float = 5_000.0
    risk_appetite: str = "Balanced"  # "Conservative" | "Balanced" | "Growth" | "Aggressive"
    timeline_key: str = "Medium-Term Swing (20 Trading Days / 1 Month)"
    allow_short: bool = True
    include_commodities: bool = True
    include_crypto_futures: bool = False


@dataclass
class FuturesPositionLeg:
    root_symbol: str
    trade_symbol: str
    instrument_name: str
    mode: str  # "Micro Futures" | "E-mini Futures" | "ETF Proxy (No Margin Risk)"
    side: str  # "LONG" | "SHORT"
    contracts: float  # integer for futures, fractional shares for ETF proxy
    entry_price: float
    notional_value: float
    margin_required: float
    stop_price: float
    target_price: float
    dollar_risk_to_stop: float
    dollar_gain_to_target: float
    prob_profit_pct: float
    tfm_move_pct: float
    ann_vol_pct: float
    trend: str
    yahoo_url: str
    management_rule: str


@dataclass
class RecommendedFuturesPlan:
    plan_id: str
    title: str
    subtitle: str
    accent_color: str
    is_best_match: bool
    uses_etf_proxy: bool
    margin_safety_note: str
    why_this_plan: str
    entry_advice: str
    risk_advice: str
    budget: float
    total_margin_used: float
    free_cash_buffer: float
    total_notional: float
    effective_leverage: float
    total_risk_to_stops: float
    total_target_gain: float
    avg_prob_profit: float
    positions: list[FuturesPositionLeg]


def _prob_profit_directional(spot: float, lo10: float, hi90: float, mid: float, side: str) -> float:
    if spot <= 0 or lo10 <= 0 or hi90 <= lo10 or mid <= 0:
        return 50.0
    z90 = 1.2815515655446004
    log_sigma = max((np.log(hi90) - np.log(lo10)) / (2.0 * z90), 1e-4)
    z0 = (np.log(spot) - np.log(mid)) / log_sigma
    p_up = (1.0 - norm.cdf(z0)) * 100.0
    return float(np.clip(p_up if side == "LONG" else (100.0 - p_up), 5.0, 95.0))


def _build_futures_or_proxy_leg(
    row: pd.Series,
    max_margin_slot: float,
    account_budget: float,
    allow_short: bool,
    prefer_etf_proxy: bool,
    max_stop_risk_frac: float = 0.08,
) -> FuturesPositionLeg | None:
    root = str(row["Ticker"])
    spec = FUTURES_PLAN_SPECS.get(root)
    if spec is None:
        return None

    spot = float(row["Current Price ($)"])
    lo10 = float(row["Expected Low ($)"])
    hi90 = float(row["Expected High ($)"])
    proj_pct = float(row["Projected Move (%)"])
    ann_vol = float(row["Annual Risk (%)"])
    trend = str(row["Trend"])
    mid = spot * (1.0 + proj_pct / 100.0)

    if proj_pct >= 0 or not allow_short:
        side = "LONG"
    else:
        side = "SHORT"

    prob_p = _prob_profit_directional(spot, lo10, hi90, mid, side)

    # Stop & Target anchored to TimesFM cone (capped to sensible swing bounds)
    if side == "LONG":
        raw_stop = min(lo10, spot * 0.975)
        stop_p = max(raw_stop, spot * 0.93)
        target_p = max(hi90, spot * 1.03)
    else:
        raw_stop = max(hi90, spot * 1.025)
        stop_p = min(raw_stop, spot * 1.07)
        target_p = min(lo10, spot * 0.97)

    micro_margin = float(spec["micro_margin"])
    mini_margin = float(spec["mini_margin"])
    micro_mult = float(spec["micro_mult"])
    mini_mult = float(spec["mini_mult"])
    max_stop_dollars = max(account_budget * max_stop_risk_frac, 150.0)

    one_mini_risk = abs(spot - stop_p) * mini_mult
    one_micro_risk = abs(spot - stop_p) * micro_mult

    # Use E-mini only on larger accounts (>= $35k) where both margin AND stop-loss risk fit safely
    if (
        not prefer_etf_proxy
        and account_budget >= 35_000.0
        and max_margin_slot >= mini_margin
        and account_budget >= mini_margin * 2.5
        and one_mini_risk <= max_stop_dollars * 1.25
    ):
        by_margin = int(max_margin_slot // mini_margin)
        by_risk = int(max_stop_dollars // max(one_mini_risk, 1.0))
        contracts = max(1, min(5, by_margin, max(1, by_risk)))
        mode = "E-mini Futures"
        trade_sym = root
        inst_name = str(FUTURES_DIRECTORY.get(root, {}).get("name", root))
        mult = mini_mult
        margin_req = mini_margin * contracts
        notional = spot * mult * contracts
        risk_d = abs(spot - stop_p) * mult * contracts
        gain_d = abs(target_p - spot) * mult * contracts
        rule = f"Hard bracket stop at {stop_p:,.2f} (-${risk_d:,.0f}); take-profit target {target_p:,.2f} (+${gain_d:,.0f}). Never add to losing leveraged futures."
    elif (
        not prefer_etf_proxy
        and max_margin_slot >= micro_margin
        and account_budget >= micro_margin * 1.65
        and one_micro_risk <= max_stop_dollars * 1.75
    ):
        by_margin = int(max_margin_slot // micro_margin)
        by_risk = int(max_stop_dollars // max(one_micro_risk, 1.0))
        contracts = max(1, min(6, by_margin, max(1, by_risk)))
        mode = "Micro Futures"
        trade_sym = str(spec["micro_symbol"])
        inst_name = str(spec["micro_name"])
        mult = micro_mult
        margin_req = micro_margin * contracts
        notional = spot * mult * contracts
        risk_d = abs(spot - stop_p) * mult * contracts
        gain_d = abs(target_p - spot) * mult * contracts
        rule = f"Hard bracket stop at {stop_p:,.2f} (-${risk_d:,.0f}); target {target_p:,.2f} (+${gain_d:,.0f}). Keep ≥40% free cash for overnight margin swings."
    else:
        # Honest ETF Proxy (zero margin-call risk for small budgets like $1,000!)
        proxy_sym = str(spec["etf_proxy"])
        try:
            p_df = fetch_live_ohlcv(proxy_sym, interval="1d", period="1mo", auto_adjust=True)
            proxy_price = float(p_df["close"].iloc[-1])
        except Exception:
            proxy_price = spot
        side = "LONG"  # Retail small accounts use long-only unlevered ETF proxy
        prob_p = _prob_profit_directional(spot, lo10, hi90, mid, "LONG")
        alloc_dollars = round(max_margin_slot, 2)
        shares = round(alloc_dollars / proxy_price, 4) if proxy_price > 0 else 0.0
        stop_pct = abs(spot - stop_p) / spot if spot > 0 else 0.04
        target_pct = abs(target_p - spot) / spot if spot > 0 else 0.06
        proxy_stop = round(proxy_price * (1.0 - stop_pct), 2)
        proxy_target = round(proxy_price * (1.0 + target_pct), 2)
        return FuturesPositionLeg(
            root_symbol=root,
            trade_symbol=proxy_sym,
            instrument_name=f"{asset_name(proxy_sym)} (Futures ETF Proxy)",
            mode="ETF Proxy (No Margin Risk)",
            side="LONG",
            contracts=shares,
            entry_price=round(proxy_price, 2),
            notional_value=alloc_dollars,
            margin_required=alloc_dollars,
            stop_price=proxy_stop,
            target_price=proxy_target,
            dollar_risk_to_stop=round(alloc_dollars * stop_pct, 2),
            dollar_gain_to_target=round(alloc_dollars * target_pct, 2),
            prob_profit_pct=round(prob_p, 1),
            tfm_move_pct=round(proj_pct, 2),
            ann_vol_pct=round(ann_vol, 1),
            trend=trend,
            yahoo_url=asset_links(proxy_sym)["yahoo"],
            management_rule=(
                f"Unlevered ETF proxy for {spec['micro_symbol']} (eliminates margin-call risk on ${account_budget:,.0f}). "
                f"Protective stop alert at ${proxy_stop:,.2f}; target ${proxy_target:,.2f}."
            ),
        )

    return FuturesPositionLeg(
        root_symbol=root,
        trade_symbol=trade_sym,
        instrument_name=inst_name,
        mode=mode,
        side=side,
        contracts=float(contracts),
        entry_price=round(spot, 2),
        notional_value=round(notional, 2),
        margin_required=round(margin_req, 2),
        stop_price=round(stop_p, 2),
        target_price=round(target_p, 2),
        dollar_risk_to_stop=round(risk_d, 2),
        dollar_gain_to_target=round(gain_d, 2),
        prob_profit_pct=round(prob_p, 1),
        tfm_move_pct=round(proj_pct, 2),
        ann_vol_pct=round(ann_vol, 1),
        trend=trend,
        yahoo_url=asset_links(root)["yahoo"],
        management_rule=rule,
    )


def generate_three_futures_plans(
    inputs: FuturesPlannerInputs,
    forecaster: TimesFM2p5Forecaster,
) -> list[RecommendedFuturesPlan]:
    """Scan global futures on GPU with TimesFM 2.5 and build 3 margin-aware Futures plans."""
    tl = FUTURES_TIMELINE_MAP.get(inputs.timeline_key, FUTURES_TIMELINE_MAP["Medium-Term Swing (20 Trading Days / 1 Month)"])
    horizon = int(tl["days"])

    symbols = ["ES=F", "NQ=F", "YM=F", "RTY=F", "ZN=F"]
    if inputs.include_commodities:
        symbols.extend(["GC=F", "CL=F"])
    if inputs.include_crypto_futures:
        symbols.append("BTC=F")

    df, _ohlcv, _errs = scan_futures_with_timesfm(
        symbols=symbols,
        forecaster=forecaster,
        interval="1d",
        period="3y",
        horizon=horizon,
    )
    if df.empty:
        raise RuntimeError("Could not fetch live futures market data from Yahoo Finance.")

    df = df.copy()
    df["abs_edge"] = df["Projected Move (%)"].abs()
    df["risk_adj_edge"] = df["abs_edge"] / df["Annual Risk (%)"].clip(lower=4.0)

    # Filter if long-only
    if not inputs.allow_short:
        pos_df = df[df["Projected Move (%)"] >= -0.25]
        if not pos_df.empty:
            df = pos_df

    budget = max(float(inputs.budget), 500.0)
    calm_df = df.sort_values("Annual Risk (%)", ascending=True)
    conv_df = df.sort_values("risk_adj_edge", ascending=False)

    # Determine whether budget safely supports real overnight Micro Futures (need >= ~$2,000 for 1 micro + cushion)
    min_micro_safe = 2_000.0
    below_safe_margin = budget < min_micro_safe

    def _assemble_futures_plan(
        pid: str,
        title: str,
        subtitle: str,
        color: str,
        why: str,
        entry: str,
        risk_txt: str,
        picked_rows: list[pd.Series],
        margin_cap_frac: float,
        force_proxy: bool,
        best_id: str,
        max_stop_risk_frac: float = 0.08,
    ) -> RecommendedFuturesPlan:
        n = max(1, len(picked_rows))
        slot = (budget * margin_cap_frac) / n
        legs: list[FuturesPositionLeg] = []
        for r in picked_rows:
            leg = _build_futures_or_proxy_leg(
                row=r,
                max_margin_slot=slot,
                account_budget=budget,
                allow_short=inputs.allow_short,
                prefer_etf_proxy=force_proxy,
                max_stop_risk_frac=max_stop_risk_frac,
            )
            if leg is not None:
                legs.append(leg)

        tot_margin = round(sum(l.margin_required for l in legs), 2)
        free_cash = round(max(budget - tot_margin, 0.0), 2)
        tot_notional = round(sum(l.notional_value for l in legs), 2)
        eff_lev = round(tot_notional / budget, 2) if budget > 0 else 0.0
        tot_risk = round(sum(l.dollar_risk_to_stop for l in legs), 2)
        tot_gain = round(sum(l.dollar_gain_to_target for l in legs), 2)
        avg_pop = round(float(np.mean([l.prob_profit_pct for l in legs])) if legs else 50.0, 1)
        any_proxy = any("Proxy" in l.mode for l in legs)

        if any_proxy and below_safe_margin:
            safety = (
                f"Budget Safeguard Active: ${budget:,.0f} is below safe overnight CME Micro Futures initial margin "
                f"(recommended ≥ $2,500–$5,000 for 2× drawdown buffer). Auto-mapped to unlevered Futures ETF Proxies so you have ZERO margin-call risk!"
            )
        elif any_proxy:
            safety = "Hybrid Safeguard: Used ETF proxies where 1 Micro contract's overnight margin exceeded this plan's conservative risk cap."
        elif eff_lev <= 3.0 and (free_cash / budget) >= 0.45:
            safety = f"Healthy Margin Cushion: {free_cash / budget * 100:.0f}% free cash buffer (${free_cash:,.0f}) and controlled {eff_lev:.1f}× notional leverage."
        else:
            safety = f"Active Leverage Warning: {eff_lev:.1f}× notional leverage with ${free_cash:,.0f} free cash buffer — mandatory bracket stop-losses required!"

        return RecommendedFuturesPlan(
            plan_id=pid,
            title=title,
            subtitle=subtitle,
            accent_color=color,
            is_best_match=(pid == best_id),
            uses_etf_proxy=any_proxy,
            margin_safety_note=safety,
            why_this_plan=why,
            entry_advice=entry,
            risk_advice=risk_txt,
            budget=budget,
            total_margin_used=tot_margin,
            free_cash_buffer=free_cash,
            total_notional=tot_notional,
            effective_leverage=eff_lev,
            total_risk_to_stops=tot_risk,
            total_target_gain=tot_gain,
            avg_prob_profit=avg_pop,
            positions=legs,
        )

    best_id = {
        "Conservative": "fut_a",
        "Balanced": "fut_b",
        "Growth": "fut_c",
        "Aggressive": "fut_c",
    }.get(inputs.risk_appetite, "fut_b")

    # Plan A: Calmest 1-2 contracts (Rates / Gold / Broad Index), strict 35% margin cap (or 65% unlevered proxy)
    rows_a = [calm_df.iloc[i] for i in range(min(2 if below_safe_margin else 1, len(calm_df)))]
    plan_a = _assemble_futures_plan(
        pid="fut_a",
        title="Plan A · Capital-Protected Macro",
        subtitle="Lowest-volatility rates/gold futures with huge cash cushion",
        color="#38BDF8",
        why="Prioritizes the calmest macro contract(s) with conservative margin usage so overnight swings cannot force a margin call.",
        entry="Enter with a LIMIT order during peak liquidity (8:30 AM – 3:00 PM ET) and attach your OCO stop/target immediately.",
        risk_txt="Keep ≥60% of account in free cash buffer; never widen your initial TimesFM stop-loss.",
        picked_rows=rows_a,
        margin_cap_frac=0.65 if below_safe_margin else 0.35,
        force_proxy=below_safe_margin,
        best_id=best_id,
        max_stop_risk_frac=0.05,
    )

    # Plan B: Diversified 2-contract core (1 top equity/conviction + 1 calm diversifier)
    rows_b: list[pd.Series] = []
    if not conv_df.empty:
        rows_b.append(conv_df.iloc[0])
        top_sym = str(conv_df.iloc[0]["Ticker"])
        div_cands = calm_df[calm_df["Ticker"] != top_sym]
        if not div_cands.empty:
            rows_b.append(div_cands.iloc[0])
    plan_b = _assemble_futures_plan(
        pid="fut_b",
        title="Plan B · Diversified Trend Core",
        subtitle="TimesFM leader paired with a calm macro diversifier",
        color="#10B981",
        why="Combines your strongest risk-adjusted TimesFM trend signal with an uncorrelated macro contract (Treasury or Gold) for smoother equity curves.",
        entry="Enter both legs as bracket orders (Entry + Stop-Loss + Take-Profit) and verify roll dates before front-month expiry.",
        risk_txt="Monitor combined notional leverage; scale down if either market's 20-day volatility spikes above 30%.",
        picked_rows=rows_b,
        margin_cap_frac=0.80 if below_safe_margin else 0.50,
        force_proxy=below_safe_margin,
        best_id=best_id,
        max_stop_risk_frac=0.08,
    )

    # Plan C: High-Conviction Tactical Futures (top 1-2 GPU signals)
    rows_c = [conv_df.iloc[i] for i in range(min(2 if budget >= 4_500.0 or below_safe_margin else 1, len(conv_df)))]
    # Even at $1,000, if user picks Aggressive, check if 1 ultra-low-margin micro fits; else safe ETF proxy
    plan_c = _assemble_futures_plan(
        pid="fut_c",
        title="Plan C · Tactical Momentum Futures",
        subtitle="Highest-conviction TimesFM directional contract(s)",
        color="#F59E0B",
        why="Focuses capital on the highest-conviction TimesFM directional setup(s) (Long or Short) with crisp stop-loss and profit-target brackets.",
        entry="Enter on intraday pullbacks in the direction of the TimesFM forecast; avoid holding right through FOMC/CPI announcements without stops.",
        risk_txt="Hard dollar stop is mandatory on every contract; trail your stop to breakeven once +50% of target is reached.",
        picked_rows=rows_c,
        margin_cap_frac=0.90 if below_safe_margin else 0.65,
        force_proxy=below_safe_margin,
        best_id=best_id,
        max_stop_risk_frac=0.12,
    )

    return [plan_a, plan_b, plan_c]
