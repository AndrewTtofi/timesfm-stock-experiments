from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.analytics import (
    PortfolioScenarioResult,
    analyze_asset_behavior,
    asset_category,
    asset_description,
    asset_links,
    asset_name,
    compute_implied_price_cone,
    historical_crisis_replay,
    simulate_portfolio_scenario,
)
from src.data.loader import fetch_live_ohlcv
from src.models.timesfm_2p5 import TimesFM2p5Forecaster

TIMELINE_MAP: dict[str, dict[str, object]] = {
    "Short-Term (1 Month / 20 trading days)": {"days": 20, "label": "1 Month", "short_term_penalty": 0.25},
    "Medium-Term (3 Months / 60 trading days)": {"days": 60, "label": "3 Months", "short_term_penalty": 0.10},
    "Long-Term (6 Months+ / 120 trading days)": {"days": 120, "label": "6 Months", "short_term_penalty": 0.0},
}


@dataclass
class PlannerInputs:
    amount: float = 1_000.0
    monthly_contribution: float = 0.0
    risk_appetite: str = "Balanced"  # "Conservative" | "Balanced" | "Growth" | "Aggressive"
    timeline_key: str = "Medium-Term (3 Months / 60 trading days)"
    goal: str = "Grow Wealth Steadily"  # "Protect Capital" | "Grow Wealth Steadily" | "Maximize Upside" | "Income & Dividends"
    etfs_only: bool = False
    include_crypto: bool = False
    include_defensive: bool = True


@dataclass
class PlanHolding:
    ticker: str
    name: str
    role: str  # "Core Equity" | "Growth Leader" | "Defensive / Bond" | "Inflation Hedge" | "Cash / T-Bills" | "Crypto"
    weight_pct: float
    dollars: float
    current_price: float
    shares: float
    stop_loss: float
    target_price: float
    trend: str
    projected_move_pct: float
    what_it_is: str
    yahoo_url: str


@dataclass
class RecommendedPlan:
    plan_id: str
    title: str
    subtitle: str
    risk_tier: str  # "Conservative" | "Balanced" | "Growth"
    is_best_match: bool
    accent_color: str
    why_this_plan: str
    entry_advice: str
    rebalance_advice: str
    holdings: list[PlanHolding]
    scenario: PortfolioScenarioResult
    crisis_replay: pd.DataFrame


def _candidate_buckets(inputs: PlannerInputs) -> dict[str, list[str]]:
    buckets = {
        "cash": ["SGOV"],
        "defensive": ["IEF", "TLT", "BND", "GLD"] if inputs.include_defensive else ["SGOV"],
        "core_etf": ["SPY", "QQQ", "SCHD", "VGK"],
        "growth": ["QQQ", "SMH", "IWM"] if inputs.etfs_only else ["QQQ", "SMH", "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "BRK-B", "LLY"],
        "income": ["SCHD", "SGOV", "BND", "XLP", "JNJ", "KO"] if not inputs.etfs_only else ["SCHD", "SGOV", "BND", "XLP"],
        "crypto": ["BTC-USD", "ETH-USD"] if inputs.include_crypto else [],
    }
    return buckets


def _score_candidates(
    tickers: list[str],
    forecaster: TimesFM2p5Forecaster,
    horizon_days: int,
) -> tuple[dict[str, dict[str, object]], dict[str, pd.DataFrame]]:
    unique = list(dict.fromkeys(tickers))
    contexts: list[np.ndarray] = []
    valid_meta: list[tuple[str, pd.DataFrame, dict[str, object]]] = []
    ohlcv_map: dict[str, pd.DataFrame] = {}

    for sym in unique:
        try:
            df = fetch_live_ohlcv(sym, interval="1d", period="5y", auto_adjust=True)
            close = df["close"].astype(float)
            lr = np.log(close / close.shift(1)).dropna()
            if len(lr) < 60:
                continue
            beh = analyze_asset_behavior(df, interval="1d")
            contexts.append(lr.to_numpy(dtype=np.float32)[-512:])
            valid_meta.append((sym, df, beh))
            ohlcv_map[sym] = df
        except Exception:
            continue

    if not contexts:
        raise RuntimeError("Could not fetch live market data for planner candidates.")

    fc = forecaster.predict_batch(contexts=contexts, horizon=horizon_days)
    z90 = 1.2815515655446004
    scored: dict[str, dict[str, object]] = {}

    for idx, (sym, _df, beh) in enumerate(valid_meta):
        pt = fc.point[idx]
        qs = fc.quantiles[idx]
        last_p = float(beh["last_price"])
        cone = compute_implied_price_cone(last_p, pt, qs)
        end_mid = float(cone["mid"][-1])
        end_lo = float(cone["lo10"][-1])
        end_hi = float(cone["hi90"][-1])
        proj_pct = ((end_mid / last_p) - 1.0) * 100.0
        lo_pct = ((end_lo / last_p) - 1.0) * 100.0
        hi_pct = ((end_hi / last_p) - 1.0) * 100.0
        rr = max(hi_pct, 0.01) / max(abs(min(lo_pct, -0.01)), 0.01)
        pred_vol = max(float(np.mean((qs[:, 8] - qs[:, 0]) / (2.0 * z90)) * np.sqrt(252.0) * 100.0), 2.0)

        trend_str = str(beh["trend"])
        trend_pts = {"Strong Uptrend": 40.0, "Mild Uptrend": 28.0, "Sideways / Choppy": 15.0, "Downtrend": 2.0}.get(trend_str, 12.0)
        tfm_pts = min(25.0, max(0.0, 10.0 + proj_pct * 1.6)) + (15.0 if rr >= 1.15 else (9.0 if rr >= 0.95 else 3.0))
        mom_pts = 12.0 if float(beh["ret_6m"]) > 0 else 4.0
        calm_pts = 8.0 if pred_vol < 18.0 else (4.0 if pred_vol < 30.0 else 0.0)
        score = round(min(100.0, trend_pts + tfm_pts + mom_pts + calm_pts), 1)

        stop_dist = float(np.clip(abs(min(lo_pct, -3.0)), 3.0, 18.0))
        scored[sym] = {
            "ticker": sym,
            "price": last_p,
            "trend": trend_str,
            "proj_pct": round(proj_pct, 2),
            "lo_pct": round(lo_pct, 2),
            "hi_pct": round(hi_pct, 2),
            "pred_vol": round(pred_vol, 1),
            "rr": round(rr, 2),
            "score": score,
            "stop_loss": round(last_p * (1.0 - stop_dist / 100.0), 2),
            "target_price": round(max(end_hi, last_p * 1.03), 2),
        }

    return scored, ohlcv_map


def _pick_top(scored: dict[str, dict[str, object]], pool: list[str], k: int, prefer_calm: bool = False) -> list[str]:
    avail = [s for s in pool if s in scored]
    if prefer_calm:
        avail.sort(key=lambda s: (float(scored[s]["score"]) - 0.5 * float(scored[s]["pred_vol"])), reverse=True)
    else:
        avail.sort(key=lambda s: (float(scored[s]["score"]) + 0.8 * float(scored[s]["proj_pct"])), reverse=True)
    return avail[:k]


def _role_for(sym: str) -> str:
    if sym == "SGOV":
        return "Cash / T-Bills"
    if sym in ("GLD", "SLV", "TIP"):
        return "Inflation Hedge"
    if sym in ("IEF", "TLT", "BND", "SHY"):
        return "Defensive / Bond"
    if sym.endswith("-USD"):
        return "Crypto"
    if sym in ("SPY", "VOO", "VTI", "SCHD", "VGK"):
        return "Core Equity"
    return "Growth Leader"


def _build_holdings(
    weights: dict[str, float],
    amount: float,
    scored: dict[str, dict[str, object]],
) -> list[PlanHolding]:
    clean = {k: float(v) for k, v in weights.items() if float(v) > 0 and k in scored}
    total = sum(clean.values())
    holdings: list[PlanHolding] = []
    for sym, raw_w in sorted(clean.items(), key=lambda kv: kv[1], reverse=True):
        w_pct = round((raw_w / total) * 100.0, 1)
        dollars = round(amount * (raw_w / total), 2)
        info = scored[sym]
        price = float(info["price"])
        shares = round(dollars / price, 4) if price > 0 else 0.0
        holdings.append(
            PlanHolding(
                ticker=sym,
                name=asset_name(sym),
                role=_role_for(sym),
                weight_pct=w_pct,
                dollars=dollars,
                current_price=round(price, 2),
                shares=shares,
                stop_loss=float(info["stop_loss"]),
                target_price=float(info["target_price"]),
                trend=str(info["trend"]),
                projected_move_pct=float(info["proj_pct"]),
                what_it_is=asset_description(sym),
                yahoo_url=asset_links(sym)["yahoo"],
            )
        )
    return holdings


def generate_three_recommended_plans(
    inputs: PlannerInputs,
    forecaster: TimesFM2p5Forecaster,
) -> list[RecommendedPlan]:
    """Generate 3 distinct, live TimesFM-backed investment plans tailored to amount, risk appetite, and timeline."""
    tl = TIMELINE_MAP[inputs.timeline_key]
    horizon_days = int(tl["days"])
    short_pen = float(tl["short_term_penalty"])

    buckets = _candidate_buckets(inputs)
    all_candidates = list(dict.fromkeys(sum(buckets.values(), [])))
    scored, ohlcv_map = _score_candidates(all_candidates, forecaster, horizon_days=horizon_days)

    # Select top live leaders in each bucket dynamically using TimesFM + trend scores
    top_core = _pick_top(scored, buckets["core_etf"], 2, prefer_calm=True) or ["SPY"]
    top_def = _pick_top(scored, buckets["defensive"], 2, prefer_calm=True) or ["SGOV"]
    top_growth = _pick_top(scored, buckets["growth"], 3, prefer_calm=False) or top_core
    top_income = _pick_top(scored, buckets["income"], 3, prefer_calm=True) or top_core
    top_crypto = _pick_top(scored, buckets["crypto"], 1, prefer_calm=False)

    # --- PLAN 1: Capital Shield (Conservative / Low Volatility) ---
    # Shifts even more defensive on short timelines
    cash_w1 = round(25.0 + short_pen * 40.0, 1)
    def_w1 = 40.0 if inputs.include_defensive else 15.0
    eq_w1 = max(100.0 - cash_w1 - def_w1, 20.0)
    w_plan1: dict[str, float] = {"SGOV": cash_w1}
    for s in top_def:
        w_plan1[s] = w_plan1.get(s, 0.0) + def_w1 / len(top_def)
    eq_picks_1 = top_income[:2] if inputs.goal == "Income & Dividends" else top_core[:2]
    for s in eq_picks_1:
        w_plan1[s] = w_plan1.get(s, 0.0) + eq_w1 / len(eq_picks_1)

    # --- PLAN 2: Balanced Core (Risk-Adjusted Sweet Spot) ---
    cash_w2 = round(10.0 + short_pen * 20.0, 1)
    def_w2 = 25.0 if inputs.include_defensive else 5.0
    core_w2 = 40.0
    growth_w2 = max(100.0 - cash_w2 - def_w2 - core_w2, 15.0)
    w_plan2: dict[str, float] = {"SGOV": cash_w2}
    if inputs.include_defensive and top_def:
        w_plan2[top_def[0]] = w_plan2.get(top_def[0], 0.0) + def_w2
    core_picks_2 = top_income[:2] if inputs.goal == "Income & Dividends" else top_core[:2]
    for s in core_picks_2:
        w_plan2[s] = w_plan2.get(s, 0.0) + core_w2 / len(core_picks_2)
    g_picks_2 = [s for s in top_growth if s not in core_picks_2][:2] or top_growth[:2]
    for s in g_picks_2:
        w_plan2[s] = w_plan2.get(s, 0.0) + growth_w2 / len(g_picks_2)
    if top_crypto and inputs.risk_appetite in ("Growth", "Aggressive"):
        w_plan2[top_crypto[0]] = 5.0

    # --- PLAN 3: High-Conviction Growth (Higher Upside & Volatility) ---
    cash_w3 = round(5.0 + short_pen * 15.0, 1)
    hedge_w3 = 10.0 if inputs.include_defensive and "GLD" in scored else 0.0
    crypto_w3 = 12.0 if top_crypto else 0.0
    growth_w3 = max(100.0 - cash_w3 - hedge_w3 - crypto_w3, 60.0)
    w_plan3: dict[str, float] = {"SGOV": cash_w3}
    if hedge_w3 > 0:
        w_plan3["GLD"] = hedge_w3
    if crypto_w3 > 0 and top_crypto:
        w_plan3[top_crypto[0]] = crypto_w3
    g_picks_3 = top_growth[:3]
    # Weight growth leaders by score / volatility blend
    g_scores = [max(float(scored[s]["score"]), 10.0) for s in g_picks_3]
    g_sum = sum(g_scores)
    for s, sc in zip(g_picks_3, g_scores):
        w_plan3[s] = w_plan3.get(s, 0.0) + growth_w3 * (sc / g_sum)

    # Determine which plan is the "Best Match" for the user's stated risk appetite + goal
    if inputs.risk_appetite == "Conservative" or inputs.goal == "Protect Capital":
        best_id = "plan_conservative"
    elif inputs.risk_appetite in ("Growth", "Aggressive") or inputs.goal == "Maximize Upside":
        best_id = "plan_growth"
    else:
        best_id = "plan_balanced"

    entry_msg = (
        f"For **${inputs.amount:,.0f}** over **{tl['label']}**, deploying in 1 clean order (fractional shares) avoids extra spread drag."
        if inputs.amount <= 2_500
        else f"For **${inputs.amount:,.0f}**, consider splitting entry into 2–3 tranches over 1–2 weeks to reduce entry-timing risk."
    )

    specs = [
        (
            "plan_conservative",
            "Plan A · Capital Shield",
            "Lowest Swings · Principal Protection First",
            "Conservative",
            "#38BDF8",
            w_plan1,
            "Prioritizes steady T-bill cash yield, defensive bonds/gold, and the calmest broad-market index leaders to keep temporary drawdowns small.",
            "Review monthly or if any equity leg breaches its TimesFM 10% downside alert.",
        ),
        (
            "plan_balanced",
            "Plan B · Balanced Core",
            "Risk-Adjusted Sweet Spot · Steady Growth + Cushion",
            "Balanced",
            "#10B981",
            w_plan2,
            "Combines broad-market core ETFs with top TimesFM-ranked growth leaders while keeping a defensive hedge & cash cushion to soften market dips.",
            "Rebalance every 2–4 weeks or when any holding drifts >5% from its target weight.",
        ),
        (
            "plan_growth",
            "Plan C · High-Conviction Growth",
            "Maximum Upside Potential · Higher Volatility",
            "Growth",
            "#F59E0B",
            w_plan3,
            "Concentrates capital in the highest-momentum, highest-TimesFM-ranked growth leaders for maximum upside — expect noticeably wider swings along the way.",
            "Monitor weekly and honor TimesFM stop-loss alerts strictly to protect gains during pullbacks.",
        ),
    ]

    plans: list[RecommendedPlan] = []
    for pid, title, subtitle, tier, color, w_dict, why, rebal in specs:
        holdings = _build_holdings(w_dict, inputs.amount, scored)
        norm_w = {h.ticker: h.weight_pct for h in holdings}
        sc_res, _ = simulate_portfolio_scenario(
            name=title,
            weights=norm_w,
            forecaster=forecaster,
            starting_capital=inputs.amount,
            monthly_contribution=inputs.monthly_contribution,
            horizon_days=horizon_days,
            n_paths=1500,
        )
        replay_df = historical_crisis_replay(sc_res.weights, ohlcv_map, starting_capital=inputs.amount)
        plans.append(
            RecommendedPlan(
                plan_id=pid,
                title=title,
                subtitle=subtitle,
                risk_tier=tier,
                is_best_match=(pid == best_id),
                accent_color=color,
                why_this_plan=why,
                entry_advice=entry_msg,
                rebalance_advice=rebal,
                holdings=holdings,
                scenario=sc_res,
                crisis_replay=replay_df,
            )
        )

    return plans
