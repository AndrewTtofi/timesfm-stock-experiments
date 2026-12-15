from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

import yfinance as yf

from src.data.loader import fetch_live_ohlcv
from src.evaluation.prediction_ledger import LivePredictionLedger

# Major scheduled FOMC policy decision dates (2026–2027)
_FOMC_DATES: set[date] = {
    date(2026, 1, 28),
    date(2026, 3, 18),
    date(2026, 4, 29),
    date(2026, 6, 17),
    date(2026, 7, 29),
    date(2026, 9, 16),
    date(2026, 10, 28),
    date(2026, 12, 9),
    date(2027, 1, 27),
    date(2027, 3, 17),
    date(2027, 4, 28),
    date(2027, 6, 16),
    date(2027, 7, 28),
    date(2027, 9, 22),
    date(2027, 11, 3),
    date(2027, 12, 15),
}

_RED_FLAG_KEYWORDS: tuple[str, ...] = (
    "sec probe",
    "sec investigation",
    "subpoena",
    "accounting fraud",
    "bankruptcy",
    "chapter 11",
    "guidance cut",
    "cuts guidance",
    "lowers outlook",
    "slashes forecast",
    "misses estimates",
    "earnings miss",
    "revenue miss",
    "downgraded to sell",
    "downgrades to underperform",
    "product recall",
    "fda rejects",
    "fda halts",
    "ceo resigns",
    "cfo resigns",
    "class action",
    "data breach",
    "share offering",
    "stock plunges",
    "stock tumbles",
    "plummets",
)

_POSITIVE_KEYWORDS: tuple[str, ...] = (
    "beats estimates",
    "earnings beat",
    "raises guidance",
    "upgraded to buy",
    "record revenue",
    "fda approves",
    "buyback",
    "dividend hike",
)


@dataclass
class VixRegimeReport:
    vix_level: float | None
    tnx_yield_pct: float | None
    regime: str  # "CALM_BULL" | "NORMAL" | "ELEVATED_STRESS" | "CRISIS_MODE"
    size_multiplier: float
    summary: str


@dataclass
class MacroShieldReport:
    status: str  # "CLEAR" | "CAUTION" | "HIGH_IMPACT"
    size_multiplier: float
    upcoming_events: list[str]
    summary: str


@dataclass
class NewsShieldReport:
    ticker: str
    status: str  # "CLEAR" | "POSITIVE" | "RED_FLAG" | "UNAVAILABLE"
    block_buy: bool
    size_multiplier: float
    flagged_headlines: list[str]
    summary: str


@dataclass
class MarketRegimeProfile:
    regime: str  # "BULL_OFFENSE" | "NORMAL_BALANCED" | "BEAR_DEFENSE"
    max_invested_pct: float
    max_position_pct: float
    target_annual_vol_pct: float
    allow_defensive_bonds: bool
    summary: str


DEFENSIVE_BOND_TICKERS: frozenset[str] = frozenset({"TLT", "IEF", "SHY", "SGOV", "BIL", "BND", "USFR", "TFLO"})


def classify_market_regime(
    spy_price: float,
    spy_ma50: float,
    spy_ma200: float,
    spy_ann_vol_20d_pct: float,
    vix_level: float | None = None,
) -> MarketRegimeProfile:
    """Strictly causal market regime classifier for Regime-Adaptive Bull Offense / Bear Defense.

    - BULL_OFFENSE: SPY in confirmed uptrend (price > 50d > 200d) & calm volatility (<20% vol / VIX < 19)
      -> deploy 95% capital into top relative-strength leaders, avoid diluting into slow bonds.
    - BEAR_DEFENSE: SPY below 200d MA or volatility storm (>=26% vol / VIX >= 25)
      -> cut exposure to <=45% (55%+ safe cash) and rotate into defensive havens (GLD/TLT/SGOV).
    - NORMAL_BALANCED: transitional / choppy uptrend -> balanced 85% max invested with standard vol targeting.
    """
    vol_calm = spy_ann_vol_20d_pct < 20.0 and (vix_level is None or vix_level < 19.0)
    vol_storm = spy_ann_vol_20d_pct >= 26.0 or (vix_level is not None and vix_level >= 25.0)

    if spy_price > spy_ma50 and spy_ma50 > spy_ma200 and vol_calm:
        return MarketRegimeProfile(
            regime="BULL_OFFENSE",
            max_invested_pct=95.0,
            max_position_pct=35.0,
            target_annual_vol_pct=24.0,
            allow_defensive_bonds=False,
            summary="Confirmed Bull Market (SPY > 50d > 200d, calm vol) — Bull Offense active (95% invested in leaders).",
        )
    if spy_price <= spy_ma200 or vol_storm:
        return MarketRegimeProfile(
            regime="BEAR_DEFENSE",
            max_invested_pct=45.0,
            max_position_pct=20.0,
            target_annual_vol_pct=10.0,
            allow_defensive_bonds=True,
            summary="Bear / Storm Regime (SPY <= 200d or high vol) — Bear Defense active (55%+ cash & safe havens).",
        )
    return MarketRegimeProfile(
        regime="NORMAL_BALANCED",
        max_invested_pct=85.0,
        max_position_pct=25.0,
        target_annual_vol_pct=16.0,
        allow_defensive_bonds=True,
        summary="Normal / Choppy Market — Balanced 85% exposure with volatility sizing.",
    )


def evaluate_live_market_regime(vix_level: float | None = None) -> MarketRegimeProfile:
    """Fetch live SPY daily history to classify current market regime for Regime-Adaptive Autopilot."""
    try:
        df = fetch_live_ohlcv("SPY", interval="1d", period="2y", auto_adjust=True)
        close = df["close"].astype(float)
        if len(close) >= 200:
            spy_p = float(close.iloc[-1])
            ma50 = float(close.tail(50).mean())
            ma200 = float(close.tail(200).mean())
            lr = (close / close.shift(1)).dropna()
            import numpy as np

            vol20 = float(np.log(lr.tail(20)).std() * np.sqrt(252.0) * 100.0)
            return classify_market_regime(spy_p, ma50, ma200, vol20, vix_level=vix_level)
    except Exception:
        pass
    return MarketRegimeProfile(
        regime="NORMAL_BALANCED",
        max_invested_pct=85.0,
        max_position_pct=25.0,
        target_annual_vol_pct=16.0,
        allow_defensive_bonds=True,
        summary="Live SPY regime history unavailable — defaulting to Balanced 85% exposure.",
    )


@dataclass
class DriftGuardReport:
    status: str  # "WARMING_UP" | "HEALTHY" | "DRIFT_WARNING"
    graded_count: int
    hit_rate_pct: float | None
    band_80_pct: float | None
    size_multiplier: float
    summary: str


def evaluate_vix_regime() -> VixRegimeReport:
    """Fetch live CBOE VIX (^VIX) and 10Y Treasury Yield (^TNX) to classify market stress regime."""
    vix_val: float | None = None
    tnx_val: float | None = None
    try:
        vix_df = fetch_live_ohlcv("^VIX", interval="1d", period="1mo", auto_adjust=False)
        if not vix_df.empty:
            vix_val = float(vix_df["close"].iloc[-1])
    except Exception:
        pass
    try:
        tnx_df = fetch_live_ohlcv("^TNX", interval="1d", period="1mo", auto_adjust=False)
        if not tnx_df.empty:
            raw_tnx = float(tnx_df["close"].iloc[-1])
            tnx_val = raw_tnx / 10.0 if raw_tnx > 20.0 else raw_tnx
    except Exception:
        pass

    if vix_val is None:
        return VixRegimeReport(
            vix_level=None,
            tnx_yield_pct=round(tnx_val, 2) if tnx_val is not None else None,
            regime="NORMAL",
            size_multiplier=1.0,
            summary="Live VIX unavailable — using standard 1.0× sizing.",
        )

    if vix_val < 16.0:
        regime, mult = "CALM_BULL", 1.0
        desc = f"VIX {vix_val:.1f} (Calm market) — full 1.0× risk sizing allowed."
    elif vix_val < 22.0:
        regime, mult = "NORMAL", 1.0
        desc = f"VIX {vix_val:.1f} (Normal volatility) — standard 1.0× risk sizing."
    elif vix_val < 30.0:
        regime, mult = "ELEVATED_STRESS", 0.65
        desc = f"VIX {vix_val:.1f} (Elevated fear) — auto-trimming new position sizes to 0.65×."
    else:
        regime, mult = "CRISIS_MODE", 0.35
        desc = f"VIX {vix_val:.1f} (High-stress / panic regime!) — defensive 0.35× sizing cap active."

    return VixRegimeReport(
        vix_level=round(vix_val, 2),
        tnx_yield_pct=round(tnx_val, 2) if tnx_val is not None else None,
        regime=regime,
        size_multiplier=mult,
        summary=desc,
    )


def _is_first_friday(d: date) -> bool:
    return d.weekday() == 4 and 1 <= d.day <= 7


def _is_typical_cpi_window(d: date) -> bool:
    # US CPI is typically released Tue–Thu between the 10th and 15th of each month
    return d.weekday() in (1, 2, 3) and 10 <= d.day <= 15


def evaluate_macro_calendar_shield(ref_date: date | None = None) -> MacroShieldReport:
    """Check proximity to high-impact US macro events (FOMC, NFP Jobs Report, CPI window)."""
    today = ref_date or datetime.now(timezone.utc).date()
    events: list[str] = []
    high_impact = False
    caution = False

    for delta in range(0, 3):
        d = today + timedelta(days=delta)
        tag = "TODAY" if delta == 0 else (f"in {delta}d ({d.isoformat()})")
        if d in _FOMC_DATES:
            events.append(f"FOMC Rate Decision {tag}")
            if delta <= 1:
                high_impact = True
            else:
                caution = True
        if _is_first_friday(d):
            events.append(f"US Jobs Report (NFP) {tag}")
            if delta == 0:
                high_impact = True
            else:
                caution = True

    if _is_typical_cpi_window(today):
        events.append(f"Monthly US CPI Release Window ({today.isoformat()})")
        caution = True

    if high_impact:
        return MacroShieldReport(
            status="HIGH_IMPACT",
            size_multiplier=0.50,
            upcoming_events=events,
            summary=f"High-impact macro catalyst imminent ({'; '.join(events)}) — cutting new entry sizes by 50%.",
        )
    if caution:
        return MacroShieldReport(
            status="CAUTION",
            size_multiplier=0.80,
            upcoming_events=events,
            summary=f"Macro event ahead ({'; '.join(events)}) — applying 0.80× cautious sizing.",
        )
    return MacroShieldReport(
        status="CLEAR",
        size_multiplier=1.0,
        upcoming_events=[],
        summary="No imminent FOMC / NFP shock in the next 48 hours — normal 1.0× sizing.",
    )


def check_news_red_flags(ticker: str, max_items: int = 8) -> NewsShieldReport:
    """Scan recent Yahoo Finance news headlines for breaking negative shocks before buying."""
    sym = ticker.strip().upper()
    # Skip broad Treasury/Cash/Index ETFs where single-company scandal keywords are noisy
    if sym in ("SGOV", "BIL", "SHY", "IEF", "TLT", "BND"):
        return NewsShieldReport(
            ticker=sym,
            status="CLEAR",
            block_buy=False,
            size_multiplier=1.0,
            flagged_headlines=[],
            summary="Defensive/Bond ETF — no single-company news risk.",
        )

    try:
        raw_news = yf.Ticker(sym).news or []
    except Exception:
        return NewsShieldReport(
            ticker=sym,
            status="UNAVAILABLE",
            block_buy=False,
            size_multiplier=1.0,
            flagged_headlines=[],
            summary="Live news feed unavailable — proceeding with price guardrails only.",
        )

    flagged: list[str] = []
    pos_hits = 0
    for item in raw_news[:max_items]:
        title = ""
        if isinstance(item, dict):
            content = item.get("content")
            if isinstance(content, dict):
                title = str(content.get("title") or "")
            else:
                title = str(item.get("title") or "")
        low = title.lower()
        if not low:
            continue
        if any(kw in low for kw in _RED_FLAG_KEYWORDS):
            flagged.append(title)
        elif any(kw in low for kw in _POSITIVE_KEYWORDS):
            pos_hits += 1

    if len(flagged) >= 2:
        return NewsShieldReport(
            ticker=sym,
            status="RED_FLAG",
            block_buy=True,
            size_multiplier=0.0,
            flagged_headlines=flagged[:3],
            summary=f"BLOCKED NEW BUY: {len(flagged)} severe negative headlines detected ({flagged[0][:70]}...).",
        )
    if len(flagged) == 1:
        return NewsShieldReport(
            ticker=sym,
            status="RED_FLAG",
            block_buy=False,
            size_multiplier=0.50,
            flagged_headlines=flagged,
            summary=f"CAUTION (0.5× size): Negative headline detected ({flagged[0][:70]}...).",
        )
    if pos_hits >= 1:
        return NewsShieldReport(
            ticker=sym,
            status="POSITIVE",
            block_buy=False,
            size_multiplier=1.0,
            flagged_headlines=[],
            summary=f"Clean news flow ({pos_hits} positive catalyst headline(s)).",
        )
    return NewsShieldReport(
        ticker=sym,
        status="CLEAR",
        block_buy=False,
        size_multiplier=1.0,
        flagged_headlines=[],
        summary="No breaking red-flag headlines detected.",
    )


def evaluate_model_drift_guard(ledger: LivePredictionLedger | None = None) -> DriftGuardReport:
    """Monitor LivePredictionLedger rolling accuracy and auto-cut risk if TimesFM drifts."""
    led = ledger or LivePredictionLedger()
    sc = led.get_scorecard()
    graded = int(sc.get("graded") or 0)
    hit = sc.get("hit_rate_pct")
    band80 = sc.get("band_80_pct")

    if graded < 10:
        return DriftGuardReport(
            status="WARMING_UP",
            graded_count=graded,
            hit_rate_pct=None if hit is None else float(hit),
            band_80_pct=None if band80 is None else float(band80),
            size_multiplier=1.0,
            summary=f"Warming up ({graded}/10 graded predictions logged) — standard 1.0× sizing.",
        )

    hit_f = float(hit) if hit is not None else 50.0
    band_f = float(band80) if band80 is not None else 80.0
    if hit_f < 45.0 or band_f < 60.0:
        return DriftGuardReport(
            status="DRIFT_WARNING",
            graded_count=graded,
            hit_rate_pct=hit_f,
            band_80_pct=band_f,
            size_multiplier=0.50,
            summary=(
                f"DRIFT DETECTED across {graded} graded forecasts (Hit Rate {hit_f:.1f}%, 80% Band {band_f:.1f}%) — "
                f"auto-shrinking all new position sizes to 0.50× until accuracy recovers."
            ),
        )
    return DriftGuardReport(
        status="HEALTHY",
        graded_count=graded,
        hit_rate_pct=hit_f,
        band_80_pct=band_f,
        size_multiplier=1.0,
        summary=f"Model calibrated across {graded} graded predictions (Hit Rate {hit_f:.1f}%, 80% Band {band_f:.1f}%).",
    )
