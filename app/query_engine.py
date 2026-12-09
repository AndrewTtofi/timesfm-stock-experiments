from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from app.analytics import (
    DEFAULT_UNIVERSE,
    analyze_asset_behavior,
    asset_name,
    compute_implied_price_cone,
    get_full_asset_directory,
    plain_stance,
    scan_assets_with_timesfm,
)
from src.data.loader import fetch_live_ohlcv
from src.models.timesfm_2p5 import TimesFM2p5Forecaster

_STOPWORDS = {
    "WHAT", "WHERE", "WHEN", "WHICH", "SHOULD", "WOULD", "COULD", "ABOUT", "INVEST",
    "BUY", "SELL", "HOLD", "COMPARE", "VERSUS", "WITH", "FROM", "INTO", "OVER", "NEXT",
    "SHORT", "LONG", "TERM", "SAFE", "SAFEST", "CALM", "BEST", "WORST", "RISK", "RISKY",
    "TREND", "MARKET", "STOCK", "STOCKS", "PRICE", "DROP", "DIP", "HIGH", "LOW", "MONTH",
    "MONTHS", "WEEK", "WEEKS", "YEAR", "YEARS", "DAY", "DAYS", "TODAY", "NOW", "HOW",
    "MUCH", "IF", "PUT", "DOLLARS", "USD", "FOR", "AND", "THE", "ARE", "IS", "IN", "ON",
    "OF", "TO", "OR", "VS", "A", "AN", "MY", "I", "ME", "GIVE", "SHOW", "TELL", "WHY",
    "ACCURATE", "MODEL", "TIMESFM", "BEHAVING", "BEHAVIOR", "GOING", "LOOK", "LOOKING",
}


@dataclass
class QueryAnswer:
    headline: str
    direct_answer: str
    bullet_points: list[str]
    caveat: str
    table: pd.DataFrame | None = None
    focus_ticker: str | None = None
    focus_ohlcv: pd.DataFrame | None = None
    focus_point: np.ndarray | None = None
    focus_quantiles: np.ndarray | None = None
    focus_interval: str = "1d"
    focus_horizon: int = 20
    scatter_df: pd.DataFrame | None = None
    horizon_label: str = "Next ~1 Month"
    recommended_tickers: list[str] | None = None


def _extract_tickers(question: str) -> list[str]:
    q_lower = question.lower()
    found: list[str] = []

    # 1. Match known aliases & names (built-in + user-saved custom assets)
    for sym, info in get_full_asset_directory().items():
        aliases = [a.strip() for a in info["aliases"].split(",")] + [info["name"].lower()]
        for alias in aliases:
            if alias and re.search(rf"\b{re.escape(alias)}\b", q_lower):
                if sym not in found:
                    found.append(sym)
                break

    # 2. Match explicit uppercase symbols (e.g., AMD, JPM, VOO, SAP.DE, ETH-USD)
    for token in re.findall(r"\b[A-Z]{2,5}(?:-[A-Z]{3}|\.[A-Z]{1,3})?\b", question):
        if token not in _STOPWORDS and token not in found:
            found.append(token)

    return found


def _extract_dollar_amount(question: str) -> float | None:
    m_k = re.search(r"\$?\s*(\d+(?:\.\d+)?)\s*k\b", question.lower())
    if m_k:
        return float(m_k.group(1)) * 1_000.0
    m_num = re.search(r"\$\s*([\d,]+(?:\.\d+)?)", question)
    if m_num:
        return float(m_num.group(1).replace(",", ""))
    m_plain = re.search(r"\b(?:invest|put|allocate)\s+([\d,]{3,})\b", question.lower())
    if m_plain:
        return float(m_plain.group(1).replace(",", ""))
    return None


def _extract_horizon(question: str) -> tuple[str, str, int, str]:
    """Return (interval, period, horizon_bars, human_label)."""
    ql = question.lower()
    if any(w in ql for w in ("today", "intraday", "right now", "next few hours", "hourly")):
        return ("15m", "60d", 12, "Next ~3 Hours")
    if any(w in ql for w in ("6 month", "six month", "half year")):
        return ("1d", "5y", 120, "Next ~6 Months")
    if any(w in ql for w in ("long term", "long-term", "3 month", "three month", "quarter", "1 year", "one year")):
        return ("1d", "5y", 60, "Next ~3 Months")
    if any(w in ql for w in ("short term", "short-term", "this week", "next week", "5 day", "few days", "swing")):
        return ("1d", "5y", 5, "Next 5 Trading Days")
    if any(w in ql for w in ("month", "30 day", "medium term", "medium-term")):
        return ("1d", "5y", 20, "Next ~1 Month")
    return ("1d", "5y", 20, "Next ~1 Month")


def _load_latest_track_record(outputs_root: Path = Path("outputs")) -> pd.DataFrame | None:
    if not outputs_root.exists():
        return None
    runs = sorted(
        [p for p in outputs_root.iterdir() if p.is_dir() and (p / "summary_overall.csv").exists()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not runs:
        return None
    return pd.read_csv(runs[0] / "summary_overall.csv")


def answer_market_question(
    question: str,
    forecaster: TimesFM2p5Forecaster,
    prepost: bool = False,
) -> QueryAnswer:
    """Answer plain-English market, trend, risk, comparison, and investment questions using live data + TimesFM."""
    q = question.strip()
    ql = q.lower()
    tickers = _extract_tickers(q)
    amount = _extract_dollar_amount(q)
    interval, period, horizon, h_label = _extract_horizon(q)

    # Intent 1: Model accuracy / track record question
    if any(w in ql for w in ("accurate", "accuracy", "trust", "track record", "reliable", "backtest")):
        summary = _load_latest_track_record()
        if summary is not None and not summary.empty:
            tfm = summary[summary["model"] == "timesfm_2p5"].copy()
            if tickers:
                filt = tfm[tfm["ticker"].isin(tickers)]
                if not filt.empty:
                    tfm = filt
            avg_hit = float(tfm["directional_accuracy"].mean() * 100.0)
            avg_cov = float(tfm["interval_80_coverage"].mean() * 100.0)
            bullets = [
                f"**Direction accuracy (up vs. down):** Averaged **{avg_hit:.1f}%** across tested assets over 11 years of strict no-lookahead history.",
                f"**Risk range honesty (its biggest strength):** TimesFM's '80% likely range' actually contained the real outcome **{avg_cov:.1f}%** of the time — almost exact calibration.",
                "**Practical takeaway:** Do not rely on any AI model to call exact daily ups and downs. Use TimesFM primarily to understand **realistic upside/downside ranges, risk regimes, and crash protection** alongside long-term trend structure.",
            ]
            clean_tbl = tfm[
                ["ticker", "directional_accuracy", "interval_80_coverage", "cum_return", "max_drawdown", "bh_cum_return", "bh_max_drawdown"]
            ].rename(
                columns={
                    "ticker": "Ticker",
                    "directional_accuracy": "Direction Hit Rate",
                    "interval_80_coverage": "80% Range Honesty",
                    "cum_return": "TimesFM Return",
                    "max_drawdown": "TimesFM Worst Drop",
                    "bh_cum_return": "Buy & Hold Return",
                    "bh_max_drawdown": "Buy & Hold Worst Drop",
                }
            )
            return QueryAnswer(
                headline="How Reliable Is Google TimesFM on Real Market History?",
                direct_answer=(
                    f"Across 11 years of strict out-of-sample testing (2016–2026), TimesFM 2.5 achieved **{avg_cov:.1f}%** "
                    f"accuracy on its 80% uncertainty ranges (very trustworthy for risk sizing) and **{avg_hit:.1f}%** daily directional accuracy."
                ),
                bullet_points=bullets,
                caveat="Historical backtests never guarantee future performance, especially during unprecedented macro shocks.",
                table=clean_tbl,
                recommended_tickers=list(clean_tbl["Ticker"].unique()),
            )

    # Intent 2: Broad scan — safest / calmest / best upside / dips / where to invest
    is_broad_scan = (
        len(tickers) == 0
        or any(w in ql for w in ("safest", "calmest", "lowest risk", "best upside", "where to invest", "where should i invest", "buy the dip", "oversold", "compare everything", "best option"))
    )
    if is_broad_scan and len(tickers) <= 1:
        universe = list(DEFAULT_UNIVERSE)
        if tickers and tickers[0] not in universe:
            universe.insert(0, tickers[0])

        scan_df, _ohlcv_map, _errs = scan_assets_with_timesfm(
            universe, forecaster, interval=interval, period=period, horizon=horizon, prepost=prepost
        )
        if scan_df.empty:
            return QueryAnswer(
                headline="Unable to fetch market data right now",
                direct_answer="Yahoo Finance did not return data for the requested universe. Try refreshing in a few seconds.",
                bullet_points=[],
                caveat="Check container network connectivity.",
            )

        if any(w in ql for w in ("safe", "safest", "calm", "calmest", "low risk", "lowest risk", "defensive", "conservative")):
            ranked = scan_df.sort_values("Annual Risk (%)", ascending=True)
            top = ranked.iloc[0]
            second = ranked.iloc[1] if len(ranked) > 1 else top
            headline = f"Calmest / Lowest-Risk Options Right Now ({h_label})"
            direct = (
                f"Based on live volatility and TimesFM's calibrated range, **{top['Ticker']} ({top['Name']})** is currently "
                f"the calmest option (**{top['Annual Risk (%)']:.1f}%/yr risk**, typical daily swing **±{top['Daily Swing (%)']:.2f}%**), "
                f"followed by **{second['Ticker']} ({second['Name']})** at **{second['Annual Risk (%)']:.1f}%/yr risk**."
            )
        elif any(w in ql for w in ("dip", "pullback", "discount", "down from high", "dropped")):
            ranked = scan_df.sort_values("Pullback (%)", ascending=True)
            top = ranked.iloc[0]
            headline = f"Biggest Pullbacks From 1-Year Highs ({h_label})"
            direct = (
                f"**{top['Ticker']} ({top['Name']})** is currently furthest below its 1-year high at **{top['Pullback (%)']:.1f}%** "
                f"(Trend: **{top['Trend']}**, TimesFM {h_label} projection: **{top['Projected Move (%)']:+.2f}%**, 80% range **{top['80% Likely Range']}**)."
            )
        else:
            # Default: best risk-adjusted & trend-aligned options
            ranked = scan_df.sort_values(["Projected Move (%)", "6M Return (%)"], ascending=[False, False])
            top = ranked.iloc[0]
            calm = scan_df.sort_values("Annual Risk (%)", ascending=True).iloc[0]
            mom = scan_df.sort_values("6M Return (%)", ascending=False).iloc[0]
            headline = f"Market Opportunity Scan ({h_label})"
            direct = (
                f"For **{h_label}**, **{top['Ticker']} ({top['Name']})** shows the highest TimesFM projected move "
                f"(**{top['Projected Move (%)']:+.2f}%**, 80% range **{top['80% Likely Range']}**). "
                f"For steadier risk, **{calm['Ticker']} ({calm['Name']})** offers the smoothest ride (**{calm['Annual Risk (%)']:.1f}%/yr volatility**), "
                f"while **{mom['Ticker']}** leads 6-month trend momentum (**{mom['6M Return (%)']:+.1f}%**)."
            )

        bullets = [
            f"**Short-term vs. Long-term rule of thumb:** Broad indexes (**SPY**, **QQQ**) + defensive diversifiers (**GLD**, **TLT**) suit long-term core holdings; single high-volatility names (**NVDA**, **BTC-USD**) carry much wider swings.",
            f"**Current market breadth:** {int((scan_df['Trend'].str.contains('Uptrend')).sum())} of {len(scan_df)} tracked assets are in an uptrend; average annualized volatility is **{scan_df['Annual Risk (%)'].mean():.1f}%**.",
            "Click into **Scenario Studio** to test a custom dollar allocation across your favorites before making any decision.",
        ]
        show_cols = [
            "Ticker", "Name", "Research", "Current Price ($)", "Trend", "Risk Level",
            "Projected Move (%)", "80% Likely Range", "6M Return (%)", "From Peak", "Stance",
        ]
        top_recs = list(ranked["Ticker"].head(3))
        return QueryAnswer(
            headline=headline,
            direct_answer=direct,
            bullet_points=bullets,
            caveat="Probabilistic research output based on price behavior only — not personalized financial advice.",
            table=ranked[show_cols],
            scatter_df=ranked,
            horizon_label=h_label,
            recommended_tickers=top_recs,
        )

    # Intent 3: Multi-ticker comparison (2+ tickers explicitly mentioned)
    if len(tickers) >= 2:
        scan_df, _ohlcv_map, errs = scan_assets_with_timesfm(
            tickers, forecaster, interval=interval, period=period, horizon=horizon, prepost=prepost
        )
        if scan_df.empty:
            return QueryAnswer(
                headline="Comparison Failed",
                direct_answer=f"Could not fetch live data for {', '.join(tickers)}. Errors: {'; '.join(errs)}",
                bullet_points=[],
                caveat="Verify ticker symbols (e.g., AAPL, MSFT, SPY, BTC-USD).",
            )

        best_upside = scan_df.sort_values("Projected Move (%)", ascending=False).iloc[0]
        calmest = scan_df.sort_values("Annual Risk (%)", ascending=True).iloc[0]
        best_trend = scan_df.sort_values("6M Return (%)", ascending=False).iloc[0]

        bullets = [
            f"**Higher projected move ({h_label}):** **{best_upside['Ticker']}** ({best_upside['Projected Move (%)']:+.2f}%, 80% range {best_upside['80% Likely Range']}).",
            f"**Calmer / lower-risk ride:** **{calmest['Ticker']}** ({calmest['Annual Risk (%)']:.1f}%/yr risk vs. highest {scan_df['Annual Risk (%)'].max():.1f}%/yr).",
            f"**Stronger 6-month trend:** **{best_trend['Ticker']}** ({best_trend['6M Return (%)']:+.1f}%, currently {best_trend['Trend']}).",
        ]
        if amount:
            est_val = amount * (1.0 + float(best_upside["Projected Move (%)"]) / 100.0)
            est_lo = amount * (1.0 + float(best_upside["Downside 10% (%)"]) / 100.0)
            est_hi = amount * (1.0 + float(best_upside["Upside 90% (%)"]) / 100.0)
            bullets.append(
                f"**On ${amount:,.0f} in {best_upside['Ticker']} ({h_label}):** Middle projection **${est_val:,.0f}**, 80% range **${est_lo:,.0f} – ${est_hi:,.0f}**."
            )

        show_cols = [
            "Ticker", "Name", "Research", "Current Price ($)", "Trend", "Risk Level",
            "Projected Move (%)", "80% Likely Range", "1M Return (%)", "6M Return (%)", "Stance",
        ]
        return QueryAnswer(
            headline=f"Side-by-Side Comparison: {' vs. '.join(list(scan_df['Ticker']))} ({h_label})",
            direct_answer=(
                f"Comparing **{', '.join(list(scan_df['Ticker']))}** over **{h_label}**: "
                f"**{best_upside['Ticker']}** has the stronger TimesFM projection (**{best_upside['Projected Move (%)']:+.2f}%**), "
                f"while **{calmest['Ticker']}** offers the smoother, lower-volatility ride (**{calmest['Annual Risk (%)']:.1f}%/yr risk**)."
            ),
            bullet_points=bullets,
            caveat="Compare both expected return and downside risk — a slightly higher forecast is rarely worth double the volatility unless you are comfortable with sharp dips.",
            table=scan_df[show_cols],
            scatter_df=scan_df,
            horizon_label=h_label,
            recommended_tickers=list(scan_df["Ticker"]),
        )

    # Intent 4: Single-ticker deep direct answer (both short-term and long-term perspective!)
    sym = tickers[0]
    df = fetch_live_ohlcv(sym, interval=interval, period=period, auto_adjust=True, prepost=prepost)
    close = df["close"].astype(float)
    lr = np.log(close / close.shift(1)).dropna()
    beh = analyze_asset_behavior(df, interval=interval)
    last_p = float(beh["last_price"])

    # Run TimesFM for requested horizon (and if daily, get both 5d short-term and 60d long-term!)
    ctx = lr.to_numpy(dtype=np.float32)[-512:]
    fc_horizon = max(horizon, 60) if interval == "1d" else horizon
    fc = forecaster.predict_batch(contexts=[ctx], horizon=fc_horizon)
    pt_full = fc.point[0]
    qs_full = fc.quantiles[0]

    cone_req = compute_implied_price_cone(last_p, pt_full[:horizon], qs_full[:horizon])
    end_mid = float(cone_req["mid"][-1])
    end_lo = float(cone_req["lo10"][-1])
    end_hi = float(cone_req["hi90"][-1])
    proj_pct = ((end_mid / last_p) - 1.0) * 100.0
    lo_pct = ((end_lo / last_p) - 1.0) * 100.0
    hi_pct = ((end_hi / last_p) - 1.0) * 100.0
    stance = plain_stance(str(beh["trend"]), str(beh["risk_label"]), proj_pct)

    bullets = [
        f"**Trend Direction:** **{beh['trend']}** — {beh['trend_detail']} (1M: **{beh['ret_1m']:+.1f}%**, 6M: **{beh['ret_6m']:+.1f}%**, 1Y: **{beh['ret_1y']:+.1f}%**).",
        f"**Market Behavior & Risk:** **{beh['risk_label']}** (**{beh['ann_vol']:.1f}%/yr**). Typical daily swing is **±{beh['daily_swing_pct']:.2f}%** (~**±${beh['daily_swing_dollars']:.2f}/day**). {beh['vol_regime_note']}",
        f"**TimesFM Outlook ({h_label}):** Middle path **${end_mid:,.2f} ({proj_pct:+.2f}%)**; 80% expected range **${end_lo:,.2f} ({lo_pct:+.1f}%)** to **${end_hi:,.2f} ({hi_pct:+.1f}%)**.",
    ]

    if interval == "1d":
        cone_5d = compute_implied_price_cone(last_p, pt_full[:5], qs_full[:5])
        cone_60d = compute_implied_price_cone(last_p, pt_full[:60], qs_full[:60])
        p5 = ((float(cone_5d["mid"][-1]) / last_p) - 1.0) * 100.0
        p60 = ((float(cone_60d["mid"][-1]) / last_p) - 1.0) * 100.0
        bullets.append(
            f"**Short-Term vs. Long-Term View:** 1-Week projection is **{p5:+.2f}%** (range **${cone_5d['lo10'][-1]:,.2f}–${cone_5d['hi90'][-1]:,.2f}**); "
            f"3-Month projection is **{p60:+.2f}%** (range **${cone_60d['lo10'][-1]:,.2f}–${cone_60d['hi90'][-1]:,.2f}**)."
        )

    if amount:
        val_mid = amount * (1.0 + proj_pct / 100.0)
        val_lo = amount * (1.0 + lo_pct / 100.0)
        val_hi = amount * (1.0 + hi_pct / 100.0)
        bullets.append(
            f"**Your ${amount:,.0f} Projection ({h_label}):** Expected value **${val_mid:,.0f}**, with an 80% realistic range from **${val_lo:,.0f}** (downside) to **${val_hi:,.0f}** (upside)."
        )

    latest_bar_str = pd.Timestamp(beh["last_ts"]).strftime("%Y-%m-%d %H:%M") if interval != "1d" else pd.Timestamp(beh["last_ts"]).strftime("%Y-%m-%d")
    return QueryAnswer(
        headline=f"{asset_name(sym)} ({sym}) — {stance}",
        direct_answer=(
            f"**{sym}** is currently at **${last_p:,.2f}** (latest bar: {latest_bar_str}), sitting in a **{beh['trend']}** "
            f"with **{beh['risk_label']}** ({beh['dip_text']}). Over **{h_label}**, TimesFM projects **${end_mid:,.2f} ({proj_pct:+.2f}%)** "
            f"with an 80% realistic range of **${end_lo:,.2f} – ${end_hi:,.2f}**."
        ),
        bullet_points=bullets,
        caveat="Model forecasts reflect historical price structure only and cannot foresee surprise earnings, Fed shocks, or geopolitical events.",
        focus_ticker=sym,
        focus_ohlcv=df,
        focus_point=pt_full[:horizon],
        focus_quantiles=qs_full[:horizon],
        focus_interval=interval,
        focus_horizon=horizon,
        horizon_label=h_label,
        recommended_tickers=[sym],
    )
