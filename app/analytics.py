from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from src.data.loader import fetch_live_ohlcv
from src.models.timesfm_2p5 import TimesFM2p5Forecaster

CUSTOM_ASSETS_PATH = Path("data/custom_assets.json")

ASSET_DIRECTORY: dict[str, dict[str, str]] = {
    # --- US Broad Market Indexes ---
    "SPY": {
        "name": "SPDR S&P 500 ETF",
        "category": "US Broad Market",
        "aliases": "s&p,sp500,s&p 500,us market,spy",
        "description": "Tracks the 500 largest US public companies (Apple, Microsoft, Nvidia, Amazon, etc.) — the primary benchmark for the overall US stock market.",
    },
    "VOO": {
        "name": "Vanguard S&P 500 ETF",
        "category": "US Broad Market",
        "aliases": "vanguard s&p,voo",
        "description": "Low-cost Vanguard ETF tracking the S&P 500 index of 500 largest US companies.",
    },
    "VTI": {
        "name": "Vanguard Total US Stock Market ETF",
        "category": "US Broad Market",
        "aliases": "total market,vti",
        "description": "Covers nearly the entire US equity market (large, mid, and small-cap stocks combined).",
    },
    "QQQ": {
        "name": "Invesco Nasdaq 100 ETF",
        "category": "US Broad Market",
        "aliases": "nasdaq,tech index,qqq",
        "description": "Tracks the 100 largest non-financial companies on the Nasdaq — heavily weighted toward US technology and AI leaders.",
    },
    "DIA": {
        "name": "SPDR Dow Jones Industrial ETF",
        "category": "US Broad Market",
        "aliases": "dow,dow jones,dia",
        "description": "Tracks the 30 iconic blue-chip US companies in the Dow Jones Industrial Average.",
    },
    "IWM": {
        "name": "iShares Russell 2000 ETF",
        "category": "US Broad Market",
        "aliases": "russell,small cap,small caps,iwm",
        "description": "Tracks 2,000 smaller US companies — tends to swing more than large caps and is sensitive to US growth and interest rates.",
    },
    # --- Mega-Cap Tech & AI ---
    "AAPL": {
        "name": "Apple Inc.",
        "category": "Tech & AI Leaders",
        "aliases": "apple,aapl",
        "description": "Global consumer technology giant behind iPhone, Mac, iPad, and Apple Services.",
    },
    "MSFT": {
        "name": "Microsoft Corp.",
        "category": "Tech & AI Leaders",
        "aliases": "microsoft,msft",
        "description": "Enterprise software, Azure cloud infrastructure, and AI leader.",
    },
    "NVDA": {
        "name": "NVIDIA Corp.",
        "category": "Tech & AI Leaders",
        "aliases": "nvidia,nvda,chips",
        "description": "Leading designer of AI data-center GPUs and accelerated computing chips; high growth with higher price swings.",
    },
    "AMZN": {
        "name": "Amazon.com Inc.",
        "category": "Tech & AI Leaders",
        "aliases": "amazon,amzn",
        "description": "Global e-commerce and AWS cloud computing leader.",
    },
    "GOOGL": {
        "name": "Alphabet Inc.",
        "category": "Tech & AI Leaders",
        "aliases": "google,alphabet,googl,goog",
        "description": "Parent company of Google Search, YouTube, Android, and Google Cloud.",
    },
    "META": {
        "name": "Meta Platforms",
        "category": "Tech & AI Leaders",
        "aliases": "meta,facebook",
        "description": "Parent company of Facebook, Instagram, WhatsApp, and AI/VR platforms.",
    },
    "TSLA": {
        "name": "Tesla Inc.",
        "category": "Tech & AI Leaders",
        "aliases": "tesla,tsla",
        "description": "Electric vehicle, battery storage, and autonomy/robotics company; historically very volatile.",
    },
    "AVGO": {
        "name": "Broadcom Inc.",
        "category": "Tech & AI Leaders",
        "aliases": "broadcom,avgo",
        "description": "Major semiconductor and infrastructure software company powering AI networking and custom silicon.",
    },
    "AMD": {
        "name": "Advanced Micro Devices",
        "category": "Tech & AI Leaders",
        "aliases": "amd",
        "description": "CPU and AI GPU semiconductor designer competing in data centers and PCs.",
    },
    "TSM": {
        "name": "Taiwan Semiconductor (TSMC)",
        "category": "Tech & AI Leaders",
        "aliases": "tsmc,tsm,taiwan semiconductor",
        "description": "World's largest contract chip foundry manufacturing advanced chips for Apple, Nvidia, and AMD.",
    },
    "SMH": {
        "name": "VanEck Semiconductor ETF",
        "category": "Tech & AI Leaders",
        "aliases": "semiconductors,smh",
        "description": "Basket of the 25 largest global semiconductor companies (Nvidia, TSMC, Broadcom, ASML, AMD).",
    },
    "NFLX": {
        "name": "Netflix Inc.",
        "category": "Tech & AI Leaders",
        "aliases": "netflix,nflx",
        "description": "Global streaming entertainment leader.",
    },
    "PLTR": {
        "name": "Palantir Technologies",
        "category": "Tech & AI Leaders",
        "aliases": "palantir,pltr",
        "description": "Enterprise and defense AI data-analytics software company; high growth and high volatility.",
    },
    # --- US Sector ETFs ---
    "XLK": {
        "name": "Technology Select Sector ETF",
        "category": "US Sectors",
        "aliases": "xlk,tech sector",
        "description": "S&P 500 technology sector ETF (Apple, Microsoft, Nvidia, Broadcom).",
    },
    "XLF": {
        "name": "Financial Select Sector ETF",
        "category": "US Sectors",
        "aliases": "banks,financials,xlf",
        "description": "Basket of major US banks, insurers, and payment networks (JPMorgan, Berkshire, Visa).",
    },
    "XLV": {
        "name": "Health Care Select Sector ETF",
        "category": "US Sectors",
        "aliases": "healthcare,pharma,xlv",
        "description": "Defensive basket of major US healthcare, pharma, and biotech firms (Eli Lilly, UnitedHealth, J&J).",
    },
    "XLE": {
        "name": "Energy Select Sector ETF",
        "category": "US Sectors",
        "aliases": "energy,oil,xle",
        "description": "Basket of major US oil, gas, and energy companies (ExxonMobil, Chevron).",
    },
    "XLI": {
        "name": "Industrial Select Sector ETF",
        "category": "US Sectors",
        "aliases": "industrials,xli",
        "description": "US aerospace, defense, machinery, and logistics leaders (GE, Caterpillar, Uber).",
    },
    "XLP": {
        "name": "Consumer Staples Select ETF",
        "category": "US Sectors",
        "aliases": "staples,defensive stocks,xlp",
        "description": "Everyday essentials (Costco, Procter & Gamble, Walmart, Coca-Cola) — historically steadier in recessions.",
    },
    "XLY": {
        "name": "Consumer Discretionary ETF",
        "category": "US Sectors",
        "aliases": "discretionary,retail,xly",
        "description": "Consumer spending stocks (Amazon, Tesla, Home Depot, McDonald's).",
    },
    "XLU": {
        "name": "Utilities Select Sector ETF",
        "category": "US Sectors",
        "aliases": "utilities,power,xlu",
        "description": "US electric and power utilities — dividend-paying and tied to AI data-center power demand.",
    },
    "XLRE": {
        "name": "Real Estate Select Sector ETF",
        "category": "US Sectors",
        "aliases": "real estate,reits,xlre",
        "description": "US commercial, data-center, and residential REITs; sensitive to interest rates.",
    },
    # --- Blue-Chip Value & Dividends ---
    "BRK-B": {
        "name": "Berkshire Hathaway (Class B)",
        "category": "Blue-Chip & Dividends",
        "aliases": "berkshire,buffett,brk",
        "description": "Diversified conglomerate run by Berkshire Hathaway owning insurance, rail, energy, and blue-chip equities.",
    },
    "JPM": {
        "name": "JPMorgan Chase & Co.",
        "category": "Blue-Chip & Dividends",
        "aliases": "jpmorgan,jp morgan,jpm",
        "description": "Largest US bank across consumer banking, investment banking, and asset management.",
    },
    "V": {
        "name": "Visa Inc.",
        "category": "Blue-Chip & Dividends",
        "aliases": "visa",
        "description": "Global digital payments network earning fees on card and cross-border transactions.",
    },
    "LLY": {
        "name": "Eli Lilly and Co.",
        "category": "Blue-Chip & Dividends",
        "aliases": "eli lilly,lilly,lly",
        "description": "Major pharmaceutical company leading in metabolic/GLP-1 and oncology treatments.",
    },
    "COST": {
        "name": "Costco Wholesale Corp.",
        "category": "Blue-Chip & Dividends",
        "aliases": "costco,cost",
        "description": "Membership-based warehouse retailer known for consistent revenue and customer loyalty.",
    },
    "WMT": {
        "name": "Walmart Inc.",
        "category": "Blue-Chip & Dividends",
        "aliases": "walmart,wmt",
        "description": "World's largest retailer spanning groceries, general merchandise, and e-commerce.",
    },
    "JNJ": {
        "name": "Johnson & Johnson",
        "category": "Blue-Chip & Dividends",
        "aliases": "johnson,jnj",
        "description": "Defensive healthcare giant focused on pharmaceuticals and medical devices with a long dividend history.",
    },
    "KO": {
        "name": "The Coca-Cola Company",
        "category": "Blue-Chip & Dividends",
        "aliases": "coca cola,coke,ko",
        "description": "Global beverage leader and classic low-volatility dividend stock.",
    },
    "XOM": {
        "name": "Exxon Mobil Corp.",
        "category": "Blue-Chip & Dividends",
        "aliases": "exxon,xom",
        "description": "Integrated global oil, gas, and refining major.",
    },
    "SCHD": {
        "name": "Schwab US Dividend Equity ETF",
        "category": "Blue-Chip & Dividends",
        "aliases": "dividend,dividends,schd",
        "description": "Popular ETF holding 100 high-quality US dividend-paying companies.",
    },
    # --- International & European Markets ---
    "VXUS": {
        "name": "Vanguard Total International ETF",
        "category": "Europe & International",
        "aliases": "international,ex-us,vxus",
        "description": "Covers developed and emerging stock markets outside the United States.",
    },
    "VGK": {
        "name": "Vanguard FTSE Europe ETF",
        "category": "Europe & International",
        "aliases": "europe,european stocks,vgk",
        "description": "Broad basket of major European companies across the UK, France, Germany, Switzerland, and the Netherlands.",
    },
    "EEM": {
        "name": "iShares Emerging Markets ETF",
        "category": "Europe & International",
        "aliases": "emerging markets,eem",
        "description": "Tracks large and mid-cap stocks across emerging economies (China, India, Taiwan, Korea, Brazil).",
    },
    "EWJ": {
        "name": "iShares MSCI Japan ETF",
        "category": "Europe & International",
        "aliases": "japan,ewj",
        "description": "Broad basket of major Japanese corporations (Toyota, Sony, Mitsubishi, etc.).",
    },
    "ASML.AS": {
        "name": "ASML Holding (Amsterdam)",
        "category": "Europe & International",
        "aliases": "asml",
        "description": "Dutch semiconductor equipment monopoly producing EUV lithography machines required for leading-edge AI chips.",
    },
    "SAP.DE": {
        "name": "SAP SE (Germany)",
        "category": "Europe & International",
        "aliases": "sap",
        "description": "Europe's largest enterprise cloud and ERP software company.",
    },
    "MC.PA": {
        "name": "LVMH Moët Hennessy (Paris)",
        "category": "Europe & International",
        "aliases": "lvmh,louis vuitton",
        "description": "Global luxury goods powerhouse (Louis Vuitton, Dior, Tiffany, Moët & Chandon).",
    },
    "NVO": {
        "name": "Novo Nordisk (ADR)",
        "category": "Europe & International",
        "aliases": "novo nordisk,nvo",
        "description": "Danish pharmaceutical leader in diabetes and weight-management therapies.",
    },
    # --- Bonds & Cash Equivalents ---
    "SGOV": {
        "name": "iShares 0–3 Month Treasury ETF",
        "category": "Bonds & Cash",
        "aliases": "cash,t-bills,tbills,sgov",
        "description": "Ultra-short US Treasury bills — behaves like high-yield cash with minimal price fluctuation.",
    },
    "SHY": {
        "name": "iShares 1–3 Year Treasury ETF",
        "category": "Bonds & Cash",
        "aliases": "short bonds,shy",
        "description": "Short-term US government bonds offering low volatility and steady yield.",
    },
    "IEF": {
        "name": "iShares 7–10 Year Treasury ETF",
        "category": "Bonds & Cash",
        "aliases": "10 year treasury,ief",
        "description": "Medium-term US Treasury bonds — balances safety and interest-rate sensitivity.",
    },
    "TLT": {
        "name": "iShares 20+ Year Treasury ETF",
        "category": "Bonds & Cash",
        "aliases": "bonds,treasury,treasuries,tlt",
        "description": "Long-term US government Treasury bonds — rises sharply when long-term interest rates fall, but fluctuates more than short bonds.",
    },
    "BND": {
        "name": "Vanguard Total Bond Market ETF",
        "category": "Bonds & Cash",
        "aliases": "total bond,bnd",
        "description": "Broad investment-grade US bond market (Treasuries, mortgage-backed, and corporate bonds).",
    },
    "HYG": {
        "name": "iShares High Yield Corporate Bond",
        "category": "Bonds & Cash",
        "aliases": "high yield,junk bonds,hyg",
        "description": "Higher-yielding corporate credit — pays more interest than Treasuries but falls with equities during recessions.",
    },
    # --- Commodities & Inflation Hedges ---
    "GLD": {
        "name": "SPDR Gold Shares",
        "category": "Commodities & Hedges",
        "aliases": "gold,gld",
        "description": "Physically backed gold ETF tracking gold bullion prices — widely used as an inflation and crisis hedge.",
    },
    "SLV": {
        "name": "iShares Silver Trust",
        "category": "Commodities & Hedges",
        "aliases": "silver,slv",
        "description": "Tracks physical silver prices — combines precious-metal hedge traits with industrial solar/electronics demand.",
    },
    "USO": {
        "name": "United States Oil Fund",
        "category": "Commodities & Hedges",
        "aliases": "crude oil,uso",
        "description": "Tracks short-term WTI crude oil futures prices.",
    },
    "DBC": {
        "name": "Invesco Commodity Index ETF",
        "category": "Commodities & Hedges",
        "aliases": "commodities,dbc",
        "description": "Broad basket of energy, metals, and agricultural commodities.",
    },
    "TIP": {
        "name": "iShares TIPS Bond ETF",
        "category": "Commodities & Hedges",
        "aliases": "inflation bonds,tips,tip",
        "description": "US Treasury Inflation-Protected Securities whose principal adjusts upward with US CPI inflation.",
    },
    # --- Crypto (24/7) ---
    "BTC-USD": {
        "name": "Bitcoin (USD)",
        "category": "Crypto (24/7)",
        "aliases": "bitcoin,btc,crypto,btc-usd",
        "description": "Largest decentralized cryptocurrency; trades 24/7 globally with high volatility.",
    },
    "ETH-USD": {
        "name": "Ethereum (USD)",
        "category": "Crypto (24/7)",
        "aliases": "ethereum,eth,eth-usd",
        "description": "Leading smart-contract blockchain asset; trades 24/7 with high volatility.",
    },
    "SOL-USD": {
        "name": "Solana (USD)",
        "category": "Crypto (24/7)",
        "aliases": "solana,sol,sol-usd",
        "description": "High-throughput smart-contract blockchain token; trades 24/7 with very high volatility.",
    },
    "COIN": {
        "name": "Coinbase Global Inc.",
        "category": "Crypto (24/7)",
        "aliases": "coinbase,coin",
        "description": "Largest publicly traded US cryptocurrency exchange; moves closely with crypto market cycles.",
    },
}

DEFAULT_UNIVERSE: list[str] = ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "GLD", "TLT", "IWM", "BTC-USD"]


def load_custom_assets() -> dict[str, dict[str, str]]:
    """Load user-saved custom assets from local data/custom_assets.json."""
    if not CUSTOM_ASSETS_PATH.exists():
        return {}
    try:
        raw = json.loads(CUSTOM_ASSETS_PATH.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {str(k).upper(): v for k, v in raw.items() if isinstance(v, dict)}
    except Exception:
        pass
    return {}


def save_custom_asset(
    symbol: str,
    name: str,
    category: str = "My Custom Assets",
    description: str | None = None,
) -> None:
    """Persist a searched or custom asset to local data/custom_assets.json."""
    sym = symbol.strip().upper()
    if not sym:
        return
    existing = load_custom_assets()
    existing[sym] = {
        "name": name.strip() or sym,
        "category": category,
        "aliases": f"{sym.lower()},{name.lower()}",
        "description": description
        or f"Custom added market security ({name} · {sym}). Use the research links for full fundamentals and news.",
    }
    CUSTOM_ASSETS_PATH.parent.mkdir(parents=True, exist_ok=True)
    CUSTOM_ASSETS_PATH.write_text(json.dumps(existing, indent=2), encoding="utf-8")


def get_full_asset_directory() -> dict[str, dict[str, str]]:
    """Merge built-in global catalog with user-added custom assets."""
    merged = dict(ASSET_DIRECTORY)
    for sym, info in load_custom_assets().items():
        if sym not in merged:
            merged[sym] = info
    return merged


def search_yahoo_symbols(query: str, max_results: int = 8) -> list[dict[str, str]]:
    """Live search across all global Yahoo Finance stocks, ETFs, indexes, bonds, and crypto."""
    q = query.strip()
    if not q:
        return []
    try:
        res = yf.Search(q, max_results=max_results)
        quotes = getattr(res, "quotes", None) or []
    except Exception:
        return []

    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in quotes:
        sym = str(item.get("symbol") or "").strip().upper()
        if not sym or sym in seen:
            continue
        seen.add(sym)
        name = str(item.get("shortname") or item.get("longname") or sym)
        qtype = str(item.get("quoteType") or "EQUITY")
        exch = str(item.get("exchDisp") or item.get("exchange") or "")
        out.append({"symbol": sym, "name": name, "type": qtype, "exchange": exch})
    return out


HORIZON_PRESETS: dict[str, dict[str, object]] = {
    "Live Intraday (~3 Hours · 15m bars)": {
        "interval": "15m",
        "period": "60d",
        "horizon": 12,
        "context": 256,
        "history_bars": 96,
        "short_label": "Next ~3 Hours",
        "days_equiv": 0.5,
    },
    "Short-Term (5 Trading Days / 1 Week)": {
        "interval": "1d",
        "period": "5y",
        "horizon": 5,
        "context": 256,
        "history_bars": 120,
        "short_label": "Next 1 Week",
        "days_equiv": 5.0,
    },
    "Medium-Term (20 Trading Days / ~1 Month)": {
        "interval": "1d",
        "period": "5y",
        "horizon": 20,
        "context": 512,
        "history_bars": 220,
        "short_label": "Next ~1 Month",
        "days_equiv": 20.0,
    },
    "Long-Term (60 Trading Days / ~3 Months)": {
        "interval": "1d",
        "period": "5y",
        "horizon": 60,
        "context": 512,
        "history_bars": 360,
        "short_label": "Next ~3 Months",
        "days_equiv": 60.0,
    },
    "Extended Long-Term (120 Trading Days / ~6 Months)": {
        "interval": "1d",
        "period": "5y",
        "horizon": 120,
        "context": 512,
        "history_bars": 500,
        "short_label": "Next ~6 Months",
        "days_equiv": 120.0,
    },
}


def asset_name(ticker: str) -> str:
    info = get_full_asset_directory().get(ticker.upper())
    return info["name"] if info else ticker.upper()


def asset_category(ticker: str) -> str:
    info = get_full_asset_directory().get(ticker.upper())
    return info["category"] if info else "Custom Equity / ETF"


def asset_description(ticker: str) -> str:
    info = get_full_asset_directory().get(ticker.upper())
    if info and "description" in info:
        return info["description"]
    return f"Publicly traded market security ({ticker.upper()}). Click the research links to view full company/fund profile, holdings, and news."


def asset_links(ticker: str) -> dict[str, str]:
    """Return direct external research URLs for any Yahoo Finance ticker."""
    sym = ticker.strip().upper()
    tv_sym = sym.replace("-USD", "USD").replace("^", "")
    return {
        "yahoo": f"https://finance.yahoo.com/quote/{sym}/",
        "google": f"https://www.google.com/finance/?q={sym}",
        "tradingview": f"https://www.tradingview.com/symbols/{tv_sym}/",
    }


def compute_implied_price_cone(
    last_price: float,
    point_log_ret: np.ndarray,
    quantiles_log_ret: np.ndarray,
) -> dict[str, np.ndarray]:
    """Convert TimesFM per-step log-return forecasts into cumulative dollar price envelopes."""
    q10 = quantiles_log_ret[:, 0]
    q20 = quantiles_log_ret[:, 1]
    q50 = quantiles_log_ret[:, 4]
    q80 = quantiles_log_ret[:, 7]
    q90 = quantiles_log_ret[:, 8]

    cum_point = np.cumsum(point_log_ret)
    up90 = np.sqrt(np.cumsum(np.maximum(q90 - q50, 0.0) ** 2))
    dn10 = np.sqrt(np.cumsum(np.maximum(q50 - q10, 0.0) ** 2))
    up80 = np.sqrt(np.cumsum(np.maximum(q80 - q50, 0.0) ** 2))
    dn20 = np.sqrt(np.cumsum(np.maximum(q50 - q20, 0.0) ** 2))

    return {
        "mid": last_price * np.exp(cum_point),
        "hi90": last_price * np.exp(cum_point + up90),
        "lo10": last_price * np.exp(cum_point - dn10),
        "hi80": last_price * np.exp(cum_point + up80),
        "lo20": last_price * np.exp(cum_point - dn20),
    }


def analyze_asset_behavior(ohlcv: pd.DataFrame, interval: str = "1d") -> dict[str, object]:
    """Summarize market trend, volatility regime, pullback, and momentum in plain language."""
    close = ohlcv["close"].astype(float)
    last_ts = pd.Timestamp(ohlcv.index[-1])
    last_price = float(close.iloc[-1])
    prev_price = float(close.iloc[-2]) if len(close) > 1 else last_price
    last_bar_pct = ((last_price / prev_price) - 1.0) * 100.0
    log_ret = np.log(close / close.shift(1)).dropna()

    if interval == "1d":
        ann_vol = float(log_ret.tail(20).std() * np.sqrt(252) * 100.0) if len(log_ret) >= 10 else 0.0
        vol_60d = float(log_ret.tail(60).std() * np.sqrt(252) * 100.0) if len(log_ret) >= 20 else ann_vol
        daily_swing_pct = float(log_ret.tail(20).std() * 100.0) if len(log_ret) >= 10 else 0.0
        ma20 = float(close.tail(20).mean()) if len(close) >= 20 else last_price
        ma50 = float(close.tail(50).mean()) if len(close) >= 50 else ma20
        ma200 = float(close.tail(200).mean()) if len(close) >= 200 else ma50
        ret_5d = ((last_price / float(close.iloc[-6])) - 1.0) * 100.0 if len(close) > 6 else last_bar_pct
        ret_1m = ((last_price / float(close.iloc[-21])) - 1.0) * 100.0 if len(close) > 21 else ret_5d
        ret_6m = ((last_price / float(close.iloc[-126])) - 1.0) * 100.0 if len(close) > 126 else ret_1m
        ret_1y = ((last_price / float(close.iloc[-252])) - 1.0) * 100.0 if len(close) > 252 else ret_6m
        peak_1y = float(close.tail(252).max())
    else:
        bars_per_day = {"1m": 390, "5m": 78, "15m": 26, "1h": 6.5}.get(interval, 26)
        ann_vol = float(log_ret.tail(60).std() * np.sqrt(252 * bars_per_day) * 100.0) if len(log_ret) >= 10 else 0.0
        vol_60d = ann_vol
        daily_swing_pct = ann_vol / np.sqrt(252)
        ma20 = float(close.tail(20).mean()) if len(close) >= 20 else last_price
        ma50 = float(close.tail(50).mean()) if len(close) >= 50 else ma20
        ma200 = float(close.tail(200).mean()) if len(close) >= 200 else ma50
        ret_5d = ((last_price / float(close.iloc[-min(len(close), 26)])) - 1.0) * 100.0
        ret_1m = ((last_price / float(close.iloc[0])) - 1.0) * 100.0
        ret_6m = ret_1m
        ret_1y = ret_1m
        peak_1y = float(close.max())

    pullback_pct = ((last_price / peak_1y) - 1.0) * 100.0

    if last_price > ma50 and ma50 > ma200 and ret_1m > 0:
        trend = "Strong Uptrend"
        trend_detail = "Trading above both its 50-bar medium-term and 200-bar long-term averages with positive momentum."
    elif last_price > ma200:
        trend = "Mild Uptrend"
        trend_detail = "Long-term upward structure remains intact, though recent momentum has moderated."
    elif last_price < ma50 and ma50 < ma200:
        trend = "Downtrend"
        trend_detail = "Trading below both medium-term and long-term averages, indicating sustained downward pressure."
    else:
        trend = "Sideways / Choppy"
        trend_detail = "Oscillating without a dominant directional trend; whipsaw risk is elevated."

    if ann_vol < 15.0:
        risk_label = "Low Volatility"
        risk_color = "#10B981"
    elif ann_vol < 28.0:
        risk_label = "Moderate Volatility"
        risk_color = "#38BDF8"
    else:
        risk_label = "High Volatility"
        risk_color = "#F43F5E"

    vol_ratio = (ann_vol / vol_60d) if vol_60d > 1e-6 else 1.0
    if vol_ratio > 1.25:
        vol_regime_note = "Volatility is currently elevated relative to its 3-month norm (larger swings than usual)."
    elif vol_ratio < 0.8:
        vol_regime_note = "Volatility is currently quieter than its 3-month norm (calm trading conditions)."
    else:
        vol_regime_note = "Volatility is in line with its typical 3-month behavior."

    if pullback_pct > -2.0:
        dip_text = "Near 1-Year High"
    elif pullback_pct > -8.0:
        dip_text = f"Minor Pullback ({pullback_pct:.1f}%)"
    elif pullback_pct > -15.0:
        dip_text = f"Correction Dip ({pullback_pct:.1f}%)"
    else:
        dip_text = f"Deep Drawdown ({pullback_pct:.1f}%)"

    return {
        "last_ts": last_ts,
        "last_price": last_price,
        "last_bar_pct": last_bar_pct,
        "ann_vol": ann_vol,
        "daily_swing_pct": daily_swing_pct,
        "daily_swing_dollars": last_price * (daily_swing_pct / 100.0),
        "ma20": ma20,
        "ma50": ma50,
        "ma200": ma200,
        "ret_5d": ret_5d,
        "ret_1m": ret_1m,
        "ret_6m": ret_6m,
        "ret_1y": ret_1y,
        "pullback_pct": pullback_pct,
        "trend": trend,
        "trend_detail": trend_detail,
        "risk_label": risk_label,
        "risk_color": risk_color,
        "vol_regime_note": vol_regime_note,
        "dip_text": dip_text,
    }


def plain_stance(trend: str, risk_label: str, proj_pct: float) -> str:
    if trend == "Strong Uptrend" and proj_pct >= 0 and risk_label != "High Volatility":
        return "Constructive · Steady Trend"
    if trend in ("Strong Uptrend", "Mild Uptrend") and proj_pct >= 0:
        return "Constructive · Higher Risk"
    if trend == "Downtrend" and proj_pct <= 0:
        return "Defensive · Wait for Stabilization"
    if proj_pct > 1.0 and trend in ("Sideways / Choppy", "Downtrend"):
        return "Opportunistic Rebound · Speculative"
    return "Neutral · Watchlist"


def scan_assets_with_timesfm(
    tickers: list[str],
    forecaster: TimesFM2p5Forecaster,
    interval: str = "1d",
    period: str = "5y",
    horizon: int = 20,
    context_len: int = 512,
    prepost: bool = False,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], list[str]]:
    """Fetch fresh market bars and run one batched GPU TimesFM forecast across tickers."""
    contexts: list[np.ndarray] = []
    meta_list: list[tuple[str, pd.DataFrame, dict[str, object]]] = []
    ohlcv_map: dict[str, pd.DataFrame] = {}
    errors: list[str] = []

    for sym in tickers:
        sym_u = sym.strip().upper()
        if not sym_u:
            continue
        try:
            df = fetch_live_ohlcv(sym_u, interval=interval, period=period, auto_adjust=True, prepost=prepost)
            close = df["close"].astype(float)
            lr = np.log(close / close.shift(1)).dropna()
            if len(lr) < 32:
                errors.append(f"{sym_u}: insufficient bars ({len(lr)})")
                continue
            beh = analyze_asset_behavior(df, interval=interval)
            contexts.append(lr.to_numpy(dtype=np.float32)[-context_len:])
            meta_list.append((sym_u, df, beh))
            ohlcv_map[sym_u] = df
        except Exception as exc:
            errors.append(f"{sym_u}: {exc}")

    if not contexts:
        return pd.DataFrame(), ohlcv_map, errors

    fc = forecaster.predict_batch(contexts=contexts, horizon=horizon)
    rows: list[dict[str, object]] = []
    for idx, (sym_u, _df, beh) in enumerate(meta_list):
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
        upside_downside = max(hi_pct, 0.01) / max(abs(min(lo_pct, -0.01)), 0.01)

        rows.append(
            {
                "Ticker": sym_u,
                "Name": asset_name(sym_u),
                "What Is It?": asset_description(sym_u),
                "Research": asset_links(sym_u)["yahoo"],
                "Category": asset_category(sym_u),
                "Latest Bar": pd.Timestamp(beh["last_ts"]).strftime("%Y-%m-%d %H:%M") if interval != "1d" else pd.Timestamp(beh["last_ts"]).strftime("%Y-%m-%d"),
                "Current Price ($)": round(last_p, 2),
                "Last Move (%)": round(float(beh["last_bar_pct"]), 2),
                "Trend": beh["trend"],
                "Risk Level": beh["risk_label"],
                "Annual Risk (%)": round(float(beh["ann_vol"]), 1),
                "Daily Swing (%)": round(float(beh["daily_swing_pct"]), 2),
                "Projected Move (%)": round(proj_pct, 2),
                "Expected Low ($)": round(end_lo, 2),
                "Expected Mid ($)": round(end_mid, 2),
                "Expected High ($)": round(end_hi, 2),
                "Downside 10% (%)": round(lo_pct, 2),
                "Upside 90% (%)": round(hi_pct, 2),
                "80% Likely Range": f"${end_lo:,.2f} – ${end_hi:,.2f}",
                "Reward/Risk Ratio": round(upside_downside, 2),
                "1M Return (%)": round(float(beh["ret_1m"]), 1),
                "6M Return (%)": round(float(beh["ret_6m"]), 1),
                "1Y Return (%)": round(float(beh["ret_1y"]), 1),
                "Pullback (%)": round(float(beh["pullback_pct"]), 1),
                "From Peak": beh["dip_text"],
                "Stance": plain_stance(str(beh["trend"]), str(beh["risk_label"]), proj_pct),
            }
        )

    return pd.DataFrame(rows), ohlcv_map, errors


@dataclass
class PortfolioScenarioResult:
    name: str
    horizon_days: int
    starting_capital: float
    monthly_contribution: float
    total_contributed: float
    dates: pd.DatetimeIndex
    p10_path: np.ndarray
    p25_path: np.ndarray
    p50_path: np.ndarray
    p75_path: np.ndarray
    p90_path: np.ndarray
    expected_final: float
    downside_10_final: float
    upside_90_final: float
    prob_profit: float
    median_max_drawdown_pct: float
    worst_10_drawdown_pct: float
    weights: dict[str, float]


def simulate_portfolio_scenario(
    name: str,
    weights: dict[str, float],
    forecaster: TimesFM2p5Forecaster,
    starting_capital: float = 10_000.0,
    monthly_contribution: float = 0.0,
    horizon_days: int = 60,
    annual_drift_shift_pct: float = 0.0,
    volatility_multiplier: float = 1.0,
    immediate_shock_pct: float = 0.0,
    stop_loss_pct: float | None = None,
    n_paths: int = 1500,
    seed: int = 42,
) -> tuple[PortfolioScenarioResult, dict[str, pd.DataFrame]]:
    """Simulate a correlated multi-asset portfolio scenario anchored by TimesFM 2.5 forecasts."""
    clean_w = {k.upper(): float(v) for k, v in weights.items() if float(v) > 0}
    total_w = sum(clean_w.values())
    if total_w <= 0:
        raise ValueError("Portfolio weights must sum to a positive value.")
    norm_w = {k: v / total_w for k, v in clean_w.items()}
    tickers = list(norm_w.keys())

    ohlcv_map: dict[str, pd.DataFrame] = {}
    ret_series: dict[str, pd.Series] = {}
    contexts: list[np.ndarray] = []

    for sym in tickers:
        df = fetch_live_ohlcv(sym, interval="1d", period="5y", auto_adjust=True)
        ohlcv_map[sym] = df
        c = df["close"].astype(float)
        lr = np.log(c / c.shift(1)).dropna()
        ret_series[sym] = lr
        contexts.append(lr.to_numpy(dtype=np.float32)[-512:])

    fc = forecaster.predict_batch(contexts=contexts, horizon=horizon_days)

    aligned_rets = pd.DataFrame(ret_series).dropna().tail(252)
    if len(aligned_rets) >= 20 and len(tickers) > 1:
        corr = aligned_rets[tickers].corr().to_numpy(dtype=np.float64)
        corr = np.nan_to_num(corr, nan=0.0)
        np.fill_diagonal(corr, 1.0)
        eigvals, eigvecs = np.linalg.eigh(corr)
        eigvals = np.maximum(eigvals, 1e-6)
        chol = eigvecs @ np.diag(np.sqrt(eigvals))
    else:
        chol = np.eye(len(tickers), dtype=np.float64)

    z90 = 1.2815515655446004
    daily_drift_shift = (annual_drift_shift_pct / 100.0) / 252.0
    mu_mat = fc.point + daily_drift_shift
    sigma_mat = ((fc.quantiles[:, :, 8] - fc.quantiles[:, :, 0]) / (2.0 * z90)) * float(volatility_multiplier)
    sigma_mat = np.maximum(sigma_mat, 1e-5)

    w_vec = np.asarray([norm_w[t] for t in tickers], dtype=np.float64)
    rng = np.random.default_rng(seed)

    z_indep = rng.standard_normal((n_paths, horizon_days, len(tickers)))
    z_corr = np.einsum("ijk,lk->ijl", z_indep, chol)

    asset_log_rets = mu_mat.T[None, :, :] + sigma_mat.T[None, :, :] * z_corr
    asset_simple_rets = np.expm1(np.clip(asset_log_rets, -0.5, 0.5))
    port_simple_rets = np.einsum("ijk,k->ij", asset_simple_rets, w_vec)

    if immediate_shock_pct != 0.0:
        port_simple_rets[:, 0] = (1.0 + port_simple_rets[:, 0]) * (1.0 + immediate_shock_pct / 100.0) - 1.0

    values = np.zeros((n_paths, horizon_days + 1), dtype=np.float64)
    values[:, 0] = starting_capital
    peaks = np.full(n_paths, starting_capital, dtype=np.float64)
    max_dds = np.zeros(n_paths, dtype=np.float64)
    stopped = np.zeros(n_paths, dtype=bool)
    total_contributed = float(starting_capital)

    for d in range(1, horizon_days + 1):
        contrib = float(monthly_contribution) if (monthly_contribution > 0 and d % 21 == 0) else 0.0
        if contrib > 0:
            total_contributed += contrib

        r_day = np.where(stopped, 0.0, port_simple_rets[:, d - 1])
        values[:, d] = np.maximum(values[:, d - 1] * (1.0 + r_day) + contrib, 0.0)
        peaks = np.maximum(peaks, values[:, d])
        dd = (values[:, d] - peaks) / np.maximum(peaks, 1e-9)
        max_dds = np.minimum(max_dds, dd)

        if stop_loss_pct is not None and stop_loss_pct > 0:
            stopped = stopped | (dd <= -(stop_loss_pct / 100.0))

    last_date = max(pd.Timestamp(df.index[-1]) for df in ohlcv_map.values())
    future_dates = pd.DatetimeIndex([last_date, *pd.bdate_range(last_date + pd.offsets.BDay(1), periods=horizon_days)])

    final_vals = values[:, -1]
    result = PortfolioScenarioResult(
        name=name,
        horizon_days=horizon_days,
        starting_capital=starting_capital,
        monthly_contribution=monthly_contribution,
        total_contributed=total_contributed,
        dates=future_dates,
        p10_path=np.percentile(values, 10, axis=0),
        p25_path=np.percentile(values, 25, axis=0),
        p50_path=np.percentile(values, 50, axis=0),
        p75_path=np.percentile(values, 75, axis=0),
        p90_path=np.percentile(values, 90, axis=0),
        expected_final=float(np.median(final_vals)),
        downside_10_final=float(np.percentile(final_vals, 10)),
        upside_90_final=float(np.percentile(final_vals, 90)),
        prob_profit=float(np.mean(final_vals > total_contributed) * 100.0),
        median_max_drawdown_pct=float(np.median(max_dds) * 100.0),
        worst_10_drawdown_pct=float(np.percentile(max_dds, 10) * 100.0),
        weights=norm_w,
    )
    return result, ohlcv_map


def historical_crisis_replay(
    weights: dict[str, float],
    ohlcv_map: dict[str, pd.DataFrame],
    starting_capital: float = 10_000.0,
) -> pd.DataFrame:
    """Replay the user's exact portfolio through major real historical market episodes."""
    tickers = list(weights.keys())
    close_df = pd.DataFrame({t: ohlcv_map[t]["close"].astype(float) for t in tickers}).dropna()
    if close_df.empty:
        return pd.DataFrame()

    rets = close_df.pct_change().dropna()
    w_vec = np.asarray([weights[t] for t in tickers], dtype=np.float64)
    port_ret = pd.Series(rets.to_numpy() @ w_vec, index=rets.index)

    episodes = [
        ("2022 Rate-Hike Bear Market", "2022-01-01", "2022-12-31"),
        ("2023–2024 AI Bull Rally", "2023-01-01", "2024-12-31"),
        ("Last 12 Months", str((port_ret.index[-1] - pd.Timedelta(days=365)).date()), str(port_ret.index[-1].date())),
        ("Full 5-Year History", str(port_ret.index[0].date()), str(port_ret.index[-1].date())),
    ]

    rows = []
    for label, start, end in episodes:
        sub = port_ret[(port_ret.index >= pd.Timestamp(start)) & (port_ret.index <= pd.Timestamp(end))]
        if len(sub) < 15:
            continue
        eq = starting_capital * (1.0 + sub).cumprod()
        peak = eq.cummax()
        dd = ((eq - peak) / peak).min() * 100.0
        final_v = float(eq.iloc[-1])
        total_ret = ((final_v / starting_capital) - 1.0) * 100.0
        rows.append(
            {
                "Historical Period": label,
                "Starting ($)": round(starting_capital, 0),
                "Ending ($)": round(final_v, 0),
                "Total Return (%)": round(total_ret, 1),
                "Worst Temporary Drop (%)": round(float(dd), 1),
            }
        )
    return pd.DataFrame(rows)
