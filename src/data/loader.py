from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf


def _normalize_ohlcv_columns(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        # yfinance >= 0.2.50 returns MultiIndex (Price, Ticker) even for a single ticker
        if ticker in df.columns.get_level_values(-1):
            df = df.xs(ticker, axis=1, level=-1)
        else:
            df = df.droplevel(-1, axis=1)

    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)

    df = df[~df.index.duplicated(keep="last")].sort_index()
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected OHLCV columns for {ticker}: {sorted(missing)}")

    return df[["open", "high", "low", "close", "volume"]].dropna(subset=["close"])


def fetch_ohlcv(
    ticker: str,
    start_date: str,
    end_date: str | None = None,
    cache_dir: str | Path = "data",
    use_cache: bool = True,
    auto_adjust: bool = True,
) -> pd.DataFrame:
    """Fetch historical daily OHLCV data via yfinance with optional local parquet cache."""
    cache_path = Path(cache_dir)
    end_tag = end_date or "latest"
    adj_tag = "adj" if auto_adjust else "raw"
    file_path = cache_path / f"{ticker.upper()}_{start_date}_{end_tag}_{adj_tag}.parquet"

    if use_cache and file_path.exists():
        df = pd.read_parquet(file_path)
        return _normalize_ohlcv_columns(df, ticker)

    df = yf.download(
        tickers=ticker,
        start=start_date,
        end=end_date,
        interval="1d",
        auto_adjust=auto_adjust,
        progress=False,
        threads=False,
    )
    if df is None or df.empty:
        raise RuntimeError(f"yfinance returned no data for ticker={ticker!r} ({start_date}..{end_date})")

    df = _normalize_ohlcv_columns(df, ticker)

    if use_cache:
        cache_path.mkdir(parents=True, exist_ok=True)
        df.to_parquet(file_path)

    return df


_INTRADAY_PERIOD_MAP: dict[str, str] = {
    "1m": "7d",
    "2m": "30d",
    "5m": "60d",
    "15m": "60d",
    "30m": "60d",
    "1h": "730d",
    "1d": "3y",
}


def fetch_live_ohlcv(
    ticker: str,
    interval: str = "5m",
    period: str | None = None,
    auto_adjust: bool = True,
    prepost: bool = False,
) -> pd.DataFrame:
    """Fetch fresh intraday or daily OHLCV bars directly from Yahoo Finance (no disk cache)."""
    use_period = period or _INTRADAY_PERIOD_MAP.get(interval, "60d")
    df = yf.download(
        tickers=ticker,
        period=use_period,
        interval=interval,
        auto_adjust=auto_adjust,
        prepost=prepost,
        progress=False,
        threads=False,
    )
    if df is None or df.empty:
        raise RuntimeError(
            f"yfinance returned no live data for ticker={ticker!r} (interval={interval}, period={use_period})"
        )
    return _normalize_ohlcv_columns(df, ticker)
