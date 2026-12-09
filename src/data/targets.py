from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PreparedSeries:
    """Strictly causal target series aligned with daily log returns for strategy evaluation."""

    ticker: str
    target_type: str
    target: pd.Series
    daily_log_return: pd.Series
    close: pd.Series


def build_target_series(
    ohlcv: pd.DataFrame,
    ticker: str,
    target_type: str = "log_return",
    realized_vol_window: int = 20,
) -> PreparedSeries:
    """Construct strictly causal target series from daily OHLCV data.

    Every value at timestamp t depends ONLY on observations at or before t.
    """
    df = ohlcv.sort_index()
    close = df["close"].astype(float)
    if (close <= 0).any():
        raise ValueError(f"Non-positive close prices found for {ticker}")

    log_ret = np.log(close / close.shift(1))

    if target_type == "log_return":
        target = log_ret.rename("log_return")
    elif target_type == "close":
        target = close.rename("close")
    elif target_type == "realized_vol":
        # Strictly backward-looking rolling annualized realized volatility
        target = (
            log_ret.rolling(window=realized_vol_window, min_periods=realized_vol_window).std(ddof=1)
            * np.sqrt(252.0)
        ).rename("realized_vol")
    else:
        raise ValueError(f"Unsupported target_type={target_type!r}")

    aligned = pd.DataFrame(
        {
            "target": target,
            "daily_log_return": log_ret,
            "close": close,
        }
    ).dropna()

    return PreparedSeries(
        ticker=ticker,
        target_type=target_type,
        target=aligned["target"],
        daily_log_return=aligned["daily_log_return"],
        close=aligned["close"],
    )


def build_past_covariates(ohlcv: pd.DataFrame) -> dict[str, pd.Series]:
    """Causal technical/volume features ready for future TimesFM 3.0 covariate experiments.

    All features at timestamp t use only information available at or before close of day t.
    """
    df = ohlcv.sort_index()
    close = df["close"].astype(float)
    log_ret = np.log(close / close.shift(1))
    hl_range = np.log(df["high"].astype(float) / df["low"].astype(float))
    log_vol = np.log1p(df["volume"].astype(float).clip(lower=0.0))
    vol_20d = log_ret.rolling(20, min_periods=20).std(ddof=1)

    return {
        "intraday_log_range": hl_range,
        "log_volume": log_vol,
        "rolling_vol_20d": vol_20d,
    }
