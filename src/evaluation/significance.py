from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.models.base import QUANTILE_LEVELS


def compute_ewma_baseline_predictions(
    preds_single_ticker: pd.DataFrame,
    lam: float = 0.94,
) -> pd.DataFrame:
    """Build a strictly causal RiskMetrics EWMA (lambda=0.94) quantile benchmark aligned to preds.

    Uses only realized returns strictly BEFORE each origin_date to forecast daily variance
    sigma_t^2 = lam * sigma_{t-1}^2 + (1 - lam) * r_{t-1}^2, then generates Gaussian quantiles.
    """
    df = (
        preds_single_ticker.sort_values(["target_date", "origin_date"])
        .drop_duplicates(subset=["target_date"], keep="last")
        .sort_values("target_date")
        .reset_index(drop=True)
    )
    if df.empty:
        return df

    r = df["y_true"].to_numpy(dtype=np.float64)
    n = len(r)
    z_scores = norm.ppf(np.asarray(QUANTILE_LEVELS, dtype=np.float64))

    # Initialize causal variance from first 20 returns (or 1% daily fallback)
    init_var = float(np.var(r[: min(20, n)], ddof=1)) if n > 5 else 0.0001
    init_var = max(init_var, 1e-6)

    sigmas = np.zeros(n, dtype=np.float64)
    var_prev = init_var
    for t in range(n):
        if t == 0:
            sigmas[t] = np.sqrt(var_prev)
        else:
            # Strictly causal: uses r[t-1] (observed BEFORE t) to forecast volatility for day t
            var_prev = lam * var_prev + (1.0 - lam) * (r[t - 1] ** 2)
            sigmas[t] = np.sqrt(max(var_prev, 1e-10))

    out = df[["ticker", "target_type", "origin_date", "target_date", "regime", "y_true", "realized_log_return"]].copy()
    out["model"] = f"ewma_{int(lam*100)}"
    out["y_pred"] = 0.0
    for q_i, tau in enumerate(QUANTILE_LEVELS):
        col = f"q{int(round(tau * 100)):02d}"
        out[col] = sigmas * z_scores[q_i]
    return out


def _per_row_mean_pinball(df: pd.DataFrame) -> np.ndarray:
    y = df["y_true"].to_numpy(dtype=np.float64)
    losses = np.zeros(len(df), dtype=np.float64)
    for tau in QUANTILE_LEVELS:
        col = f"q{int(round(tau * 100)):02d}"
        diff = y - df[col].to_numpy(dtype=np.float64)
        losses += np.maximum(tau * diff, (tau - 1.0) * diff)
    return losses / len(QUANTILE_LEVELS)


def diebold_mariano_test(
    loss_model: np.ndarray,
    loss_baseline: np.ndarray,
    max_lag: int = 4,
) -> dict[str, object]:
    """Two-sided Diebold-Mariano test with Newey-West HAC variance adjustment.

    Positive dm_stat means `loss_model < loss_baseline` (model beats baseline).
    """
    d = np.asarray(loss_baseline, dtype=np.float64) - np.asarray(loss_model, dtype=np.float64)
    n = len(d)
    if n < 20:
        return {"dm_stat": float("nan"), "p_value": float("nan"), "mean_diff": float("nan"), "verdict": "Insufficient data"}

    d_mean = float(np.mean(d))
    d_centered = d - d_mean

    # Newey-West HAC long-run variance
    gamma0 = float(np.dot(d_centered, d_centered) / n)
    var_hac = gamma0
    lags = min(max(0, int(max_lag)), n - 2)
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        cov = float(np.dot(d_centered[lag:], d_centered[:-lag]) / n)
        var_hac += 2.0 * w * cov

    if var_hac <= 1e-18:
        return {"dm_stat": 0.0, "p_value": 1.0, "mean_diff": d_mean, "verdict": "No Significant Difference"}

    dm_stat = float(d_mean / np.sqrt(var_hac / n))
    p_val = float(2.0 * (1.0 - norm.cdf(abs(dm_stat))))

    if p_val < 0.05 and dm_stat > 0:
        verdict = "Statistically Better (p < 0.05)"
    elif p_val < 0.05 and dm_stat < 0:
        verdict = "Statistically Worse (p < 0.05)"
    else:
        verdict = "No Significant Difference (p >= 0.05)"

    return {
        "dm_stat": round(dm_stat, 3),
        "p_value": round(p_val, 4),
        "mean_diff": d_mean,
        "verdict": verdict,
    }


def block_bootstrap_sharpe_diff(
    strategy_returns: np.ndarray,
    benchmark_returns: np.ndarray,
    block_size: int = 20,
    n_boot: int = 800,
    seed: int = 42,
) -> dict[str, object]:
    """Block bootstrap test for annualized Sharpe difference (strategy - benchmark)."""
    r1 = np.asarray(strategy_returns, dtype=np.float64)
    r2 = np.asarray(benchmark_returns, dtype=np.float64)
    n = min(len(r1), len(r2))
    if n < block_size * 2:
        return {"sharpe_diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_value": float("nan")}

    r1, r2 = r1[:n], r2[:n]
    sqrt_ann = np.sqrt(252.0)

    def _sharpe(x: np.ndarray) -> float:
        s = float(np.std(x, ddof=1))
        return float((np.mean(x) / s) * sqrt_ann) if s > 1e-12 else 0.0

    obs_diff = _sharpe(r1) - _sharpe(r2)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_size))
    max_start = n - block_size

    diffs = np.zeros(n_boot, dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_size) for s in starts])[:n]
        diffs[b] = _sharpe(r1[idx]) - _sharpe(r2[idx])

    ci_lo = float(np.percentile(diffs, 2.5))
    ci_hi = float(np.percentile(diffs, 97.5))
    # Two-sided bootstrap p-value around 0
    p_val = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return {
        "sharpe_diff": round(obs_diff, 3),
        "ci_low": round(ci_lo, 3),
        "ci_high": round(ci_hi, 3),
        "p_value": round(min(p_val, 1.0), 4),
    }


def run_significance_suite(predictions: pd.DataFrame, primary_model: str = "timesfm_2p5") -> pd.DataFrame:
    """Compare primary_model against every baseline + causal EWMA(0.94) using Diebold-Mariano tests."""
    rows: list[dict[str, object]] = []

    for ticker, t_grp in predictions.groupby("ticker", sort=False):
        tfm_df = (
            t_grp[t_grp["model"] == primary_model]
            .sort_values(["target_date", "origin_date"])
            .drop_duplicates(subset=["target_date"], keep="last")
            .sort_values("target_date")
            .reset_index(drop=True)
        )
        if tfm_df.empty:
            continue

        ewma_df = compute_ewma_baseline_predictions(tfm_df, lam=0.94)
        baseline_frames: dict[str, pd.DataFrame] = {"ewma_94 (RiskMetrics)": ewma_df}
        for b_name, b_grp in t_grp.groupby("model", sort=False):
            if str(b_name) == primary_model:
                continue
            baseline_frames[str(b_name)] = (
                b_grp.sort_values(["target_date", "origin_date"])
                .drop_duplicates(subset=["target_date"], keep="last")
                .sort_values("target_date")
                .reset_index(drop=True)
            )

        tfm_pinball = _per_row_mean_pinball(tfm_df)
        tfm_sq_err = (tfm_df["y_true"].to_numpy() - tfm_df["y_pred"].to_numpy()) ** 2

        for b_label, b_df in baseline_frames.items():
            merged = pd.merge(
                tfm_df[["target_date"]],
                b_df,
                on="target_date",
                how="inner",
            )
            if len(merged) < 30:
                continue
            tfm_aligned = tfm_df[tfm_df["target_date"].isin(merged["target_date"])].reset_index(drop=True)
            b_aligned = merged.sort_values("target_date").reset_index(drop=True)

            pb_model = _per_row_mean_pinball(tfm_aligned)
            pb_base = _per_row_mean_pinball(b_aligned)
            dm_pb = diebold_mariano_test(pb_model, pb_base, max_lag=4)

            se_model = (tfm_aligned["y_true"].to_numpy() - tfm_aligned["y_pred"].to_numpy()) ** 2
            se_base = (b_aligned["y_true"].to_numpy() - b_aligned["y_pred"].to_numpy()) ** 2
            dm_se = diebold_mariano_test(se_model, se_base, max_lag=4)

            pb_improv_pct = ((float(np.mean(pb_base)) - float(np.mean(pb_model))) / max(float(np.mean(pb_base)), 1e-12)) * 100.0
            rows.append(
                {
                    "Ticker": str(ticker),
                    "Baseline Compared": b_label,
                    "Days": len(tfm_aligned),
                    "Pinball Improvement (%)": round(pb_improv_pct, 2),
                    "Pinball DM Stat": dm_pb["dm_stat"],
                    "Pinball p-value": dm_pb["p_value"],
                    "Uncertainty Verdict": dm_pb["verdict"],
                    "Point RMSE Verdict": dm_se["verdict"],
                }
            )

    return pd.DataFrame(rows)
