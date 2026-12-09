from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.backtest.strategy import run_signal_backtest
from src.config import StrategyConfig
from src.models.base import QUANTILE_LEVELS


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def plot_forecast_fan(
    predictions: pd.DataFrame,
    ticker: str,
    primary_model: str,
    out_dir: Path,
    tail_days: int = 120,
) -> Path:
    """Plot realized values vs primary model point & quantile fan on the most recent window."""
    sub = predictions[
        (predictions["ticker"] == ticker) & (predictions["model"] == primary_model)
    ].copy()
    sub = (
        sub.sort_values(["target_date", "origin_date"])
        .drop_duplicates(subset=["target_date"], keep="last")
        .sort_values("target_date")
        .tail(tail_days)
    )

    fig, ax = plt.subplots(figsize=(12, 5))
    dates = pd.to_datetime(sub["target_date"])
    ax.fill_between(dates, sub["q10"], sub["q90"], alpha=0.2, label="10%–90% Quantile Band")
    ax.fill_between(dates, sub["q20"], sub["q80"], alpha=0.35, label="20%–80% Quantile Band")
    ax.plot(dates, sub["y_true"], linewidth=1.2, color="black", label="Realized")
    ax.plot(dates, sub["y_pred"], linewidth=1.3, linestyle="--", label=f"{primary_model} Point")

    target_type = str(sub["target_type"].iloc[0])
    ax.set_title(f"{ticker} — Recent Out-of-Sample Forecast Fan ({target_type})")
    ax.set_xlabel("Date")
    ax.set_ylabel(target_type)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    out_path = _ensure_dir(out_dir) / f"{ticker}_forecast_fan.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_equity_curves(
    predictions: pd.DataFrame,
    ticker: str,
    strategy_cfg: StrategyConfig,
    out_dir: Path,
) -> Path:
    """Plot cumulative net equity curves for all models vs Buy & Hold."""
    sub = predictions[predictions["ticker"] == ticker]
    fig, ax = plt.subplots(figsize=(12, 5))

    bh_plotted = False
    for model_name, grp in sub.groupby("model", sort=False):
        bt = run_signal_backtest(grp, strategy_cfg)
        dates = pd.to_datetime(bt.daily["target_date"])
        if not bh_plotted:
            ax.plot(
                dates,
                bt.daily["bh_equity"],
                color="black",
                linestyle=":",
                linewidth=1.5,
                label=f"Buy & Hold (Sharpe {bt.metrics['bh_ann_sharpe']:.2f})",
            )
            bh_plotted = True

        ax.plot(
            dates,
            bt.daily["equity"],
            linewidth=1.5,
            label=f"{model_name} (Sharpe {bt.metrics['ann_sharpe']:.2f}, MaxDD {bt.metrics['max_drawdown']:.1%})",
        )

    ax.set_title(
        f"{ticker} — Signal Backtest Equity Curves ({strategy_cfg.mode}, {strategy_cfg.transaction_cost_bps:.0f} bps cost)"
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Equity (Start = 1.0)")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    out_path = _ensure_dir(out_dir) / f"{ticker}_equity_curves.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_quantile_calibration(
    overall_summary: pd.DataFrame,
    ticker: str,
    out_dir: Path,
) -> Path:
    """Plot quantile reliability diagram (nominal tau vs empirical P(y <= q_tau))."""
    sub = overall_summary[overall_summary["ticker"] == ticker]
    taus = np.asarray(QUANTILE_LEVELS, dtype=np.float64)

    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1.2, label="Perfect Calibration")

    for _, row in sub.iterrows():
        emp = [float(row[f"cov_q{int(round(t * 100)):02d}"]) for t in taus]
        ax.plot(
            taus,
            emp,
            marker="o",
            linewidth=1.6,
            label=f"{row['model']} (CalMAE={row['quantile_calibration_mae']:.3f}, Pinball={row['mean_pinball_loss']:.5f})",
        )

    ax.set_title(f"{ticker} — Quantile Calibration Diagram")
    ax.set_xlabel("Nominal Quantile Level (τ)")
    ax.set_ylabel("Empirical Coverage P(y ≤ q_τ)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="best", fontsize=8.5)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    out_path = _ensure_dir(out_dir) / f"{ticker}_quantile_calibration.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_regime_comparison(
    regime_summary: pd.DataFrame,
    out_dir: Path,
) -> Path | None:
    """Plot cross-regime mean Pinball Loss and Annualized Sharpe across models."""
    if regime_summary.empty:
        return None

    agg = (
        regime_summary.groupby(["regime", "model"], sort=False)[
            ["directional_accuracy", "spearman_ic", "mean_pinball_loss", "ann_sharpe"]
        ]
        .mean()
        .reset_index()
    )

    regimes = list(agg["regime"].unique())
    models = list(agg["model"].unique())
    x = np.arange(len(regimes))
    width = 0.8 / max(len(models), 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for idx, (col, title) in enumerate(
        [("mean_pinball_loss", "Mean Pinball Loss (Lower is Better)"), ("ann_sharpe", "Annualized Sharpe Ratio")]
    ):
        ax = axes[idx]
        for m_i, model_name in enumerate(models):
            m_df = agg[agg["model"] == model_name].set_index("regime")
            vals = [float(m_df.loc[r, col]) if r in m_df.index else np.nan for r in regimes]
            offset = (m_i - (len(models) - 1) / 2.0) * width
            ax.bar(x + offset, vals, width=width, label=model_name)

        ax.set_xticks(x)
        ax.set_xticklabels(regimes, rotation=20, ha="right")
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.3)
        if idx == 0:
            ax.legend(loc="best")

    fig.suptitle("Walk-Forward Performance Across Market Regimes (Ticker Average)")
    fig.tight_layout()

    out_path = _ensure_dir(out_dir) / "regime_comparison.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
