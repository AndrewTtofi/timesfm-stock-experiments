from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.walk_forward import run_walk_forward
from src.config import load_config
from src.data.loader import fetch_ohlcv
from src.data.targets import build_target_series
from src.evaluation.metrics import summarize_results
from src.evaluation.plots import (
    plot_equity_curves,
    plot_forecast_fan,
    plot_quantile_calibration,
    plot_regime_comparison,
)
from src.models.factory import build_baselines, build_primary_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run strict zero-lookahead walk-forward TimesFM stock market benchmark."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML experiment configuration.",
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=None,
        help="Optional list of tickers overriding config (e.g. --tickers SPY QQQ AAPL).",
    )
    parser.add_argument(
        "--target",
        type=str,
        choices=["log_return", "close", "realized_vol"],
        default=None,
        help="Optional target override.",
    )
    parser.add_argument(
        "--window-mode",
        type=str,
        choices=["rolling", "expanding"],
        default=None,
        help="Optional walk-forward window mode override.",
    )
    parser.add_argument(
        "--strategy-mode",
        type=str,
        choices=["long_flat", "long_short"],
        default=None,
        help="Optional strategy mode override.",
    )
    parser.add_argument(
        "--cost-bps",
        type=float,
        default=None,
        help="Optional transaction cost in basis points.",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Optional output folder name under outputs/.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    if args.tickers:
        cfg.data.tickers = [t.upper() for t in args.tickers]
    if args.target:
        cfg.target.type = args.target
    if args.window_mode:
        cfg.walk_forward.window_mode = args.window_mode
    if args.strategy_mode:
        cfg.strategy.mode = args.strategy_mode
    if args.cost_bps is not None:
        cfg.strategy.transaction_cost_bps = args.cost_bps

    np.random.seed(cfg.experiment.seed)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_id = args.run_id or f"{cfg.experiment.name}_{cfg.target.type}_{timestamp}"
    out_dir = Path(cfg.experiment.output_dir) / run_id
    plots_dir = out_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    primary_model = build_primary_model(cfg)
    baselines = build_baselines(cfg)
    all_models = [primary_model, *baselines]

    all_preds: list[pd.DataFrame] = []
    for ticker in cfg.data.tickers:
        print(f"\n--- Running walk-forward backtest for {ticker} ({cfg.target.type}) ---")
        ohlcv = fetch_ohlcv(
            ticker=ticker,
            start_date=cfg.data.start_date,
            end_date=cfg.data.end_date,
            cache_dir=cfg.data.cache_dir,
            use_cache=cfg.data.use_cache,
            auto_adjust=cfg.data.auto_adjust,
        )
        prepared = build_target_series(
            ohlcv=ohlcv,
            ticker=ticker,
            target_type=cfg.target.type,
            realized_vol_window=cfg.target.realized_vol_window,
        )
        preds = run_walk_forward(
            prepared=prepared,
            models=all_models,
            wf_cfg=cfg.walk_forward,
            max_context=cfg.model.max_context,
        )
        print(
            f"Generated {len(preds)} forecast rows across {len(all_models)} models "
            f"({preds['target_date'].min().date()} -> {preds['target_date'].max().date()})"
        )
        all_preds.append(preds)

    predictions = pd.concat(all_preds, ignore_index=True)
    overall_summary, regime_summary = summarize_results(predictions, cfg.strategy)

    predictions.to_parquet(out_dir / "predictions.parquet", index=False)
    overall_summary.to_csv(out_dir / "summary_overall.csv", index=False)
    regime_summary.to_csv(out_dir / "summary_by_regime.csv", index=False)

    metadata = {
        "run_id": run_id,
        "tickers": cfg.data.tickers,
        "target_type": cfg.target.type,
        "model_name": cfg.model.name,
        "repo_id": cfg.model.repo_id,
        "window_mode": cfg.walk_forward.window_mode,
        "context_length": cfg.walk_forward.context_length,
        "horizon": cfg.walk_forward.horizon,
        "step_size": cfg.walk_forward.step_size,
        "strategy_mode": cfg.strategy.mode,
        "transaction_cost_bps": cfg.strategy.transaction_cost_bps,
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    for ticker in cfg.data.tickers:
        plot_forecast_fan(predictions, ticker, primary_model.name, plots_dir)
        plot_equity_curves(predictions, ticker, cfg.strategy, plots_dir)
        plot_quantile_calibration(overall_summary, ticker, plots_dir)
    plot_regime_comparison(regime_summary, plots_dir)

    display_cols = [
        "ticker",
        "model",
        "mae",
        "rmse",
        "directional_accuracy",
        "spearman_ic",
        "mean_pinball_loss",
        "quantile_calibration_mae",
        "cum_return",
        "ann_sharpe",
        "max_drawdown",
    ]
    print("\n=== Overall Benchmark Summary ===")
    print(overall_summary[display_cols].to_string(index=False))
    print(f"\nSaved predictions, metrics, and plots to: {out_dir}")


if __name__ == "__main__":
    main()
