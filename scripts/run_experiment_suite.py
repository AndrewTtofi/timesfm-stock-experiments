"""Run a whole suite of TimesFM experiments in parallel and publish every result to Discord.

Each job runs in its own process (its own TimesFM instance on the GPU):

* walk-forward benchmarks (scripts/run_experiment.py, one config per job) -> #backtest-results
* Investment Planner stock/ETF plans                                       -> #stock-etf-plans
* options plans                                                            -> #options-desk
* futures plans                                                            -> #futures-desk
* Trade Desk portfolio backtest vs SPY / 60-40 / equal weight              -> #portfolio-benchmarks
* live prediction ledger scorecard                                         -> #prediction-ledger

When everything finishes, a ranked leaderboard of the walk-forward runs goes to #model-leaderboard.
Walk-forward runs land in outputs/<run_id>/ so they also show up in the dashboard's experiment tabs.

Usage (inside the container):
    python scripts/run_experiment_suite.py                     # full suite, 4 parallel workers
    python scripts/run_experiment_suite.py --workers 6
    python scripts/run_experiment_suite.py --only baseline options
    python scripts/run_experiment_suite.py --no-discord
    python scripts/run_experiment_suite.py --list
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.trading.alerts import (  # noqa: E402
    _trim_embed_text,
    format_column_guide,
    format_discord_table,
    send_discord_files,
)

OUTPUTS = ROOT / "outputs"
FOOTER = {"text": "TimesFM Experiment Suite · paper research only, not financial advice"}
PRIMARY = "timesfm_2p5"


@dataclass(frozen=True)
class WalkForwardSpec:
    name: str
    blurb: str
    args: list[str] = field(default_factory=list)


# Each spec is a delta on configs/default.yaml (SPY QQQ AAPL, log_return, rolling 256 ctx, h=5, long_flat, 5 bps).
WALK_FORWARD: list[WalkForwardSpec] = [
    WalkForwardSpec("baseline", "Default config: SPY/QQQ/AAPL daily log-returns, rolling window, long/flat, 5 bps"),
    WalkForwardSpec("expanding_window", "Same as baseline with an expanding (not rolling) context window", ["--window-mode", "expanding"]),
    WalkForwardSpec("long_short", "Baseline signals traded long/short instead of long/flat", ["--strategy-mode", "long_short"]),
    WalkForwardSpec("high_cost_20bps", "Baseline with 4x trading costs (20 bps) as a robustness check", ["--cost-bps", "20"]),
    WalkForwardSpec("megacap_tech", "NVDA/MSFT/AMZN/GOOGL/META log-returns", ["--tickers", "NVDA", "MSFT", "AMZN", "GOOGL", "META"]),
    WalkForwardSpec("defensive_macro", "TLT/GLD/XLU/XLV: bonds, gold and defensive sectors", ["--tickers", "TLT", "GLD", "XLU", "XLV"]),
    WalkForwardSpec("intl_smallcap", "IWM/EFA/EEM: small caps, developed and emerging markets", ["--tickers", "IWM", "EFA", "EEM"]),
    WalkForwardSpec("realized_vol", "Forecast realized volatility instead of returns (SPY/QQQ/AAPL)", ["--target", "realized_vol"]),
]

DESK_JOBS: dict[str, str] = {
    "stock_plans": "Investment Planner: 3 stock/ETF plans",
    "options": "Options Desk: 3 defined-risk options plans",
    "futures": "Futures Desk: 3 margin-aware futures plans",
    "portfolio": "Trade Desk portfolio backtest vs SPY, 60/40, equal weight",
    "ledger": "Live prediction ledger scorecard",
}

PORTFOLIO_TICKERS = ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "TLT", "GLD"]

_post_lock = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _post(channel: str, payload: dict, files: list[Path] | None, enabled: bool) -> str:
    if not enabled:
        return "discord disabled"
    with _post_lock:  # keep posts ordered and under the webhook rate limit
        try:
            status = send_discord_files(payload, files=files, channel=channel)
        except Exception as exc:  # posting must never kill the sweep
            status = f"discord post failed: {exc}"
        time.sleep(1.0)
        return status


def _fmt(x: object, spec: str = ".2f") -> str:
    try:
        v = float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "n/a"
    return "n/a" if pd.isna(v) else format(v, spec)


# --------------------------------------------------------------------------- forecaster (desk jobs)


def _build_forecaster():
    from src.config import ModelConfig
    from src.models.timesfm_2p5 import TimesFM2p5Forecaster

    cfg = ModelConfig(
        name="timesfm_2p5",
        repo_id="google/timesfm-2.5-200m-pytorch",
        max_context=512,
        max_horizon=128,
        normalize_inputs=True,
        use_continuous_quantile_head=True,
        force_flip_invariance=True,
        infer_is_positive=False,
        fix_quantile_crossing=True,
        torch_compile=False,
        batch_size=32,
    )
    fm = TimesFM2p5Forecaster(cfg, infer_is_positive=False)
    fm._ensure_loaded(128)
    return fm


def _merge_plan_payloads(payloads: list[dict], username: str, intro: str) -> dict:
    embeds: list[dict] = []
    contents: list[str] = [intro]
    for p in payloads:
        embeds.extend(p.get("embeds", []))
        if p.get("content"):
            contents.append(str(p["content"]))
    out: dict = {"username": username, "content": "\n\n".join(contents)}
    if embeds:
        out["embeds"] = embeds[:10]
    return out


# --------------------------------------------------------------------------- desk jobs (run in a child process)


def job_stock_plans(sweep_dir: Path, discord: bool) -> str:
    from app.planner_ui import _plan_discord_payload
    from src.trading.planner import PlannerInputs, generate_three_recommended_plans

    inputs = PlannerInputs()
    plans = generate_three_recommended_plans(inputs, _build_forecaster())
    payload = _merge_plan_payloads(
        [_plan_discord_payload(p, inputs) for p in plans],
        "TimesFM Investment Planner",
        f"🧭 **Suite run:** 3 stock/ETF plans for `${inputs.amount:,.0f}` · {inputs.risk_appetite} · {inputs.timeline_key}",
    )
    return _post("stock_plans", payload, None, discord)


def job_options(sweep_dir: Path, discord: bool) -> str:
    from app.planner_ui import _options_discord_payload
    from src.trading.derivatives_planner import OptionsPlannerInputs, generate_three_options_plans

    inputs = OptionsPlannerInputs()
    plans = generate_three_options_plans(inputs, _build_forecaster())
    payload = _merge_plan_payloads(
        [_options_discord_payload(p) for p in plans],
        "TimesFM Options Desk",
        f"📈 **Suite run:** 3 options plans · budget `${inputs.budget:,.0f}` · {inputs.timeline_key} · bias: {inputs.market_bias}",
    )
    return _post("options", payload, None, discord)


def job_futures(sweep_dir: Path, discord: bool) -> str:
    from app.planner_ui import _futures_discord_payload
    from src.trading.derivatives_planner import FuturesPlannerInputs, generate_three_futures_plans

    inputs = FuturesPlannerInputs()
    plans = generate_three_futures_plans(inputs, _build_forecaster())
    payload = _merge_plan_payloads(
        [_futures_discord_payload(p) for p in plans],
        "TimesFM Futures Desk",
        f"🛢️ **Suite run:** 3 futures plans · budget `${inputs.budget:,.0f}` · {inputs.timeline_key}",
    )
    return _post("futures", payload, None, discord)


def job_portfolio(sweep_dir: Path, discord: bool) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.backtest.portfolio_backtest import run_trade_desk_portfolio_backtest

    res = run_trade_desk_portfolio_backtest(PORTFOLIO_TICKERS, _build_forecaster(), start_date="2018-01-01")
    out = sweep_dir / "portfolio"
    out.mkdir(parents=True, exist_ok=True)
    res.summary.to_csv(out / "summary.csv", index=False)
    res.daily_curves.to_parquet(out / "curves.parquet", index=False)

    curves = res.daily_curves.set_index("date") if "date" in res.daily_curves.columns else res.daily_curves
    fig, ax = plt.subplots(figsize=(10, 5))
    for col in curves.columns:
        ax.plot(curves.index, curves[col], label=col, linewidth=2.2 if "TimesFM" in col else 1.4)
    ax.set_title(f"Portfolio growth since {res.start_date}")
    ax.set_ylabel("Growth of $1")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    chart = out / "portfolio_curves.png"
    fig.savefig(chart, dpi=130)
    plt.close(fig)

    s = res.summary
    p_rows = [
        [
            str(r["Portfolio"]),
            f"{_fmt(r.get('CAGR (%)'), '+.1f')}%",
            _fmt(r.get("Sharpe")),
            f"{_fmt(r.get('Max Drawdown (%)'), '.1f')}%",
        ]
        for _, r in s.iterrows()
    ]
    p_tbl = format_discord_table(
        ["Portfolio", "Yearly%", "Score", "WorstDip"],
        p_rows,
        alignments=["l", "r", "r", "r"],
        max_col_width=24,
    )
    p_guide = format_column_guide(
        [
            ("Yearly%", "average yearly growth (CAGR)"),
            ("Score", "Sharpe ratio (higher = smoother gain per unit risk)"),
            ("WorstDip", "largest peak-to-bottom drop"),
        ]
    )
    tfm = s[s["Portfolio"].astype(str).str.contains("TimesFM")]
    p_txt = f"\nSharpe p-value vs SPY: `{_fmt(tfm.iloc[0].get('Sharpe p-value'), '.3f')}`" if not tfm.empty else ""
    payload = {
        "username": "Sentinel AI · Portfolio Benchmarks",
        "embeds": [
            {
                "title": "📊 Trade Desk Portfolio Backtest",
                "description": _trim_embed_text(
                    f"Tickers: `{' '.join(res.tickers)}` · {res.start_date} → {res.end_date} · zero-lookahead, weekly rebalance, 5 bps costs.\n"
                    f"{p_tbl}\n{p_guide}{p_txt}",
                    3950,
                ),
                "color": 0x6366F1,
                "image": {"url": f"attachment://{chart.name}"},
                "timestamp": _now(),
                "footer": FOOTER,
            }
        ],
    }
    return _post("portfolio", payload, [chart], discord)


def job_ledger(sweep_dir: Path, discord: bool) -> str:
    from src.evaluation.prediction_ledger import LivePredictionLedger

    ledger = LivePredictionLedger()
    sc = ledger.get_scorecard()
    recent = ledger.get_all(limit=12)
    l_rows = []
    for _, r in recent.iterrows():
        hit_mark = "—" if pd.isna(r["direction_correct"]) else ("YES" if r["direction_correct"] else "NO")
        l_rows.append(
            [
                str(r["ticker"]),
                f"{int(r['horizon_days'])}d",
                f"{_fmt(r['pred_return_pct'], '+.2f')}%",
                str(r["status"]),
                hit_mark,
            ]
        )
    l_tbl = format_discord_table(
        ["Ticker", "Days", "Pred%", "Status", "Right?"],
        l_rows,
        alignments=["l", "r", "r", "l", "l"],
        max_col_width=10,
    )
    l_guide = format_column_guide(
        [
            ("Days", "forecast horizon"),
            ("Pred%", "expected % move"),
            ("Status", "PENDING or GRADED"),
            ("Right?", "did price move in predicted direction?"),
        ]
    )
    hit = "Pending" if sc["hit_rate_pct"] is None else f"{sc['hit_rate_pct']}%"
    band = "Pending" if sc["band_80_pct"] is None else f"{sc['band_80_pct']}%"
    payload = {
        "username": "Sentinel AI · Prediction Ledger",
        "embeds": [
            {
                "title": "🎯 Live Prediction Ledger",
                "description": _trim_embed_text(
                    f"**Logged:** `{sc['total']}` · **Graded:** `{sc['graded']}` · **Pending:** `{sc['pending']}` · "
                    f"**Direction Hit:** `{hit}` · **80% Range:** `{band}`\n"
                    f"{l_tbl}\n{l_guide}",
                    3950,
                ),
                "color": 0xF59E0B,
                "timestamp": _now(),
                "footer": FOOTER,
            }
        ],
    }
    return _post("prediction_ledger", payload, None, discord)


DESK_FUNCS = {
    "stock_plans": job_stock_plans,
    "options": job_options,
    "futures": job_futures,
    "portfolio": job_portfolio,
    "ledger": job_ledger,
}


# --------------------------------------------------------------------------- walk-forward reporting


def summarize_run(run_dir: Path) -> dict:
    """Headline numbers for one walk-forward run (TimesFM rows vs baselines and buy & hold)."""
    s = pd.read_csv(run_dir / "summary_overall.csv")
    meta = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    tfm = s[s["model"] == PRIMARY]
    base = s[s["model"] != PRIMARY]
    per_ticker = []
    for _, r in tfm.iterrows():
        b = base[base["ticker"] == r["ticker"]]
        best = b.loc[b["ann_sharpe"].idxmax()] if not b.empty and b["ann_sharpe"].notna().any() else None
        per_ticker.append(
            {
                "ticker": r["ticker"],
                "sharpe": r["ann_sharpe"],
                "bh_sharpe": r["bh_ann_sharpe"],
                "dir_acc": r["directional_accuracy"],
                "ic": r["spearman_ic"],
                "cum_return": r["cum_return"],
                "max_dd": r["max_drawdown"],
                "calib": r["quantile_calibration_mae"],
                "best_baseline": None if best is None else str(best["model"]),
                "best_baseline_sharpe": None if best is None else best["ann_sharpe"],
            }
        )
    dm_better = dm_total = 0
    try:
        from src.evaluation.significance import run_significance_suite

        sig = run_significance_suite(pd.read_parquet(run_dir / "predictions.parquet"), primary_model=PRIMARY)
        if not sig.empty and "Uncertainty Verdict" in sig.columns:
            dm_total = len(sig)
            dm_better = int(sig["Uncertainty Verdict"].astype(str).str.startswith("Statistically Better").sum())
    except Exception:
        pass
    pt = pd.DataFrame(per_ticker)
    return {
        "run_id": run_dir.name,
        "meta": meta,
        "per_ticker": per_ticker,
        "avg_sharpe": float(pt["sharpe"].mean()) if not pt.empty else float("nan"),
        "avg_bh_sharpe": float(pt["bh_sharpe"].mean()) if not pt.empty else float("nan"),
        "avg_dir_acc": float(pt["dir_acc"].mean()) if not pt.empty else float("nan"),
        "avg_calib": float(pt["calib"].mean()) if not pt.empty else float("nan"),
        "beats_bh": int((pt["sharpe"] > pt["bh_sharpe"]).sum()) if not pt.empty else 0,
        "n_tickers": len(pt),
        "dm_better": dm_better,
        "dm_total": dm_total,
    }


def post_walk_forward(spec: WalkForwardSpec, run_dir: Path, summary: dict, elapsed: float, discord: bool) -> str:
    meta = summary["meta"]
    wf_rows = [
        [
            t["ticker"],
            _fmt(t["sharpe"]),
            _fmt(t["bh_sharpe"]),
            f"{_fmt(t['dir_acc'] * 100 if t['dir_acc'] == t['dir_acc'] else None, '.1f')}%",
            _fmt(t["ic"], "+.3f"),
            f"{_fmt(t['max_dd'] * 100 if t['max_dd'] == t['max_dd'] else None, '.0f')}%",
        ]
        for t in summary["per_ticker"]
    ]
    wf_tbl = format_discord_table(
        ["Ticker", "AI Score", "Buy&Hold", "Dir%", "IC", "WorstDip"],
        wf_rows,
        alignments=["l", "r", "r", "r", "r", "r"],
        max_col_width=10,
    )
    wf_guide = format_column_guide(
        [
            ("AI Score", "TimesFM Sharpe (higher = better risk-adjusted gain)"),
            ("Buy&Hold", "just buying and holding Sharpe"),
            ("Dir%", "% of days AI called up/down right"),
            ("WorstDip", "largest drop from peak"),
        ]
    )
    dm_txt = f"`{summary['dm_better']}/{summary['dm_total']}`" if summary["dm_total"] else "`n/a`"
    plots = run_dir / "plots"
    images = [plots / "regime_comparison.png"] + [plots / f"{t['ticker']}_equity_curves.png" for t in summary["per_ticker"]]
    images = [p for p in images if p.exists()][:10]
    embeds = [
        {
            "title": f"🧪 {spec.name}: {spec.blurb}"[:250],
            "description": _trim_embed_text(
                f"`{meta['target_type']}` · `{meta['window_mode']}` window · ctx `{meta['context_length']}` · h=`{meta['horizon']}` · "
                f"`{meta['strategy_mode']}` · `{meta['transaction_cost_bps']}` bps · {elapsed / 60:.1f} min\n"
                f"{wf_tbl}\n{wf_guide}\n"
                f"**Beats Buy & Hold:** `{summary['beats_bh']}/{summary['n_tickers']}` · "
                f"**Stat. Wins vs Baselines:** {dm_txt} · Folder: `outputs/{run_dir.name}`",
                3950,
            ),
            "color": 0x10B981 if summary["beats_bh"] * 2 > summary["n_tickers"] else 0x38BDF8,
            "timestamp": _now(),
            "footer": FOOTER,
        }
    ]
    for i, img in enumerate(images):
        if i == 0:
            embeds[0]["image"] = {"url": f"attachment://{img.name}"}
        else:
            embeds.append({"title": img.stem.replace("_", " "), "color": 0x38BDF8, "image": {"url": f"attachment://{img.name}"}})
    return _post("backtests", {"username": "TimesFM Research Lab", "embeds": embeds[:10]}, images, discord)


def post_leaderboard(sweep_id: str, rows: list[dict], failures: list[str], elapsed: float, discord: bool, sweep_dir: Path) -> str:
    df = pd.DataFrame(
        [
            {
                "run": r["name"],
                "avg_sharpe": r["avg_sharpe"],
                "avg_bh_sharpe": r["avg_bh_sharpe"],
                "avg_dir_acc": r["avg_dir_acc"],
                "avg_calib_mae": r["avg_calib"],
                "beats_bh": f"{r['beats_bh']}/{r['n_tickers']}",
                "dm_wins": f"{r['dm_better']}/{r['dm_total']}",
                "run_id": r["run_id"],
            }
            for r in rows
        ]
    )
    if df.empty:
        return "no walk-forward results"
    df = df.sort_values("avg_sharpe", ascending=False).reset_index(drop=True)
    df.to_csv(sweep_dir / "leaderboard.csv", index=False)
    medals = ["🥇", "🥈", "🥉"]
    lb_rows = [
        [
            f"#{i + 1}",
            str(r["run"]),
            _fmt(r["avg_sharpe"]),
            _fmt(r["avg_bh_sharpe"]),
            f"{_fmt(r['avg_dir_acc'] * 100, '.1f')}%",
            str(r["beats_bh"]),
            str(r["dm_wins"]),
        ]
        for i, r in df.iterrows()
    ]
    lb_tbl = format_discord_table(
        ["#", "Run", "AI", "B&H", "Dir%", "Beat", "Wins"],
        lb_rows,
        alignments=["r", "l", "r", "r", "r", "r", "r"],
        max_col_width=17,
    )
    lb_guide = format_column_guide(
        [
            ("AI / B&H", "average Sharpe of AI strategy vs buy & hold"),
            ("Dir%", "% of days called right"),
            ("Beat", "tickers beating buy & hold"),
            ("Wins", "statistically significant wins vs baselines"),
        ]
    )
    podium = " · ".join(f"{medals[i]} **{df.loc[i, 'run']}** (`{_fmt(df.loc[i, 'avg_sharpe'])}`)" for i in range(min(3, len(df))))
    fail_txt = f"\n⚠️ Failed: {', '.join(failures)}" if failures else ""
    payload = {
        "username": "Sentinel AI · Leaderboard",
        "embeds": [
            {
                "title": f"🏆 Experiment Leaderboard · sweep {sweep_id}",
                "description": _trim_embed_text(
                    f"{podium}\n{lb_tbl}\n{lb_guide}\nTotal wall time {elapsed / 60:.1f} min.{fail_txt}",
                    3950,
                ),
                "color": 0xEAB308,
                "timestamp": _now(),
                "footer": FOOTER,
            }
        ],
    }
    return _post("leaderboard", payload, None, discord)


# --------------------------------------------------------------------------- orchestration


def _run_subprocess(cmd: list[str], log_path: Path) -> tuple[int, float]:
    t0 = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    return proc.returncode, time.time() - t0


def _post_failure(name: str, log_path: Path, discord: bool) -> None:
    tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-12:])[-1500:]
    payload = {
        "username": "TimesFM Research Lab",
        "embeds": [{"title": f"❌ {name} failed", "description": f"```\n{tail}\n```", "color": 0xF43F5E, "timestamp": _now()}],
    }
    _post("backtests", payload, None, discord)


def orchestrate(args: argparse.Namespace) -> int:
    sweep_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    sweep_dir = OUTPUTS / "sweeps" / sweep_id
    (sweep_dir / "logs").mkdir(parents=True, exist_ok=True)
    discord = not args.no_discord

    wf = [s for s in WALK_FORWARD if not args.only or s.name in args.only]
    desks = [d for d in DESK_JOBS if not args.only or d in args.only]
    print(f"Sweep {sweep_id}: {len(wf)} walk-forward + {len(desks)} desk jobs on {args.workers} workers -> {sweep_dir}", flush=True)

    if discord and wf:
        listing = "\n".join(f"• **{s.name}**: {s.blurb}" for s in wf)
        _post(
            "leaderboard",
            {
                "username": "TimesFM Leaderboard",
                "embeds": [
                    {
                        "title": f"🚀 Experiment sweep {sweep_id} started",
                        "description": (
                            f"{len(wf)} walk-forward experiments + {len(desks)} desk jobs running in parallel on the RTX 5080 "
                            f"({args.workers} at a time).\n{listing}"
                        )[:4000],
                        "color": 0x6366F1,
                        "timestamp": _now(),
                    }
                ],
            },
            None,
            True,
        )

    results: list[dict] = []
    failures: list[str] = []
    t_start = time.time()

    def run_wf(spec: WalkForwardSpec) -> str:
        run_id = f"sweep{sweep_id}_{spec.name}"
        log = sweep_dir / "logs" / f"{spec.name}.log"
        code, elapsed = _run_subprocess([sys.executable, "scripts/run_experiment.py", "--run-id", run_id, *spec.args], log)
        run_dir = OUTPUTS / run_id
        if code != 0 or not (run_dir / "summary_overall.csv").exists():
            failures.append(spec.name)
            _post_failure(spec.name, log, discord)
            return f"{spec.name}: FAILED (exit {code}, see {log})"
        summary = summarize_run(run_dir)
        summary["name"] = spec.name
        results.append(summary)
        status = post_walk_forward(spec, run_dir, summary, elapsed, discord)
        return f"{spec.name}: avg Sharpe {summary['avg_sharpe']:.2f} vs B&H {summary['avg_bh_sharpe']:.2f} ({elapsed / 60:.1f} min) · {status}"

    def run_desk(name: str) -> str:
        log = sweep_dir / "logs" / f"{name}.log"
        cmd = [sys.executable, "scripts/run_experiment_suite.py", "--job", name, "--sweep-dir", str(sweep_dir)]
        if not discord:
            cmd.append("--no-discord")
        code, elapsed = _run_subprocess(cmd, log)
        if code != 0:
            failures.append(name)
            _post_failure(name, log, discord)
            return f"{name}: FAILED (exit {code}, see {log})"
        return f"{name}: done in {elapsed / 60:.1f} min"

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_desk, d) for d in desks] + [pool.submit(run_wf, s) for s in wf]
        for fut in as_completed(futures):
            try:
                print(fut.result(), flush=True)
            except Exception:
                traceback.print_exc()

    elapsed = time.time() - t_start
    if wf:
        print(post_leaderboard(sweep_id, results, failures, elapsed, discord, sweep_dir), flush=True)
    print(f"Sweep finished in {elapsed / 60:.1f} min. Failures: {failures or 'none'}", flush=True)
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run TimesFM experiments in parallel and publish them to Discord.")
    parser.add_argument("--workers", type=int, default=4, help="Jobs to run at once (each loads TimesFM on the GPU).")
    parser.add_argument("--only", nargs="+", default=None, help="Run only these job names (see --list).")
    parser.add_argument("--no-discord", action="store_true", help="Run without posting to Discord.")
    parser.add_argument("--list", action="store_true", help="List job names and exit.")
    parser.add_argument("--job", choices=sorted(DESK_FUNCS), help=argparse.SUPPRESS)
    parser.add_argument("--sweep-dir", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.list:
        for s in WALK_FORWARD:
            print(f"{s.name:<18} walk-forward  {s.blurb}")
        for name, blurb in DESK_JOBS.items():
            print(f"{name:<18} desk          {blurb}")
        return 0
    if args.job:
        sweep_dir = Path(args.sweep_dir or OUTPUTS / "sweeps" / "adhoc")
        sweep_dir.mkdir(parents=True, exist_ok=True)
        print(DESK_FUNCS[args.job](sweep_dir, not args.no_discord), flush=True)
        return 0
    return orchestrate(args)


if __name__ == "__main__":
    sys.exit(main())
