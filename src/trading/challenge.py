from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from src.trading.broker_bridge import fetch_realtime_quote, get_alpaca_account_info
from src.trading.paper_broker import LocalPaperBroker

DEFAULT_CHALLENGE_PATH = Path("data/challenge_state.json")


@dataclass
class ChallengeConfig:
    active: bool = True
    name: str = "30-Day Alpaca Paper Challenge (TimesFM vs. S&P 500)"
    start_date: str = "2026-12-09"
    duration_days: int = 30
    end_date: str = "2027-01-08"
    initial_capital: float = 100_000.0
    initial_deployed: float = 27_388.19
    account_source: str = "ALPACA_DEMO"  # "ALPACA_DEMO" | "LOCAL_PAPER" | "ALPACA_LIVE"
    benchmark_ticker: str = "SPY"
    benchmark_start_price: float = 723.02
    goal_note: str = "Beat S&P 500 (SPY) or achieve smoother risk-adjusted growth over 30 days using Full-Auto Paper + VIX/Fed Safety Shields."


@dataclass
class LiveChallengeStatus:
    config: ChallengeConfig
    day_number: int
    days_remaining: int
    progress_pct: float
    is_finished: bool
    current_equity: float
    current_cash: float
    invested_value: float
    pnl_dollars: float
    return_pct: float
    benchmark_live_price: float
    benchmark_return_pct: float
    alpha_vs_benchmark_pct: float
    verdict_plain: str


def load_challenge_config(path: str | Path = DEFAULT_CHALLENGE_PATH) -> ChallengeConfig:
    p = Path(path)
    if not p.exists():
        cfg = ChallengeConfig()
        save_challenge_config(cfg, p)
        return cfg
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        valid = set(ChallengeConfig.__dataclass_fields__.keys())
        return ChallengeConfig(**{k: v for k, v in raw.items() if k in valid})
    except Exception:
        return ChallengeConfig()


def save_challenge_config(cfg: ChallengeConfig, path: str | Path = DEFAULT_CHALLENGE_PATH) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    os.replace(tmp, p)


def start_new_challenge(
    name: str,
    duration_days: int,
    initial_capital: float,
    account_source: str = "ALPACA_DEMO",
    benchmark_ticker: str = "SPY",
    goal_note: str = "",
    path: str | Path = DEFAULT_CHALLENGE_PATH,
) -> ChallengeConfig:
    today = datetime.now(timezone.utc).date()
    end_d = today + timedelta(days=max(1, int(duration_days)))
    bm_px, _ = fetch_realtime_quote(benchmark_ticker, fallback=0.0)
    cfg = ChallengeConfig(
        active=True,
        name=name.strip() or f"{duration_days}-Day TimesFM Challenge",
        start_date=today.isoformat(),
        duration_days=max(1, int(duration_days)),
        end_date=end_d.isoformat(),
        initial_capital=float(initial_capital),
        initial_deployed=0.0,
        account_source=account_source,
        benchmark_ticker=benchmark_ticker.strip().upper() or "SPY",
        benchmark_start_price=round(bm_px, 2),
        goal_note=goal_note.strip() or f"Outperform {benchmark_ticker.upper()} with disciplined risk control.",
    )
    save_challenge_config(cfg, path)
    return cfg


def compute_live_challenge_status(
    cfg: ChallengeConfig | None = None,
    today_override: date | None = None,
    equity_override: tuple[float, float] | None = None,
    benchmark_price_override: float | None = None,
) -> LiveChallengeStatus:
    """Calculate live Day X/N progress, current return, SPY benchmark return, and Alpha."""
    c = cfg or load_challenge_config()
    today = today_override or datetime.now(timezone.utc).date()
    try:
        start_d = date.fromisoformat(c.start_date)
    except Exception:
        start_d = today
    elapsed = max((today - start_d).days, 0)
    day_num = min(elapsed + 1, c.duration_days)
    days_rem = max(c.duration_days - elapsed, 0)
    prog_pct = min(max((elapsed / max(c.duration_days, 1)) * 100.0, 0.0), 100.0)
    is_finished = elapsed >= c.duration_days

    if equity_override is not None:
        cur_eq, cur_cash = equity_override
    elif c.account_source == "ALPACA_DEMO":
        try:
            info = get_alpaca_account_info("DEMO")
            cur_eq, cur_cash = float(info["equity"]), float(info["cash"])
        except Exception:
            cur_eq, cur_cash = c.initial_capital, c.initial_capital
    elif c.account_source == "ALPACA_LIVE":
        try:
            info = get_alpaca_account_info("LIVE")
            cur_eq, cur_cash = float(info["equity"]), float(info["cash"])
        except Exception:
            cur_eq, cur_cash = c.initial_capital, c.initial_capital
    else:
        bk = LocalPaperBroker()
        pos_raw = bk.get_positions_raw()
        live_p = {s: fetch_realtime_quote(s, fallback=p["avg_cost"])[0] for s, p in pos_raw.items()}
        snap = bk.get_snapshot(live_p, record_history=False)
        cur_eq, cur_cash = float(snap.total_equity), float(snap.cash)

    invested_val = max(cur_eq - cur_cash, 0.0)
    pnl_d = cur_eq - c.initial_capital
    ret_pct = (pnl_d / c.initial_capital) * 100.0 if c.initial_capital > 0 else 0.0

    if benchmark_price_override is not None:
        bm_live = float(benchmark_price_override)
    else:
        bm_live, _ = fetch_realtime_quote(c.benchmark_ticker, fallback=c.benchmark_start_price)

    bm_ret = ((bm_live / c.benchmark_start_price) - 1.0) * 100.0 if c.benchmark_start_price > 0 else 0.0
    alpha = ret_pct - bm_ret

    if abs(alpha) < 0.05:
        verdict = f"Neck-and-neck with {c.benchmark_ticker} right now ({alpha:+.2f}% difference)."
    elif alpha > 0:
        verdict = f"BEATING {c.benchmark_ticker} by +{alpha:.2f}% so far!"
    else:
        verdict = f"Trailing {c.benchmark_ticker} by {abs(alpha):.2f}% right now ({days_rem} days left)."

    return LiveChallengeStatus(
        config=c,
        day_number=day_num,
        days_remaining=days_rem,
        progress_pct=round(prog_pct, 1),
        is_finished=is_finished,
        current_equity=round(cur_eq, 2),
        current_cash=round(cur_cash, 2),
        invested_value=round(invested_val, 2),
        pnl_dollars=round(pnl_d, 2),
        return_pct=round(ret_pct, 2),
        benchmark_live_price=round(bm_live, 2),
        benchmark_return_pct=round(bm_ret, 2),
        alpha_vs_benchmark_pct=round(alpha, 2),
        verdict_plain=verdict,
    )
