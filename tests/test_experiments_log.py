from __future__ import annotations

from pathlib import Path

from src.trading.experiments_log import ExperimentsLog


def test_experiments_log_crud_and_search(tmp_path: Path) -> None:
    log = ExperimentsLog(db_path=tmp_path / "exp.db")

    id1 = log.log_experiment(
        exp_type="Stock/ETF Plan",
        title="Stock/ETF 3-Plan ($1,000 · Balanced)",
        budget=1_000.0,
        risk_profile="Balanced",
        horizon="3 Months",
        tickers=["SPY", "BND", "SGOV"],
        headline="Expected $1,037 (86% prob.)",
        key_metric="Expected $1,037",
        inputs={"amount": 1_000.0},
        details=[{"plan": "Plan B", "best_match": True}],
    )
    id2 = log.log_experiment(
        exp_type="Options Plan",
        title="Options 3-Plan ($1,000 · Conservative)",
        budget=1_000.0,
        risk_profile="Conservative",
        horizon="30–45 DTE",
        tickers=["TLT", "GLD"],
        headline="TLT Bear Call Spread",
        key_metric="Max Gain $27 / Loss -$273",
        inputs={"budget": 1_000.0},
        details=[{"plan": "Plan A"}],
    )

    all_df = log.list_experiments()
    assert len(all_df) == 2

    opt_only = log.list_experiments(exp_type="Options Plan")
    assert len(opt_only) == 1
    assert int(opt_only.iloc[0]["id"]) == id2

    log.update_note(id1, "Adopted on paper for 30 days")
    rec = log.get_experiment(id1)
    assert rec is not None
    assert rec["notes"] == "Adopted on paper for 30 days"
    assert rec["inputs"]["amount"] == 1_000.0

    search_hit = log.list_experiments(search="30 days")
    assert len(search_hit) == 1
    assert int(search_hit.iloc[0]["id"]) == id1

    log.delete_experiment(id2)
    assert len(log.list_experiments()) == 1


def test_live_tracker_option_leg_parser_and_closed_pnl() -> None:
    from src.trading.live_tracker import _parse_option_legs, mark_derivatives_position_live

    legs = _parse_option_legs("Long $130P / Short $120P (Debit $4.19)")
    assert legs == [("Long", 130.0, "P"), ("Short", 120.0, "P")]

    closed = mark_derivatives_position_live(
        {
            "status": "CLOSED",
            "asset_type": "Options",
            "ticker": "NVDA",
            "strategy": "Bear Put Spread",
            "direction": "Bearish",
            "legs_summary": "Long $130P / Short $120P (Debit $4.19)",
            "expiration": "2027-01-15",
            "contracts": 1.0,
            "entry_spot": 129.86,
            "capital_reserved": 419.0,
            "realized_pnl": 120.0,
        },
        price_cache={"NVDA": 125.0},
    )
    assert closed.invested == 419.0
    assert closed.current_value == 539.0
    assert closed.pnl_dollars == 120.0
    assert abs(closed.pnl_pct - 28.64) < 0.05


def test_explain_position_eli5_outputs_plain_english() -> None:
    from src.trading.plain_english import explain_position_eli5

    msg = explain_position_eli5(
        ticker="NVDA",
        invested=419.0,
        current_value=500.0,
        pnl_dollars=81.0,
        pnl_pct=19.3,
        opened_str="2026-12-09 12:00 UTC",
        direction="Bearish",
        max_loss=419.0,
        max_profit=581.0,
    )
    assert "NVDA" in msg
    assert "$419.00" in msg
    assert "go DOWN" in msg
    assert "winning so far" in msg
