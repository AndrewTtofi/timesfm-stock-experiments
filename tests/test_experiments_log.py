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
