from __future__ import annotations

from src.markets.derivatives import FUTURES_DIRECTORY, compute_option_payoff


def test_options_payoffs_all_five_strategies() -> None:
    spot = 500.0

    # Long Call: strike 500, premium 10 -> breakeven 510, max loss -1000
    lc = compute_option_payoff("Long Call", spot, 500.0, 10.0, contracts=1, tfm_mid_price=510.0, tfm_lo10_price=480.0, tfm_hi90_price=540.0)
    assert lc.breakeven == 510.0
    assert lc.max_loss == -1000.0
    assert lc.max_profit is None
    assert 40.0 <= lc.prob_profit_pct <= 60.0

    # Long Put: strike 500, premium 8 -> breakeven 492, max loss -800
    lp = compute_option_payoff("Long Put", spot, 500.0, 8.0, contracts=1)
    assert lp.breakeven == 492.0
    assert lp.max_loss == -800.0

    # Covered Call: own at 500, sell 515 call for 6 -> max profit (15 + 6) * 100 = 2100, breakeven 494
    cc = compute_option_payoff("Covered Call", spot, 515.0, 6.0, contracts=1)
    assert cc.breakeven == 494.0
    assert cc.max_profit == 2100.0

    # Cash-Secured Put: sell 490 put for 5 -> max profit 500, breakeven 485
    csp = compute_option_payoff("Cash-Secured Put", spot, 490.0, 5.0, contracts=1)
    assert csp.breakeven == 485.0
    assert csp.max_profit == 500.0

    # Bull Call Spread: long 500 call @ 12, short 515 call @ 5 -> debit 700, max profit (15-7)*100 = 800
    bcs = compute_option_payoff("Bull Call Spread", spot, 500.0, 12.0, contracts=1, strike_secondary=515.0, premium_secondary=5.0)
    assert bcs.breakeven == 507.0
    assert bcs.max_loss == -700.0
    assert bcs.max_profit == 800.0


def test_futures_directory_has_valid_multipliers() -> None:
    assert len(FUTURES_DIRECTORY) >= 12
    for sym, info in FUTURES_DIRECTORY.items():
        assert float(info["multiplier"]) > 0
        assert float(info["micro_multiplier"]) > 0
        assert info["name"]
        assert info["description"]
