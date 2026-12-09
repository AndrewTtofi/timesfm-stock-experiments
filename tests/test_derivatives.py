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

    # Bull Put Spread (Credit): short 490 put @ 6, long 480 put @ 3 -> credit 300, max loss -700, BE 487, assignment 49000
    bp = compute_option_payoff("Bull Put Spread (Credit)", spot, 490.0, 6.0, contracts=1, strike_secondary=480.0, premium_secondary=3.0)
    assert bp.max_profit == 300.0
    assert bp.max_loss == -700.0
    assert bp.breakeven == 487.0
    assert bp.assignment_capital == 49_000.0
    assert bp.is_credit is True

    # Bear Call Spread (Credit): short 510 call @ 5, long 520 call @ 2 -> credit 300, max loss -700, BE 513
    bc = compute_option_payoff("Bear Call Spread (Credit)", spot, 510.0, 5.0, contracts=1, strike_secondary=520.0, premium_secondary=2.0)
    assert bc.max_profit == 300.0
    assert bc.max_loss == -700.0
    assert bc.breakeven == 513.0

    # Iron Condor (Credit): 480/490 put spread ($2 credit) + 510/520 call spread ($2 credit) -> total $400 credit, max loss -$600, BEs 486 & 514
    ic = compute_option_payoff(
        "Iron Condor (Credit)",
        spot,
        490.0,
        5.0,
        contracts=1,
        strike_secondary=480.0,
        premium_secondary=3.0,
        strike_third=510.0,
        premium_third=5.0,
        strike_fourth=520.0,
        premium_fourth=3.0,
        tfm_mid_price=500.0,
        tfm_lo10_price=485.0,
        tfm_hi90_price=515.0,
    )
    assert ic.max_profit == 400.0
    assert ic.max_loss == -600.0
    assert ic.breakeven == 486.0
    assert ic.breakeven_upper == 514.0
    assert 60.0 <= ic.prob_profit_pct <= 90.0

    # Same-Expiry Collar: own at 500, long 490 put @ 6, short 515 call @ 5 -> net opt -1, basis 501, max loss -1100, max profit +1400
    col = compute_option_payoff("Collar (Same-Expiry Protective)", spot, 490.0, 6.0, contracts=1, strike_secondary=515.0, premium_secondary=5.0)
    assert col.breakeven == 501.0
    assert col.max_loss == -1100.0
    assert col.max_profit == 1400.0
    assert col.assignment_capital == 50_000.0


def test_futures_directory_has_valid_multipliers() -> None:
    assert len(FUTURES_DIRECTORY) >= 12
    for sym, info in FUTURES_DIRECTORY.items():
        assert float(info["multiplier"]) > 0
        assert float(info["micro_multiplier"]) > 0
        assert info["name"]
        assert info["description"]
