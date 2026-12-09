from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.markets.derivatives import OptionsChainSnapshot, compute_option_payoff
from src.trading.derivatives_paper import DerivativesPaperJournal
from src.trading.derivatives_planner import (
    _build_affordable_option_trade,
    _build_futures_or_proxy_leg,
)


def _mock_chain(spot: float = 100.0) -> OptionsChainSnapshot:
    strikes = np.arange(85.0, 116.0, 1.0)
    calls = pd.DataFrame(
        {
            "strike": strikes,
            "bid": np.maximum(0.20, np.maximum(spot - strikes, 0.0) + 3.2 * np.exp(-0.08 * np.abs(strikes - spot))),
            "ask": np.maximum(0.25, np.maximum(spot - strikes, 0.0) + 3.3 * np.exp(-0.08 * np.abs(strikes - spot))),
            "lastPrice": np.maximum(0.22, np.maximum(spot - strikes, 0.0) + 3.25 * np.exp(-0.08 * np.abs(strikes - spot))),
            "impliedVolatility": 0.22,
            "openInterest": 1500,
            "volume": 300,
        }
    )
    calls["mid"] = 0.5 * (calls["bid"] + calls["ask"])

    puts = pd.DataFrame(
        {
            "strike": strikes,
            "bid": np.maximum(0.20, np.maximum(strikes - spot, 0.0) + 3.2 * np.exp(-0.08 * np.abs(strikes - spot))),
            "ask": np.maximum(0.25, np.maximum(strikes - spot, 0.0) + 3.3 * np.exp(-0.08 * np.abs(strikes - spot))),
            "lastPrice": np.maximum(0.22, np.maximum(strikes - spot, 0.0) + 3.25 * np.exp(-0.08 * np.abs(strikes - spot))),
            "impliedVolatility": 0.23,
            "openInterest": 1500,
            "volume": 300,
        }
    )
    puts["mid"] = 0.5 * (puts["bid"] + puts["ask"])

    return OptionsChainSnapshot(
        ticker="SPY",
        spot_price=spot,
        expiration="2027-01-15",
        dte_calendar=37,
        dte_trading=26,
        atm_strike=spot,
        atm_call_mid=3.25,
        atm_put_mid=3.25,
        atm_straddle_dollars=6.50,
        market_implied_move_pct=6.5,
        atm_iv_pct=22.5,
        put_call_oi_ratio=1.0,
        put_call_vol_ratio=1.0,
        atm_spread_pct=1.8,
        strike_spacing_pct=1.0,
        liquidity_grade="EXCELLENT (1.8% spread)",
        ex_dividend_warning="None before expiration",
        earnings_warning="None before expiration",
        calls=calls,
        puts=puts,
    )


def test_bear_put_spread_payoff_math() -> None:
    pf = compute_option_payoff(
        strategy="Bear Put Spread",
        spot_price=100.0,
        strike_primary=100.0,
        premium_primary=4.0,
        contracts=1,
        strike_secondary=95.0,
        premium_secondary=1.8,
        tfm_mid_price=96.0,
        tfm_lo10_price=90.0,
        tfm_hi90_price=103.0,
    )
    assert abs(pf.net_cash_flow - (-220.0)) < 1e-6
    assert abs(pf.max_loss - (-220.0)) < 1e-6
    assert abs(pf.max_profit - 280.0) < 1e-6
    assert abs(pf.breakeven - 97.8) < 1e-6
    assert 50.0 < pf.prob_profit_pct < 90.0


def test_options_builder_respects_budget_across_strategies() -> None:
    snap = _mock_chain(100.0)
    budget = 450.0
    for strat in (
        "Bull Put Spread (Credit)",
        "Bear Call Spread (Credit)",
        "Iron Condor (Credit)",
        "Bull Call Spread",
        "Bear Put Spread",
    ):
        leg = _build_affordable_option_trade(
            snap=snap,
            strategy=strat,
            max_capital=budget,
            tfm_mid=102.0,
            tfm_lo10=94.0,
            tfm_hi90=109.0,
        )
        assert leg is not None, f"Expected affordable leg for {strat}"
        assert leg.capital_required <= budget + 1e-6
        assert leg.max_loss <= budget + 1e-6
        assert leg.contracts >= 1


def test_futures_leg_respects_margin_guardrails() -> None:
    row = pd.Series(
        {
            "Ticker": "ES=F",
            "Current Price ($)": 5800.0,
            "Expected Low ($)": 5650.0,
            "Expected High ($)": 6000.0,
            "Projected Move (%)": 1.8,
            "Annual Risk (%)": 14.0,
            "Trend": "Strong Uptrend",
        }
    )
    # $1,000 budget must safely fall back to unlevered ETF Proxy (zero margin-call risk)
    small_leg = _build_futures_or_proxy_leg(
        row=row,
        max_margin_slot=650.0,
        account_budget=1_000.0,
        allow_short=True,
        prefer_etf_proxy=True,
    )
    assert small_leg is not None
    assert "Proxy" in small_leg.mode
    assert small_leg.trade_symbol == "SPY"

    # $10,000 budget with $3,500 slot cleanly sizes CME Micro E-mini S&P 500 (MES=F)
    med_leg = _build_futures_or_proxy_leg(
        row=row,
        max_margin_slot=3_500.0,
        account_budget=10_000.0,
        allow_short=True,
        prefer_etf_proxy=False,
    )
    assert med_leg is not None
    assert med_leg.mode == "Micro Futures"
    assert med_leg.trade_symbol == "MES=F"
    assert med_leg.contracts >= 1.0
    assert med_leg.margin_required <= 3_500.0
    assert med_leg.dollar_risk_to_stop <= 1_400.0


def test_derivatives_paper_journal_lifecycle(tmp_path: Path) -> None:
    db_file = tmp_path / "deriv_test.db"
    journal = DerivativesPaperJournal(db_path=db_file)
    pid = journal.open_position(
        asset_type="Options",
        plan_title="Plan A · High-Probability Income",
        ticker="SPY",
        strategy="Bull Put Spread (Credit)",
        direction="Bullish",
        legs_summary="Short $560P / Long $555P (Credit $1.40)",
        expiration="2027-01-15",
        contracts=1,
        entry_spot=580.0,
        capital_reserved=360.0,
        max_profit=140.0,
        max_loss=360.0,
        stop_level=558.0,
        target_level=590.0,
        management_rule="Close at 50% max profit or 21 DTE.",
    )
    df_open = journal.list_positions(asset_type="Options", status="OPEN")
    assert len(df_open) == 1
    assert int(df_open.iloc[0]["id"]) == pid

    journal.close_position(pid, exit_spot=588.0, realized_pnl=75.0)
    df_closed = journal.list_positions(asset_type="Options", status="CLOSED")
    assert len(df_closed) == 1
    assert abs(float(df_closed.iloc[0]["realized_pnl"]) - 75.0) < 1e-6
