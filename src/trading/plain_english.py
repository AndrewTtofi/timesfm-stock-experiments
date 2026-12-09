from __future__ import annotations

from src.trading.derivatives_planner import (
    OptionTradeLeg,
    RecommendedFuturesPlan,
    RecommendedOptionsPlan,
)
from src.trading.planner import PlannerInputs, RecommendedPlan


def explain_stock_plan_eli5(plan: RecommendedPlan, inputs: PlannerInputs) -> dict[str, object]:
    """Translate a Stock/ETF plan into super simple, zero-jargon 5-year-old English."""
    sc = plan.scenario
    net_med = sc.expected_final - sc.total_contributed
    net_lo = sc.downside_10_final - sc.total_contributed
    net_hi = sc.upside_90_final - sc.total_contributed

    n = len(plan.holdings)
    one_liner = (
        f"You are splitting your ${inputs.amount:,.0f} into {n} different baskets so that if one goes down, "
        f"the others help protect you."
    )

    steps: list[str] = []
    for idx, h in enumerate(plan.holdings, start=1):
        role_simple = {
            "Cash / T-Bills": "super safe cash that earns interest",
            "Defensive / Bond": "calm government/company IOUs that steady the ride",
            "Inflation Hedge": "gold, which often holds value when prices rise",
            "Core Equity": "a big basket of strong US companies",
            "Growth Leader": "a fast-growing company (bigger ups and downs)",
            "Crypto": "digital currency (very bumpy rollercoaster!)",
        }.get(h.role, h.role.lower())
        steps.append(
            f"Step {idx}: Buy **${h.dollars:,.2f}** of **{h.ticker}** ({h.name}) — that's about **{h.shares:.4f} shares** "
            f"({role_simple})."
        )

    outcomes = [
        f"**Most likely (normal weather):** Your ${sc.total_contributed:,.0f} becomes about **${sc.expected_final:,.0f}** ({net_med:+,.0f}).",
        f"**Good luck (sunny weather):** Could grow to **${sc.upside_90_final:,.0f}** ({net_hi:+,.0f}).",
        f"**Bad luck (rainy weather):** Could dip to **${sc.downside_10_final:,.0f}** ({net_lo:+,.0f}).",
        f"**Odds of ending ahead:** About **{sc.prob_profit:.0f} out of 100** simulated futures finished in profit.",
    ]

    exact_words = (
        "In your broker app (or click 'Adopt in Paper Portfolio' above to practice with fake money): "
        "search each ticker one by one, choose **Buy in Dollars**, type the exact dollar amount above, and submit."
    )
    return {
        "one_liner": one_liner,
        "steps": steps,
        "outcomes": outcomes,
        "exact_words": exact_words,
        "simple_rule": "Check once a month. Never panic on one red day — only review if an asset falls below its Stop Alert price.",
    }


def _explain_option_leg_eli5(t: OptionTradeLeg) -> tuple[str, str]:
    """Return (simple_explanation, exact_broker_order_words) for one option trade."""
    if t.strategy == "Bull Put Spread (Credit)":
        simple = (
            f"For **{t.ticker}** (currently ${t.spot_price:,.2f}): you act like an insurance company and bet it stays "
            f"**ABOVE {t.breakeven_text}** by **{t.expiration}** ({t.dte_calendar} days). "
            f"You put aside **${t.capital_required:,.0f}** as a safety deposit to try to earn **+${t.max_profit or 0:,.0f}**."
        )
        words = (
            f"Open **{t.ticker}** → Options → Date **{t.expiration}** → Vertical Put Spread → "
            f"**{t.legs_summary}** × **{t.contracts} contract(s)** → Order Type: **LIMIT (Net Credit)**."
        )
    elif t.strategy == "Bear Call Spread (Credit)":
        simple = (
            f"For **{t.ticker}** (currently ${t.spot_price:,.2f}): you collect cash upfront and bet it stays "
            f"**BELOW {t.breakeven_text}** by **{t.expiration}** ({t.dte_calendar} days). "
            f"Safety deposit: **${t.capital_required:,.0f}** to try to earn **+${t.max_profit or 0:,.0f}**."
        )
        words = (
            f"Open **{t.ticker}** → Options → Date **{t.expiration}** → Vertical Call Spread → "
            f"**{t.legs_summary}** × **{t.contracts} contract(s)** → Order Type: **LIMIT (Net Credit)**."
        )
    elif t.strategy == "Iron Condor (Credit)":
        simple = (
            f"For **{t.ticker}** (currently ${t.spot_price:,.2f}): you bet the price stays **calm inside {t.breakeven_text}** "
            f"until **{t.expiration}**. Safety deposit: **${t.capital_required:,.0f}** to try to earn **+${t.max_profit or 0:,.0f}**."
        )
        words = (
            f"Open **{t.ticker}** → Options → Date **{t.expiration}** → Iron Condor → "
            f"**{t.legs_summary}** × **{t.contracts} contract(s)** → Order Type: **LIMIT (Net Credit)**."
        )
    elif t.strategy == "Bull Call Spread":
        simple = (
            f"For **{t.ticker}** (currently ${t.spot_price:,.2f}): you pay **${t.capital_required:,.0f}** upfront to bet the price goes **UP above {t.breakeven_text}** "
            f"by **{t.expiration}**. Max win: **+${t.max_profit or 0:,.0f}**. Max loss: **-${t.max_loss:,.0f}**."
        )
        words = (
            f"Open **{t.ticker}** → Options → Date **{t.expiration}** → Vertical Call Spread → "
            f"**{t.legs_summary}** × **{t.contracts} contract(s)** → Order Type: **LIMIT (Net Debit)**."
        )
    elif t.strategy == "Bear Put Spread":
        simple = (
            f"For **{t.ticker}** (currently ${t.spot_price:,.2f}): you pay **${t.capital_required:,.0f}** upfront to bet the price goes **DOWN below {t.breakeven_text}** "
            f"by **{t.expiration}**. Max win: **+${t.max_profit or 0:,.0f}**. Max loss: **-${t.max_loss:,.0f}**."
        )
        words = (
            f"Open **{t.ticker}** → Options → Date **{t.expiration}** → Vertical Put Spread → "
            f"**{t.legs_summary}** × **{t.contracts} contract(s)** → Order Type: **LIMIT (Net Debit)**."
        )
    else:
        up_down = "UP" if t.direction == "Bullish" else "DOWN"
        simple = (
            f"For **{t.ticker}** (currently ${t.spot_price:,.2f}): you pay **${t.capital_required:,.0f}** to bet the price moves **{up_down}** past **{t.breakeven_text}** "
            f"by **{t.expiration}**. You can NEVER lose more than **${t.max_loss:,.0f}**."
        )
        words = (
            f"Open **{t.ticker}** → Options → Date **{t.expiration}** → **{t.legs_summary}** × **{t.contracts} contract(s)** → Order Type: **LIMIT**."
        )
    return simple, words


def explain_options_plan_eli5(plan: RecommendedOptionsPlan) -> dict[str, object]:
    """Translate an Options plan into super simple, zero-jargon 5-year-old English."""
    mp_txt = "uncapped (the bigger the move, the more you make)" if plan.total_max_profit is None else f"+${plan.total_max_profit:,.0f}"
    one_liner = (
        f"Out of your ${plan.budget:,.0f}, you only use ${plan.capital_deployed:,.0f} for {len(plan.trades)} safety-capped option trade(s) "
        f"and keep ${plan.cash_reserve:,.0f} safely sitting in cash."
    )
    steps: list[str] = []
    broker_lines: list[str] = []
    for idx, t in enumerate(plan.trades, start=1):
        simple, words = _explain_option_leg_eli5(t)
        steps.append(f"Trade {idx}: {simple}")
        broker_lines.append(f"Order {idx}: {words}")

    outcomes = [
        f"**Best case (everything goes right):** You make up to **{mp_txt}**.",
        f"**Worst case (everything goes wrong):** You can NEVER lose more than **-${plan.total_max_loss:,.0f}** (your ${plan.cash_reserve:,.0f} cash reserve stays untouched!).",
        f"**Model odds of making money:** About **{plan.avg_prob_profit:.0f} out of 100**.",
    ]
    return {
        "one_liner": one_liner,
        "steps": steps,
        "outcomes": outcomes,
        "broker_lines": broker_lines,
        "simple_rule": "Always use a LIMIT order (never Market), take profit when you reach ~50–60% of max win, and close the trade when 21 days are left!",
    }


def explain_futures_plan_eli5(plan: RecommendedFuturesPlan) -> dict[str, object]:
    """Translate a Futures plan into super simple, zero-jargon 5-year-old English."""
    if plan.uses_etf_proxy:
        one_liner = (
            f"Because real futures contracts require bigger safety deposits, this plan puts ${plan.total_margin_used:,.0f} of your ${plan.budget:,.0f} "
            f"into safe regular ETFs that follow the exact same markets — with ZERO chance of owing extra money — and keeps ${plan.free_cash_buffer:,.0f} in cash."
        )
    else:
        one_liner = (
            f"You put down ${plan.total_margin_used:,.0f} as a security deposit (keeping ${plan.free_cash_buffer:,.0f} untouched as your safety cushion) "
            f"to control ${plan.total_notional:,.0f} worth of futures ({plan.effective_leverage:.1f}× size) with automatic safety brakes."
        )

    steps: list[str] = []
    broker_lines: list[str] = []
    for idx, p in enumerate(plan.positions, start=1):
        dir_word = "goes UP" if p.side == "LONG" else "goes DOWN"
        if "Proxy" in p.mode:
            steps.append(
                f"Step {idx}: Buy **${p.margin_required:,.0f}** of **{p.trade_symbol}** ({p.instrument_name}) betting it **{dir_word}**. "
                f"Safety brake at **${p.stop_price:,.2f}** (risk **-${p.dollar_risk_to_stop:,.0f}**); goal at **${p.target_price:,.2f}** (gain **+${p.dollar_gain_to_target:,.0f}**)."
            )
            broker_lines.append(
                f"Order {idx}: **BUY ${p.margin_required:,.0f}** of **{p.trade_symbol}** ({p.contracts:.4f} shares) · Stop alert **${p.stop_price:,.2f}** · Target **${p.target_price:,.2f}**."
            )
        else:
            act = "BUY (Long)" if p.side == "LONG" else "SELL (Short)"
            steps.append(
                f"Step {idx}: **{act} {int(p.contracts)}× {p.trade_symbol}** ({p.instrument_name}) betting the price **{dir_word}**. "
                f"Security deposit: **${p.margin_required:,.0f}**."
            )
            broker_lines.append(
                f"Order {idx}: Symbol **{p.trade_symbol}** → **{act} {int(p.contracts)} contract(s)** → "
                f"Attach Bracket **Stop-Loss at ${p.stop_price:,.2f}** (-${p.dollar_risk_to_stop:,.0f}) & **Take-Profit at ${p.target_price:,.2f}** (+${p.dollar_gain_to_target:,.0f})."
            )

    outcomes = [
        f"**If the plan hits its goal:** About **+${plan.total_target_gain:,.0f}** profit.",
        f"**If the safety brakes (stop-losses) trigger:** About **-${plan.total_risk_to_stops:,.0f}** loss.",
        f"**Cash kept safe on the side:** **${plan.free_cash_buffer:,.0f}** untouched.",
    ]
    return {
        "one_liner": one_liner,
        "steps": steps,
        "outcomes": outcomes,
        "broker_lines": broker_lines,
        "simple_rule": "NEVER enter a futures contract without attaching the Stop-Loss safety brake immediately — that's what protects your account!",
    }


def explain_position_eli5(
    ticker: str,
    invested: float,
    current_value: float,
    pnl_dollars: float,
    pnl_pct: float,
    opened_str: str,
    direction: str = "LONG",
    max_loss: float | None = None,
    max_profit: float | None = None,
    status: str = "OPEN",
) -> str:
    """One super-simple paragraph explaining a paper position's current outcome to a 5-year-old."""
    if abs(pnl_dollars) < 0.01:
        mood = "basically **break-even ($0.00)** right now"
    elif pnl_dollars > 0:
        mood = f"**UP +${pnl_dollars:,.2f} (+{pnl_pct:.1f}%)** — winning so far!"
    else:
        mood = f"**DOWN -${abs(pnl_dollars):,.2f} ({pnl_pct:.1f}%)** right now"

    verb = "finished" if status == "CLOSED" else "is worth"
    bet_txt = "go DOWN" if direction.upper() in ("BEARISH", "SHORT") else ("stay calm" if direction.upper() == "NEUTRAL" else "go UP")

    extra = ""
    if max_loss is not None and max_loss > 0:
        mp_part = (
            f"and the most you can win is **+${max_profit:,.0f}**"
            if (max_profit is not None and max_profit > 0)
            else "with uncapped upside"
        )
        extra = f" The most you can lose on this trade is **-${max_loss:,.0f}**, {mp_part}."

    return (
        f"You put **${invested:,.2f}** into **{ticker}** (betting it will **{bet_txt}**) on **{opened_str}**. "
        f"Right now it {verb} **${current_value:,.2f}**, so you are {mood}.{extra}"
    )


def explain_autopilot_proposal_layman(
    ticker: str,
    action: str,
    notional_dollars: float,
    price: float,
    stop_loss: float | None,
    take_profit: float | None,
    confluence_score: float,
    news_status: str,
    asset_full_name: str,
    asset_plain_desc: str,
    asset_category: str = "",
) -> dict[str, object]:
    """Translate an Autopilot Co-Pilot proposal into crystal-clear layman's English with exact $ gain / $ loss."""
    sym = ticker.strip().upper()
    act = action.strip().upper()
    is_buy = act in ("BUY", "ADD")
    shares = (notional_dollars / price) if price > 0 else 0.0

    # Compute exact dollar gain to take-profit and exact dollar loss to stop-loss
    if is_buy and price > 0:
        if take_profit and take_profit > price:
            gain_pct = ((take_profit / price) - 1.0) * 100.0
            gain_dollars = notional_dollars * (gain_pct / 100.0)
        else:
            gain_pct = 6.0
            gain_dollars = notional_dollars * 0.06
        if stop_loss and 0 < stop_loss < price:
            loss_pct = ((price - stop_loss) / price) * 100.0
            loss_dollars = notional_dollars * (loss_pct / 100.0)
        else:
            loss_pct = 4.0
            loss_dollars = notional_dollars * 0.04
    else:
        # SELL / TRIM reduces risk / locks in cash
        gain_pct = 0.0
        gain_dollars = 0.0
        loss_pct = 0.0
        loss_dollars = 0.0

    rr = round(gain_dollars / loss_dollars, 1) if loss_dollars > 0.5 else 0.0

    # Plain-English ride / bumpiness label
    if loss_pct <= 2.5 or "Bond" in asset_category or "Cash" in asset_category:
        bumpiness = "Calm & Steady (small daily swings)"
    elif loss_pct <= 5.5:
        bumpiness = "Moderate Ride (normal stock ups & downs)"
    else:
        bumpiness = "Bumpy Rollercoaster (bigger swings — higher risk!)"

    # Plain-English news verdict
    news_u = (news_status or "").upper()
    if news_u == "RED_FLAG":
        news_plain = "⚠️ Caution: At least one negative news headline showed up recently, so size was trimmed."
    elif news_u == "POSITIVE":
        news_plain = "✅ Clean news check (recent headlines look positive)."
    elif news_u == "CLEAR":
        news_plain = "✅ Clean news check — no sudden bad-news red flags found."
    else:
        news_plain = "ℹ️ News check skipped or unavailable — relying on price trend & safety stop."

    if is_buy:
        action_plain = (
            f"Buy **${notional_dollars:,.0f}** of **{sym}** ({asset_full_name}) — about **{shares:.3f} shares** at **${price:,.2f}** each."
        )
        why_plain = (
            f"The AI gave this a **{confluence_score:.0f}/100** strength score because its recent price trend and forecast point upward. "
            + (f"For every **$1** you risk to the safety brake, you're aiming to make about **${rr:.1f}**." if rr > 0 else "")
        )
        risk_plain = (
            f"If the price drops to **${stop_loss:,.2f}**, our automatic safety brake sells to cap your loss near **-${loss_dollars:,.0f} (-{loss_pct:.1f}%)**. "
            f"(Note: sudden overnight crashes can occasionally slip slightly past a stop-loss.)"
            if (stop_loss and stop_loss > 0)
            else f"Stock prices can drop unexpectedly — expect swings around **±${loss_dollars:,.0f}**."
        )
        outcome_plain = (
            f"If it reaches the AI's goal of **${take_profit:,.2f}**, you make about **+${gain_dollars:,.0f} (+{gain_pct:.1f}%)**."
            if (take_profit and take_profit > price)
            else f"Targeting steady growth of roughly **+${gain_dollars:,.0f}**."
        )
    else:
        action_plain = (
            f"Sell/Trim **${notional_dollars:,.0f}** of **{sym}** ({asset_full_name}) back into safe cash at **${price:,.2f}**."
        )
        why_plain = (
            f"The AI suggests taking money off the table (score **{confluence_score:.0f}/100**) because upside looks weaker or risk is elevated."
        )
        risk_plain = "Selling moves money into cash — you avoid further drops, though you could miss out if the stock bounces higher."
        outcome_plain = f"Locks **${notional_dollars:,.0f}** back into safe cash immediately."

    return {
        "is_buy": is_buy,
        "shares": round(shares, 4),
        "gain_dollars": round(gain_dollars, 2),
        "gain_pct": round(gain_pct, 1),
        "loss_dollars": round(loss_dollars, 2),
        "loss_pct": round(loss_pct, 1),
        "rr_ratio": rr,
        "what_it_is": asset_plain_desc,
        "bumpiness": bumpiness,
        "action_plain": action_plain,
        "why_plain": why_plain,
        "risk_plain": risk_plain,
        "outcome_plain": outcome_plain,
        "news_plain": news_plain,
    }
