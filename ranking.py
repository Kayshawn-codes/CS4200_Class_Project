import pandas as pd
from decimal import Decimal, ROUND_HALF_UP


def to_cents(value):
    return int(
        (Decimal(str(value)) * 100).quantize(
            Decimal("1"), rounding=ROUND_HALF_UP
        )
    )


def trade_count(quantity):
    quantity = abs(int(quantity))
    count = 0

    for lot in (100, 10, 1):
        count += quantity // lot
        quantity %= lot

    return count


def affordable_shares(budget, price, fee):
    shares = 0

    for lot in (100, 10, 1):
        cost = lot * price + fee
        count = budget // cost
        shares += count * lot
        budget -= count * cost

    return shares


def rank_and_allocate(
    predictions, sentiment, current_portfolio,
    cash, fee, top_n, sentiment_weight
):
    ranked = predictions.merge(
        sentiment,
        on="Symbol",
        how="left"
    )

    ranked["Sentiment Score"] = (
        ranked["Sentiment Score"].fillna(0.0)
    )

    ranked["Final Score"] = (
        ranked["Predicted Return"]
        + sentiment_weight * ranked["Sentiment Score"]
    )

    ranked = ranked.sort_values(
        ["Final Score", "Symbol"],
        ascending=[False, True]
    ).reset_index(drop=True)

    ranked.insert(0, "Rank", ranked.index + 1)

    prices = {
        row["Symbol"]: to_cents(row["Close"])
        for _, row in ranked.iterrows()
    }

    current = {}

    for _, row in current_portfolio.iterrows():
        symbol = row["Symbol"]
        current[symbol] = int(row["Quantity"])
        prices.setdefault(symbol, to_cents(row["Price"]))

    cash_cents = to_cents(cash)
    fee_cents = to_cents(fee)

    stock_value = sum(
        quantity * prices[symbol]
        for symbol, quantity in current.items()
    )

    liquidation_fees = sum(
        trade_count(quantity) * fee_cents
        for quantity in current.values()
    )

    budget = cash_cents + stock_value - liquidation_fees

    if budget < 0:
        raise ValueError(
            "Insufficient funds to cover estimated trading fees."
        )

    picks = ranked.head(int(top_n)).copy()

    budget_per_stock = budget // len(picks)

    picks["Shares"] = [
        affordable_shares(
            budget_per_stock,
            prices[symbol],
            fee_cents
        )
        for symbol in picks["Symbol"]
    ]

    picks["Cost"] = [
        prices[symbol] * quantity / 100
        for symbol, quantity in zip(
            picks["Symbol"], picks["Shares"]
        )
    ]

    goal = dict(zip(picks["Symbol"], picks["Shares"]))

    total_fees = sum(
        trade_count(
            goal.get(symbol, 0) - current.get(symbol, 0)
        ) * fee_cents
        for symbol in set(current) | set(goal)
    )

    goal_value = sum(
        prices[symbol] * quantity
        for symbol, quantity in goal.items()
    )

    remaining = (
        cash_cents + stock_value
        - goal_value - total_fees
    )

    summary = {
        "starting_value": (cash_cents + stock_value) / 100,
        "goal_value": goal_value / 100,
        "estimated_fees": total_fees / 100,
        "remaining_cash": remaining / 100
    }

    return ranked, picks, summary