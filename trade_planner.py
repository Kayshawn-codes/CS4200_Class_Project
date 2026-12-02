from functools import lru_cache
from heapq import heappush, heappop
from itertools import count

import pandas as pd

from ranking import to_cents


@lru_cache(maxsize=65536)
def minimum_trades(difference):
    """Minimum signed 1/10/100-share lots, ignoring cash and holdings."""
    n = abs(int(difference))
    # Consider rounding up or down at each larger denomination.
    best = n
    for hundreds in (n // 100, n // 100 + 1):
        rest = n - hundreds * 100
        for tens in (rest // 10, rest // 10 + 1):
            ones = rest - tens * 10
            best = min(best, abs(hundreds) + abs(tens) + abs(ones))
    return best


def plan_trades(current, goal, ranked, cash, fee):
    prices = {
        r.Symbol: to_cents(r.Close)
        for r in ranked.itertuples(index=False)
    }
    owned = {
        r.Symbol: int(r.Quantity)
        for r in current.itertuples(index=False)
    }
    for r in current.itertuples(index=False):
        prices.setdefault(r.Symbol, to_cents(r.Price))

    target = {
        r.Symbol: int(r.Shares)
        for r in goal.itertuples(index=False)
    }
    symbols = sorted(set(owned) | set(target))
    start = tuple(owned.get(s, 0) for s in symbols)
    finish = tuple(target.get(s, 0) for s in symbols)
    cash_cents = to_cents(cash)
    fee_cents = to_cents(fee)

    if cash_cents < 0 or fee_cents < 0:
        raise ValueError("Cash and fees must be nonnegative.")
    if any(q < 0 for q in start + finish):
        raise ValueError("Share quantities must be nonnegative.")
    if any(prices[s] <= 0 for s in symbols):
        raise ValueError("Every stock must have a positive price.")

    # Fixed prices: trading can only reduce total wealth by fees.
    wealth = cash_cents + sum(q * prices[s] for s, q in zip(symbols, start))
    goal_value = sum(q * prices[s] for s, q in zip(symbols, finish))
    fee_budget = wealth - goal_value

    # Admissible A* heuristic: ignore cash and nonnegative holdings.
    def heuristic(holdings):
        return sum(minimum_trades(abs(a - b)) for a, b in zip(holdings, finish))

    h = heuristic(start)
    if fee_budget < h * fee_cents:
        raise ValueError("Insufficient total funds to reach this goal.")

    serial = count()
    queue = [(h, h, next(serial), 0, start, cash_cents)]
    best = {start: 0}
    parents = {(start, 0): None}
    expanded = 0

    while queue:
        _, _, _, g, holdings, balance = heappop(queue)
        if g != best[holdings]:
            continue

        if holdings == finish:
            actions = []
            key = (holdings, g)
            while parents[key] is not None:
                key, action = parents[key]
                actions.append(action)
            actions.reverse()
            for step, action in enumerate(actions, 1):
                action["Step"] = step
            return pd.DataFrame(actions, columns=[
                "Step", "Action", "Symbol", "Quantity", "Price", "Fee", "Cash After"
            ]), balance / 100, expanded

        expanded += 1
        if expanded > 250000:
            raise ValueError("Search limit reached; optimality could not be established. Try a smaller portfolio.")

        for i, symbol in enumerate(symbols):
            # Try both directions, including temporary overshoots.
            for direction in (1, -1):
                for lot in (100, 10, 1):
                    new_quantity = holdings[i] + direction * lot
                    if new_quantity < 0:
                        continue
                    new_cash = balance - direction * lot * prices[symbol] - fee_cents
                    if new_cash < 0:
                        continue

                    updated = list(holdings)
                    updated[i] = new_quantity
                    updated = tuple(updated)
                    new_g = g + 1
                    # At fixed prices, fewer trades leave at least as much
                    # cash at identical holdings, so dominate longer paths.
                    if new_g >= best.get(updated, float("inf")):
                        continue
                    new_h = heuristic(updated)
                    if (new_g + new_h) * fee_cents > fee_budget:
                        continue
                    best[updated] = new_g
                    action = {
                        "Action": "BUY" if direction > 0 else "SELL",
                        "Symbol": symbol,
                        "Quantity": lot,
                        "Price": prices[symbol] / 100,
                        "Fee": fee_cents / 100,
                        "Cash After": new_cash / 100,
                    }
                    parents[(updated, new_g)] = ((holdings, g), action)
                    heappush(queue, (new_g + new_h, new_h, next(serial), new_g, updated, new_cash))

    raise ValueError("No legal trade sequence reaches this goal.")
