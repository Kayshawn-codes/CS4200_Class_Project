"""
Generate SYNTHETIC price and news files for testing the pipeline.

These are not real market prices or real headlines. Swap in real data
(Yahoo Finance / Kaggle exports, a real headline CSV) for the final
submission.

    python generate_sample_data.py

writes sample_stocks/synthetic_prices.csv and sample_stocks/synthetic_news.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

SYMBOLS = {
    "AAPL": 125.0, "MSFT": 240.0, "GOOGL": 90.0, "AMZN": 85.0,
    "NVDA": 145.0, "META": 125.0, "TSLA": 110.0, "JPM": 135.0,
    "JNJ": 175.0, "XOM": 110.0, "WMT": 140.0, "KO": 62.0,
}

POSITIVE = [
    "{c} beats quarterly earnings estimates",
    "{c} raises full-year revenue guidance",
    "Analysts upgrade {c} to buy",
    "{c} announces expanded share buyback",
    "{c} unveils new product line to strong reviews",
]
NEGATIVE = [
    "{c} misses earnings expectations",
    "{c} faces lawsuit over product safety",
    "{c} announces recall of flagship product",
    "Regulators open investigation into {c}",
    "{c} cuts outlook amid weak demand",
]
NEUTRAL = [
    "{c} to present at industry conference",
    "{c} names new chief financial officer",
    "{c} schedules quarterly earnings call",
    "{c} opens new regional office",
]

def main(seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2019-01-02", "2024-12-31")
    price_rows = []

    for symbol, start_price in SYMBOLS.items():
        base_vol = rng.uniform(0.012, 0.028)
        drift = rng.uniform(-0.0001, 0.0006)
        prices = [start_price]
        returns = []

        for _ in range(1, len(dates)):
            # Small, learnable structure: momentum over 5 days, mean
            # reversion over 20 days, and volatility clustering.
            r5 = sum(returns[-5:])
            r20 = sum(returns[-20:])
            recent_vol = np.std(returns[-20:]) if len(returns) >= 20 else base_vol
            vol = 0.7 * base_vol + 0.3 * recent_vol
            mu = drift + 0.03 * r5 / 5 - 0.02 * r20 / 20
            ret = mu + vol * rng.standard_t(5) / np.sqrt(5 / 3)
            
            returns.append(ret)
            prices.append(prices[-1] * (1 + ret))

        base_volume = rng.uniform(5e6, 8e7)

        for date, price, ret in zip(dates, prices, [0.0] + returns):
            volume = base_volume * (1 + 25 * abs(ret)) * rng.lognormal(0, 0.25)
            
            price_rows.append((date.strftime("%Y-%m-%d"), symbol,
                               round(price, 2), int(volume)))

    prices = pd.DataFrame(price_rows, columns=["Date", "Symbol", "Close", "Volume"])

    news_rows = []
    news_dates = dates[-60:]

    for symbol in SYMBOLS:
        tone = rng.choice(["pos", "neg", "mixed"])
        weights = {"pos": [0.6, 0.15, 0.25], "neg": [0.15, 0.6, 0.25],
                   "mixed": [0.35, 0.35, 0.3]}[tone]

        for _ in range(rng.integers(6, 13)):
            bucket = rng.choice(3, p=weights)
            template = rng.choice([POSITIVE, NEGATIVE, NEUTRAL][bucket])
            date = rng.choice(news_dates)
            
            news_rows.append((pd.Timestamp(date).strftime("%Y-%m-%d"), symbol,
                              template.format(c=symbol), "Synthetic Wire"))

    news = (pd.DataFrame(news_rows, columns=["Date", "Symbol", "Headline", "Source"])
            .drop_duplicates(subset=["Date", "Symbol", "Headline"])
            .sort_values(["Date", "Symbol"]))

    out = Path(__file__).parent / "sample_stocks"

    out.mkdir(exist_ok=True)
    prices.to_csv(out / "synthetic_prices.csv", index=False)
    news.to_csv(out / "synthetic_news.csv", index=False)

    print(f"Wrote {len(prices):,} price rows and {len(news)} headlines to {out}")

if __name__ == "__main__":
    main()