import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "Return 5d",
    "Return 20d",
    "Price vs MA 50d",
    "MA 20d vs MA 50d",
    "Volume Ratio 20d",
    "Volatility 20d",
]

TARGET_COLUMN = "Forward Return"

def build_features(
    history: pd.DataFrame,
    horizon: int = 20,
) -> pd.DataFrame:
    """
    Build six historical features using only information
    available before the prediction date.
    """
    frames = []

    for symbol, group in history.groupby("Symbol", sort=True):
        group = group.sort_values("Date").copy()

        close = group["Close"]
        volume = group["Volume"].astype(float)

        prior_close = close.shift(1)
        prior_volume = volume.shift(1)

        ma20 = prior_close.rolling(20).mean()
        ma50 = prior_close.rolling(50).mean()

        group["Return 5d"] = prior_close.pct_change(5)
        group["Return 20d"] = prior_close.pct_change(20)

        group["Price vs MA 50d"] = prior_close / ma50
        group["MA 20d vs MA 50d"] = ma20 / ma50

        group["Volume Ratio 20d"] = (
            prior_volume
            / volume.shift(2).rolling(20).mean().replace(0, np.nan)
        )

        group["Volatility 20d"] = (
            close.pct_change().shift(1).rolling(20).std(ddof=0)
        )

        group[TARGET_COLUMN] = (
            close.shift(-horizon) / close - 1
        )

        frames.append(group)

    columns = [
        "Date", "Symbol", "Close",
        *FEATURE_COLUMNS, TARGET_COLUMN
    ]

    if not frames:
        return pd.DataFrame(columns=columns)

    table = pd.concat(frames, ignore_index=True)
    table = table.replace([np.inf, -np.inf], np.nan)
    table = table.dropna(subset=FEATURE_COLUMNS)

    return (
        table[columns]
        .sort_values(["Date", "Symbol"])
        .reset_index(drop=True)
    )
    """
    Turn price/volume history into one feature row per (Date, Symbol).
    
    Every feature uses only information available on or before Date:
    
        Return 1d / 5d / 20d    - percent change in Close over the window
        Volatility 20d.         - std. dev. of daily returns over 20 days
        Price vs MA 20d         - Close / 20-day moving average - 1
        Volume Ratio 20d        - Volume / 20-day average volume

    The label is continuous (unlike Assignment 2's up/down label):

        Forward Return = Close[t + horizon] / Close[t] - 1

    measured in trading days for that symbol. Rows near the end of the
    history have no forward price yet, so their label is NaN. Those rows
    are still returned because they are the ones we predict on.

    Rows without a full 20-day lookback are dropped.
    """
    frames = []

    for symbol, group in history.groupby("Symbol", sort=True):
        group = group.sort_values("Date").copy()
        close = group["Close"]
        volume = group["Volume"].astype(float)
        daily_return = close.pct_change()

        moving_average = close.rolling(20).mean()
        average_volume = volume.rolling(20).mean()

        group["Return 1d"] = daily_return
        group["Return 5d"] = close.pct_change(5)
        group["Return 20d"] = close.pct_change(20)
        group["Volatility 20d"] = daily_return.rolling(20).std()
        group["Price vs MA 20d"] = close / moving_average - 1
        group["Volume Ratio 20d"] = (
            volume / average_volume.replace(0, np.nan)
        )

        group[TARGET_COLUMN] = close.shift(-horizon) / close - 1

        frames.append(group)

    if not frames:
        return pd.DataFrame(
            columns=["Date", "Symbol", "Close", *FEATURE_COLUMNS, TARGET_COLUMN]
        )

    table = pd.concat(frames, ignore_index=True)
    table = table.replace([np.inf, -np.inf], np.nan)
    table = table.dropna(subset=FEATURE_COLUMNS)

    return (
        table[["Date", "Symbol", "Close", *FEATURE_COLUMNS, TARGET_COLUMN]]
        .sort_values(["Date", "Symbol"])
        .reset_index(drop=True)
    )

def labeled_rows(features: pd.DataFrame) -> pd.DataFrame:
    """Rows that have a known forward return (usable for train/val/test)."""

    return features.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)

def latest_rows(features: pd.DataFrame) -> pd.DataFrame:
    """
    The most recent feature row for each symbol. These are the rows the
    finished model predicts on when building the goal portfolio.
    """
    return (
        features.sort_values(["Symbol", "Date"])
        .groupby("Symbol")
        .tail(1)
        .sort_values("Symbol")
        .reset_index(drop=True)
    )
