import os
import numpy as np
import pandas as pd

from features import TARGET_COLUMN
from models import train_network
from sentiment import get_recent_headlines, score_sentiment


def historical_sentiment(frames, news, enabled):
    if (
        not enabled
        or not os.getenv("OPENAI_API_KEY", "").strip()
        or news is None
        or news.empty
    ):
        return [np.zeros(len(frame)) for frame in frames]

    batches = [
        [
            (
                row.Symbol,
                tuple(get_recent_headlines(
                    news, row.Symbol, row.Date
                ))
            )
            for row in frame.itertuples(index=False)
        ]
        for frame in frames
    ]

    unique = {
        key for batch in batches
        for key in batch if key[1]
    }

    if len(unique) > 250:
        raise ValueError(
            "Too many API requests for one evaluation. "
            "Use offline mode or a smaller news dataset."
        )

    scores = {
        key: score_sentiment(
            key[0], list(key[1]), True
        )[0]
        for key in sorted(unique)
    }

    return [
        np.array([scores.get(key, 0.0) for key in batch])
        for batch in batches
    ]


def compare_sentiment(
    split, scaler, network, news,
    enabled, random_seed=42
):
    parts = [split.train, split.validation, split.test]

    raw = historical_sentiment(parts, news, enabled)

    mean = raw[0].mean()
    std = raw[0].std()
    has_signal = not np.isclose(std, 0.0)

    def scale(scores):
        if has_signal:
            return (scores - mean) / std
        return np.zeros(len(scores))

    x = [
        np.column_stack((
            scaler.transform(part),
            scale(scores)
        ))
        for part, scores in zip(parts, raw)
    ]

    y = [
        part[TARGET_COLUMN].to_numpy()
        for part in parts
    ]

    model = train_network(
        x[0], y[0],
        x[1], y[1],
        hidden_layers=network.hidden_layers,
        learning_rate=network.learning_rate,
        random_state=random_seed,
        **network.settings
    )

    x_neutral = x[2].copy()
    x_neutral[:, -1] = scale(
        np.zeros(len(x_neutral))
    )

    actual = y[2] > 0

    rows = []

    for name, inputs in [
        ("Neural Network + sentiment", x[2]),
        ("Same network, sentiment zeroed", x_neutral),
    ]:
        rows.append({
            "Model": name,
            "Test Direction Accuracy": float(
                np.mean(
                    (model.predict(inputs) > 0) == actual
                )
            )
        })

    return pd.DataFrame(rows), has_signal, (model, mean, std)


def predict_with_sentiment(latest, scaler, sentiment, bundle):
    model, mean, std = bundle

    scores = latest["Symbol"].map(
        sentiment.set_index("Symbol")["Sentiment Score"]
    ).fillna(0.0).to_numpy()

    if np.isclose(std, 0.0):
        scaled_scores = np.zeros(len(scores))
    else:
        scaled_scores = (scores - mean) / std

    inputs = np.column_stack((
        scaler.transform(latest),
        scaled_scores
    ))

    return pd.Series(
        model.predict(inputs),
        index=latest["Symbol"]
    )