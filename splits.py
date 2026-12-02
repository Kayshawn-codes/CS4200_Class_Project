from dataclasses import dataclass

import numpy as np
import pandas as pd

from features import FEATURE_COLUMNS

class SplitError(ValueError):
    """Raised when the chosen split dates do not produce usable sets."""

@dataclass
class DataSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    summary: pd.DataFrame       # one row per set: start, end, rows
    embargo_dropped: int        # rows removed by the embargo

def default_split_dates(
        labeled: pd.DataFrame,
        train_fraction: float = 0.6,
        validation_fraction: float = 0.2,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Suggest split dates at 60% / 80% of the available trading dates."""
    dates = np.sort(labeled["Date"].unique())
    train_end = dates[int(len(dates) * train_fraction) - 1]
    validation_end = dates[
        int(len(dates) * (train_fraction + validation_fraction)) - 1
    ]

    return pd.Timestamp(train_end), pd.Timestamp(validation_end)

def split_by_date(
        labeled: pd.DataFrame,
        train_end: pd.Timestamp,
        validation_end: pd.Timestamp,
        embargo_days: int,
) -> DataSplit:
    """
    Split labeled rows by date with an embargo at each boundary.

        train       Date <= train_end
        validation  train_end < Date <= validation_end
        test        Date > validation_end

    Why the embargo: a row dated t has a label that looks at the price on
    t + horizon. The last `horizon` training rows therefore "see" prices
    from inside the validation period. We drop the last `embargo_days`
    trading dates of the training set and of the validation set so no
    label reaches across a boundary.
    """
    train_end = pd.Timestamp(train_end)
    validation_end = pd.Timestamp(validation_end)

    if validation_end <= train_end:
        raise SplitError(
            "The validation end date must be after the training end date."
        )

    all_dates = np.sort(labeled["Date"].unique())

    def embargo_cutoff(boundary: pd.Timestamp) -> pd.Timestamp | None:
        """Last date kept before `boundary` after removing embargo days."""

        before = all_dates[all_dates <= np.datetime64(boundary)]

        if len(before) <= embargo_days:
            return None

        return pd.Timestamp(before[len(before) - embargo_days - 1])

    train_cutoff = embargo_cutoff(train_end)
    validation_cutoff = embargo_cutoff(validation_end)

    if train_cutoff is None:
        raise SplitError(
            "The training period is shorter than the embargo. "
            "Move the training end date later."
        )

    in_train = labeled["Date"] <= train_end
    in_validation = (labeled["Date"] > train_end) & (
        labeled["Date"] <= validation_end
    )
    in_test = labeled["Date"] > validation_end

    train = labeled[in_train & (labeled["Date"] <= train_cutoff)]
    validation = labeled[
        in_validation 
        & (
            labeled["Date"] <= validation_cutoff

            if validation_cutoff is not None 
            else False
        )
    ]
    test = labeled[in_test]

    for name, part in [
        ("training", train),
        ("validation", validation),
        ("test", test),
    ]: 
        if part.empty:
            raise SplitError(
                f"The {name} set is empty with these dates. "
                "Adjust the split dates."
            )

    embargo_dropped = (
        int(in_train.sum()) - len(train)
        + int(in_validation.sum()) - len(validation)
    )

    summary = pd.DataFrame(
        [
            {
                "Set": name,
                "Start": part["Date"].min().strftime("%Y-%m-%d"),
                "End": part["Date"].max().strftime("%Y-%m-%d"),
                "Trading Days": part["Date"].nunique(),
                "Rows": len(part),
            }
            for name, part in [
                ("Train", train),
                ("Validation", validation),
                ("Test", test),
            ]
        ]
    )

    return DataSplit(
        train=train.reset_index(drop=True),
        validation=validation.reset_index(drop=True),
        test=test.reset_index(drop=True),
        summary=summary,
        embargo_dropped=embargo_dropped,
    )

@dataclass
class FeatureScaler:
    """Z-score normalizer whose statistics come from the training set only."""

    means: pd.Series
    stds: pd.Series

    @classmethod
    def fit(cls, train: pd.DataFrame) -> "FeatureScaler":
        means = train[FEATURE_COLUMNS].mean()
        stds = train[FEATURE_COLUMNS].std(ddof=0).replace(0, 1.0)

        return cls(means=means, stds=stds)

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        return ((frame[FEATURE_COLUMNS] - self.means) / self.stds).to_numpy()

    def statistics_table(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "Feature": FEATURE_COLUMNS,
                "Train Mean": self.means.values,
                "Train Std": self.stds.values,
            }
        )

def normalization_check(
        scaler: FeatureScaler,
        split: DataSplit,
) -> pd.DataFrame:
    """
    Mean and std of each feature after scaling, per set. Training should
    be exactly 0 / 1; validation and test will drift slightly, which is 
    expected and shows the scaler did not peek at them.
    """
    rows = []

    for name, part in [
        ("Train", split.train),
        ("Validation", split.validation),
        ("Test", split.test),
    ]:
        scaled = scaler.transform(part)

        rows.append(
            {
                "Set": name,
                "Mean of scaled features (avg)": float(scaled.mean(axis=0).mean()),
                "Std of scaled features (avg)": float(scaled.std(axis=0).mean()),
            }
        )

    return pd.DataFrame(rows)
