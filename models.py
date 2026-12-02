import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor


# Returns like 0.012 are tiny numbers; the network trains more easily on
# percentages (1.2). Predictions are converted back before being returned.
TARGET_SCALE = 100.0


class ModelSettingsError(ValueError):
    """Raised when the user's network settings are invalid."""


def parse_hidden_layers(text: str) -> tuple[int, ...]:
    """Turn user text such as '64, 32' into (64, 32)."""
    try:
        sizes = tuple(
            int(part) for part in text.replace(" ", "").split(",") if part
        )
    except ValueError as error:
        raise ModelSettingsError(
            "Hidden layer sizes must be whole numbers separated by commas, "
            "for example 64, 32."
        ) from error

    if not sizes or any(size <= 0 for size in sizes):
        raise ModelSettingsError(
            "Enter at least one hidden layer, and every size must be > 0."
        )
    return sizes


@dataclass
class TrainingResult:
    model: MLPRegressor                 # weights from the best validation epoch
    history: pd.DataFrame               # Epoch, Train Loss, Validation Loss
    best_epoch: int
    hidden_layers: tuple[int, ...]
    learning_rate: float
    settings: dict = field(default_factory=dict)

    def predict(self, scaled_features: np.ndarray) -> np.ndarray:
        """Predicted forward return as a fraction (0.031 = +3.1%)."""
        return self.model.predict(scaled_features) / TARGET_SCALE


def train_network(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    hidden_layers: tuple[int, ...],
    learning_rate: float,
    epochs: int,
    batch_size: int = 256,
    l2_penalty: float = 1e-4,
    random_state: int = 42,
    on_epoch: Callable[[int, float, float], None] | None = None,
) -> TrainingResult:
    """
    Train a feed-forward network (MLP) regressor one epoch at a time.

    Each call to partial_fit is one pass over the training data, so we
    can record training and validation MSE after every epoch and report
    progress to the GUI through `on_epoch(epoch, train_loss, val_loss)`.

    The weights from the epoch with the lowest validation loss are kept
    (simple early stopping), because later epochs often overfit.

    Losses are mean squared error in (percent return)^2.
    """
    if epochs < 1:
        raise ModelSettingsError("Epochs must be at least 1.")
    if learning_rate <= 0:
        raise ModelSettingsError("Learning rate must be greater than 0.")

    y_train_scaled = np.asarray(y_train) * TARGET_SCALE
    y_validation_scaled = np.asarray(y_validation) * TARGET_SCALE

    model = MLPRegressor(
        hidden_layer_sizes=hidden_layers,
        activation="relu",
        solver="adam",
        learning_rate_init=learning_rate,
        batch_size=min(batch_size, len(x_train)),
        alpha=l2_penalty,
        shuffle=True,
        random_state=random_state,
    )

    history_rows = []
    best_loss = np.inf
    best_weights = None
    best_epoch = 0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)

        for epoch in range(1, epochs + 1):
            model.partial_fit(x_train, y_train_scaled)

            train_loss = float(
                np.mean((model.predict(x_train) - y_train_scaled) ** 2)
            )
            validation_loss = float(
                np.mean(
                    (model.predict(x_validation) - y_validation_scaled) ** 2
                )
            )

            history_rows.append(
                {
                    "Epoch": epoch,
                    "Train Loss": train_loss,
                    "Validation Loss": validation_loss,
                }
            )

            if validation_loss < best_loss:
                best_loss = validation_loss
                # Snapshot the weights as plain NumPy arrays.
                best_weights = (
                    [layer.copy() for layer in model.coefs_],
                    [layer.copy() for layer in model.intercepts_],
                )
                best_epoch = epoch

            if on_epoch is not None:
                on_epoch(epoch, train_loss, validation_loss)

    # Put the best epoch's weights back into the network.
    model.coefs_, model.intercepts_ = best_weights

    return TrainingResult(
        model=model,
        history=pd.DataFrame(history_rows),
        best_epoch=best_epoch,
        hidden_layers=hidden_layers,
        learning_rate=learning_rate,
        settings={
            "batch_size": batch_size,
            "l2_penalty": l2_penalty,
            "epochs": epochs,
        },
    )
