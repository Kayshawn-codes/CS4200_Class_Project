import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from features import TARGET_COLUMN


def compare_models(split, scaler, network, random_seed=42):
    x_train = scaler.transform(split.train)
    x_test = scaler.transform(split.test)

    y_train = (split.train[TARGET_COLUMN].to_numpy() > 0).astype(int)
    y_test = (split.test[TARGET_COLUMN].to_numpy() > 0).astype(int)

    # Majority-class baseline
    majority_class = int(y_train.mean() >= 0.5)
    baseline_predictions = np.full(len(y_test), majority_class)

    # Random Forest classifier
    forest = RandomForestClassifier(
        n_estimators=24,
        max_depth=7,
        random_state=random_seed,
        n_jobs=-1,
    )

    forest.fit(x_train, y_train)
    forest_predictions = forest.predict(x_test)

    # Existing neural network
    predicted_returns = network.predict(x_test)
    network_predictions = (predicted_returns > 0).astype(int)

    results = []

    for name, predictions in [
        ("Majority-class baseline", baseline_predictions),
        ("Random Forest", forest_predictions),
        ("Neural Network (6 features)", network_predictions),
    ]:
        accuracy = float(np.mean(predictions == y_test))

        results.append({
            "Model": name,
            "Test Direction Accuracy": accuracy,
        })

    table = pd.DataFrame(results)

    baseline_accuracy = table.iloc[0]["Test Direction Accuracy"]

    table["Difference from Baseline (pp)"] = (
        (table["Test Direction Accuracy"] - baseline_accuracy) * 100
    ).round(2)

    return table