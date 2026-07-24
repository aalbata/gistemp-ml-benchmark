"""Diagnostic for the extrapolation ceiling that limits tree-based models here.

A Random Forest averages leaf values, each of which stores a mean of training
targets, so its highest possible prediction is bounded by the training maximum.
On a monotonically warming record under walk-forward validation, every test
block lies above everything preceding it, so the bound is violated in every
fold and the model underpredicts systematically.

This script fits the tuned forest fold by fold and reports, for each, the
training maximum, the test maximum, the highest prediction the forest actually
produced, and the mean signed error. The widening negative bias across folds is
the mechanism behind the forest's poor walk-forward performance.

Outputs: results/extrapolation_diagnostic.csv
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import TimeSeriesSplit

import config
from data_prep import prepare

# Configuration selected by the grid search in 02_benchmark.py.
TUNED_PARAMS = {"max_depth": 6, "n_estimators": 400}


def main():
    X_train, _, y_train, _, _ = prepare()
    cv = TimeSeriesSplit(n_splits=config.N_SPLITS)

    rows = []
    for fold, (train_idx, test_idx) in enumerate(cv.split(X_train), start=1):
        forest = RandomForestRegressor(random_state=config.RANDOM_SEED, **TUNED_PARAMS)
        forest.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])

        predicted = forest.predict(X_train.iloc[test_idx])
        actual = y_train.iloc[test_idx]

        rows.append({
            "fold": fold,
            "train_max": round(float(y_train.iloc[train_idx].max()), 3),
            "test_max": round(float(actual.max()), 3),
            "highest_prediction": round(float(predicted.max()), 3),
            "mean_bias": round(float((predicted - actual).mean()), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(actual, predicted))), 4),
        })

    diagnostic = pd.DataFrame(rows)
    print(diagnostic.to_string(index=False))

    final = diagnostic.iloc[-1]
    print(f"\nIn the final fold the forest trains on a record reaching "
          f"{final['train_max']:.2f} \u00b0C, is tested on months reaching "
          f"{final['test_max']:.2f} \u00b0C,")
    print(f"and cannot predict above {final['highest_prediction']:.3f} \u00b0C. "
          f"Mean bias is {final['mean_bias']:+.4f} \u00b0C.")
    print("The limitation is architectural: no setting within the searched grid "
          "can repair it.")

    output = config.RESULTS_DIR / "extrapolation_diagnostic.csv"
    diagnostic.to_csv(output, index=False)
    print(f"\nWrote {output}")


if __name__ == "__main__":
    main()
