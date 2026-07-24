"""Model benchmark against a naive persistence baseline.

Compares linear regression, polynomial regression, Random Forest, and Support
Vector Regression under walk-forward validation, then confirms the ranking once
on a held-out block of the most recent months.

Walk-forward validation is used throughout rather than ordinary k-fold. On an
autocorrelated series, shuffled folds allow a model to train on later months and
be tested on earlier ones, which inflates every metric and invalidates the
comparison. Hyperparameter grid searches run under the same walk-forward splits
so tuning cannot exploit future information either.

Outputs: figures/feature_importance.png, figures/predictions.png,
         results/benchmark.json
"""
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR

import config
from data_prep import prepare

sns.set_theme(style=config.PLOT_STYLE)

BASELINE = "Persistence baseline"


def score(y_true, y_pred):
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def walk_forward(model, X, y, cv):
    """Average scores across walk-forward folds, refitting on each training block."""
    folds = []
    for train_idx, test_idx in cv.split(X):
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        folds.append(score(y.iloc[test_idx], model.predict(X.iloc[test_idx])))
    out = {k: float(np.mean([f[k] for f in folds])) for k in ("RMSE", "MAE", "R2")}
    out["RMSE_by_fold"] = [round(f["RMSE"], 4) for f in folds]
    return out


def walk_forward_persistence(X, y, cv):
    """Baseline scored on identical folds: next month equals current month."""
    folds = [score(y.iloc[test_idx], X.iloc[test_idx]["lag_1"])
             for _, test_idx in cv.split(X)]
    out = {k: float(np.mean([f[k] for f in folds])) for k in ("RMSE", "MAE", "R2")}
    out["RMSE_by_fold"] = [round(f["RMSE"], 4) for f in folds]
    return out


def polynomial_model(degree):
    return Pipeline([
        ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
        ("scale", StandardScaler()),
        ("linear", LinearRegression()),
    ])


def svr_model():
    return Pipeline([("scale", StandardScaler()), ("svr", SVR())])


def run_suite(X_train, y_train, n_splits):
    """Fit and score every model family under walk-forward validation."""
    cv = TimeSeriesSplit(n_splits=n_splits)
    scores = {BASELINE: walk_forward_persistence(X_train, y_train, cv)}

    scores["Linear regression"] = walk_forward(LinearRegression(), X_train, y_train, cv)

    for degree in config.POLY_DEGREES:
        scores[f"Polynomial (degree {degree})"] = walk_forward(
            polynomial_model(degree), X_train, y_train, cv)

    rf_search = GridSearchCV(
        RandomForestRegressor(random_state=config.RANDOM_SEED),
        config.RF_GRID, cv=cv, scoring=config.GRID_SCORING, n_jobs=-1)
    rf_search.fit(X_train, y_train)
    scores["Random Forest"] = walk_forward(
        rf_search.best_estimator_, X_train, y_train, cv)

    svr_search = GridSearchCV(
        svr_model(), config.SVR_GRID, cv=cv,
        scoring=config.GRID_SCORING, n_jobs=-1)
    svr_search.fit(X_train, y_train)
    scores["SVR"] = walk_forward(svr_search.best_estimator_, X_train, y_train, cv)

    tuned = {
        "rf_params": rf_search.best_params_,
        "svr_params": {k: str(v) for k, v in svr_search.best_params_.items()},
        "rf_estimator": rf_search.best_estimator_,
        "svr_estimator": svr_search.best_estimator_,
    }
    return scores, tuned


def comparison_table(scores):
    """Sort by RMSE and express each model relative to the baseline."""
    table = pd.DataFrame(
        {name: {m: s[m] for m in ("RMSE", "MAE", "R2")} for name, s in scores.items()}
    ).T.sort_values("RMSE")
    baseline_rmse = table.loc[BASELINE, "RMSE"]
    table["RMSE_vs_baseline_%"] = (table["RMSE"] - baseline_rmse) / baseline_rmse * 100
    return table


def main():
    X_train, X_test, y_train, y_test, features = prepare()
    results = {}

    # ------------------------------------------------- walk-forward comparison
    print(f"=== Walk-forward comparison ({config.N_SPLITS} folds) ===")
    scores, tuned = run_suite(X_train, y_train, config.N_SPLITS)
    print(f"Random Forest selected: {tuned['rf_params']}")
    print(f"SVR selected          : {tuned['svr_params']}\n")

    table = comparison_table(scores)
    print(table.round(4).to_string())
    results["walk_forward"] = table.round(4).to_dict(orient="index")
    results["rmse_by_fold"] = {k: v["RMSE_by_fold"] for k, v in scores.items()}
    results["tuned_parameters"] = {"random_forest": tuned["rf_params"],
                                   "svr": tuned["svr_params"]}

    beat_baseline = [m for m in table.index
                     if m != BASELINE and table.loc[m, "RMSE_vs_baseline_%"] < 0]
    print(f"\nModels beating the baseline: {beat_baseline or 'none'}")

    # ------------------------------------------------- held-out confirmation
    print("\n=== Held-out test set ===")
    holdout = {BASELINE: score(y_test, X_test["lag_1"])}
    predictions = {BASELINE: np.asarray(X_test["lag_1"])}

    final_models = {
        "Linear regression": LinearRegression(),
        "Polynomial (degree 2)": polynomial_model(2),
        "Random Forest": tuned["rf_estimator"],
        "SVR": tuned["svr_estimator"],
    }
    for name, model in final_models.items():
        model.fit(X_train, y_train)
        predictions[name] = model.predict(X_test)
        holdout[name] = score(y_test, predictions[name])

    holdout_table = pd.DataFrame(holdout).T.sort_values("RMSE")
    baseline_rmse = holdout_table.loc[BASELINE, "RMSE"]
    holdout_table["RMSE_vs_baseline_%"] = (
        (holdout_table["RMSE"] - baseline_rmse) / baseline_rmse * 100)
    print(holdout_table.round(4).to_string())
    results["holdout"] = holdout_table.round(4).to_dict(orient="index")

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(y_test.index, y_test.values, color="black", linewidth=1.4, label="Observed")
    ax.plot(y_test.index, predictions["Random Forest"], color="#2e75b6",
            linewidth=1.0, alpha=0.85, label="Random Forest")
    ax.plot(y_test.index, predictions["Linear regression"], color=config.ACCENT_COLOR,
            linewidth=1.0, alpha=0.85, label="Linear regression")
    ax.set_title("Observed vs predicted monthly anomaly, held-out test period")
    ax.set_ylabel("Anomaly (\u00b0C vs 1951\u20131980)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "predictions.png", dpi=config.FIG_DPI)
    plt.close(fig)

    # ------------------------------------------------- feature importance
    print("\n=== Feature importance ===")
    forest = tuned["rf_estimator"]
    forest.fit(X_train, y_train)
    importance = pd.Series(forest.feature_importances_, index=features).sort_values()
    results["feature_importance"] = {
        k: round(float(v), 4) for k, v in importance.sort_values(ascending=False).items()}
    for name, value in results["feature_importance"].items():
        print(f"  {name:<10} {value:.4f}")

    fig, ax = plt.subplots(figsize=(8, 4))
    importance.plot.barh(ax=ax, color=config.LINE_COLOR)
    ax.set_title("Random Forest feature importance")
    ax.set_xlabel("importance")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "feature_importance.png", dpi=config.FIG_DPI)
    plt.close(fig)

    # ------------------------------------------------- robustness: fold count
    print("\n=== Sensitivity to fold count ===")
    results["fold_count_sensitivity"] = {}
    for n_splits in (3, config.N_SPLITS, 8):
        fold_scores, _ = run_suite(X_train, y_train, n_splits)
        fold_table = comparison_table(fold_scores)
        results["fold_count_sensitivity"][n_splits] = {
            "winner": fold_table.index[0],
            "rmse": {k: round(float(v), 4) for k, v in fold_table["RMSE"].items()},
        }
        print(f"  {n_splits} folds -> best: {fold_table.index[0]} "
              f"({fold_table['RMSE'].iloc[0]:.4f} \u00b0C)")

    # ------------------------------------------------- robustness: ablation
    print("\n=== Feature ablation ===")
    cv = TimeSeriesSplit(n_splits=config.N_SPLITS)
    results["ablation"] = {}
    for dropped in ([], ["roll_12"], ["month"], ["lag_12"]):
        Xa_train, _, ya_train, _, _ = prepare(drop_features=dropped)
        linear = walk_forward(LinearRegression(), Xa_train, ya_train, cv)
        forest = RandomForestRegressor(
            random_state=config.RANDOM_SEED, **tuned["rf_params"])
        ensemble = walk_forward(forest, Xa_train, ya_train, cv)
        label = "full feature set" if not dropped else f"without {', '.join(dropped)}"
        results["ablation"][label] = {"linear_RMSE": round(linear["RMSE"], 4),
                                      "rf_RMSE": round(ensemble["RMSE"], 4)}
        print(f"  {label:<24} linear {linear['RMSE']:.4f}  forest {ensemble['RMSE']:.4f}")

    # ------------------------------------------------- robustness: windows
    print("\n=== Sensitivity to rolling-window choice ===")
    results["rolling_window_sensitivity"] = {}
    for windows in (config.ROLL_WINDOWS, [3, 6, 24]):
        Xw_train, _, yw_train, _, _ = prepare(roll_windows=windows)
        linear = walk_forward(LinearRegression(), Xw_train, yw_train, cv)
        results["rolling_window_sensitivity"][str(windows)] = round(linear["RMSE"], 4)
        print(f"  windows {windows} -> linear RMSE {linear['RMSE']:.4f} \u00b0C")

    # ------------------------------------------------- robustness: test window
    print("\n=== Sensitivity to held-out window length ===")
    results["test_window_sensitivity"] = {}
    for months in (60, config.TEST_MONTHS, 240):
        _, Xt_test, _, yt_test, _ = prepare(test_months=months)
        baseline = score(yt_test, Xt_test["lag_1"])
        results["test_window_sensitivity"][months] = round(baseline["RMSE"], 4)
        print(f"  {months:>3} months -> baseline RMSE {baseline['RMSE']:.4f} \u00b0C")

    with open(config.RESULTS_DIR / "benchmark.json", "w") as fh:
        json.dump(results, fh, indent=2, default=str)
    print(f"\nWrote {config.RESULTS_DIR / 'benchmark.json'}")


if __name__ == "__main__":
    main()
