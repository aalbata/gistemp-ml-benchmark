"""Exploratory analysis of the GISTEMP v4 global mean anomaly record.

Characterizes coverage, decade-scale warming, and the relative size of the
trend, seasonal, and residual components. The trend-to-seasonal ratio computed
here anticipates the model comparison result: a series dominated by a monotone
trend, with negligible seasonality, favors models that can extrapolate.

Outputs: figures/record.png, figures/decomposition.png, results/exploration.json
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose

import config
from data_prep import load_series, clean_series, build_features, temporal_split

sns.set_theme(style=config.PLOT_STYLE)


def main():
    series = load_series()
    clean, interior_gaps = clean_series(series)

    summary = {
        "raw_month_slots": int(len(series)),
        "raw_range": [str(series.index.min().date()), str(series.index.max().date())],
        "missing_values": int(series.isna().sum()),
        "interior_gaps_interpolated": interior_gaps,
        "observations_used": int(len(clean)),
        "clean_range": [str(clean.index.min().date()), str(clean.index.max().date())],
    }

    print(f"Month slots read      : {summary['raw_month_slots']}")
    print(f"Missing values        : {summary['missing_values']} (unreported future months)")
    print(f"Interior gaps         : {interior_gaps}")
    print(f"Observations used     : {summary['observations_used']} "
          f"({summary['clean_range'][0]} to {summary['clean_range'][1]})")

    # ------------------------------------------------------------ full record
    fig, ax = plt.subplots(figsize=(12, 4))
    clean.plot(ax=ax, linewidth=0.8, color=config.LINE_COLOR)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_title("GISTEMP global monthly temperature anomaly, 1880 to present")
    ax.set_ylabel("Anomaly (\u00b0C vs 1951\u20131980)")
    ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "record.png", dpi=config.FIG_DPI)
    plt.close(fig)

    decade_means = clean.groupby((clean.index.year // 10) * 10).mean()
    summary["decade_means"] = {int(k): round(float(v), 4) for k, v in decade_means.items()}
    summary["last_12_month_mean"] = round(float(clean.iloc[-12:].mean()), 4)
    summary["warmest_month"] = {"value": float(clean.max()),
                                "date": str(clean.idxmax().date())}
    summary["coldest_month"] = {"value": float(clean.min()),
                                "date": str(clean.idxmin().date())}

    print(f"\n1880s mean            : {summary['decade_means'][1880]:+.3f} \u00b0C")
    print(f"2020s mean to date    : {summary['decade_means'][2020]:+.3f} \u00b0C")
    print(f"Trailing 12-month mean: {summary['last_12_month_mean']:+.3f} \u00b0C")
    print(f"Warmest month         : {summary['warmest_month']['date']} "
          f"({summary['warmest_month']['value']:+.2f} \u00b0C)")
    print(f"Coldest month         : {summary['coldest_month']['date']} "
          f"({summary['coldest_month']['value']:+.2f} \u00b0C)")

    # ------------------------------------------------------------ decomposition
    decomposition = seasonal_decompose(clean, model="additive", period=12)
    fig = decomposition.plot()
    fig.set_size_inches(12, 8)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "decomposition.png", dpi=config.FIG_DPI)
    plt.close(fig)

    seasonal = decomposition.seasonal.dropna()
    trend = decomposition.trend.dropna()
    residual = decomposition.resid.dropna()

    summary["seasonal_amplitude"] = round(float(seasonal.max() - seasonal.min()), 4)
    summary["trend_span"] = round(float(trend.iloc[-1] - trend.iloc[0]), 4)
    summary["seasonal_sd"] = round(float(seasonal.std()), 4)
    summary["trend_sd"] = round(float(trend.std()), 4)
    summary["residual_sd"] = round(float(residual.std()), 4)
    summary["trend_to_seasonal_sd_ratio"] = round(
        summary["trend_sd"] / summary["seasonal_sd"], 1)

    print(f"\nSeasonal amplitude    : {summary['seasonal_amplitude']:.4f} \u00b0C")
    print(f"Trend span            : {summary['trend_span']:.4f} \u00b0C")
    print(f"Residual SD           : {summary['residual_sd']:.4f} \u00b0C")
    print(f"Trend:seasonal SD     : {summary['trend_to_seasonal_sd_ratio']:.1f} to 1")

    # ------------------------------------------------------------ split shape
    frame = build_features(clean)
    X_train, X_test, y_train, y_test, features = temporal_split(frame)
    summary["modeling_rows"] = int(len(frame))
    summary["feature_names"] = features
    summary["train_months"] = int(len(X_train))
    summary["test_months"] = int(len(X_test))
    summary["train_range"] = [str(X_train.index.min().date()), str(X_train.index.max().date())]
    summary["test_range"] = [str(X_test.index.min().date()), str(X_test.index.max().date())]

    print(f"\nModeling rows         : {summary['modeling_rows']} "
          f"({len(features)} features)")
    print(f"Training set          : {summary['train_months']} months "
          f"({summary['train_range'][0]} to {summary['train_range'][1]})")
    print(f"Held-out test set     : {summary['test_months']} months "
          f"({summary['test_range'][0]} to {summary['test_range'][1]})")

    with open(config.RESULTS_DIR / "exploration.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nWrote {config.RESULTS_DIR / 'exploration.json'}")


if __name__ == "__main__":
    main()
