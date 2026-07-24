"""Loading, cleaning, and feature construction for the GISTEMP v4 global mean series.

The NASA distribution has two quirks that must be handled on read:

  1. A descriptive title line sits above the true column header, so the header
     row is read with a one-row offset.
  2. Months not yet reported are encoded as asterisks rather than empty fields,
     so monthly columns are coerced to numeric with non-numeric tokens treated
     as missing.

The file is distributed in wide form (one row per year, twelve monthly columns)
and is reshaped here into a datetime-indexed monthly series.
"""
import numpy as np
import pandas as pd

import config

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def load_series(path=None):
    """Return the raw reshaped monthly anomaly series, missing values included."""
    path = path or config.DATA_FILE
    raw = pd.read_csv(path, skiprows=1)

    wide = raw[["Year"] + MONTH_NAMES].copy()
    for month in MONTH_NAMES:
        wide[month] = pd.to_numeric(wide[month], errors="coerce")

    long = wide.melt(id_vars="Year", value_vars=MONTH_NAMES,
                     var_name="MonthName", value_name="anomaly")
    long["month"] = long["MonthName"].map({n: i + 1 for i, n in enumerate(MONTH_NAMES)})
    long["date"] = pd.to_datetime(
        dict(year=long["Year"], month=long["month"], day=1))

    return long.sort_values("date").set_index("date")["anomaly"]


def clean_series(series):
    """Trim unreported trailing months and interpolate any interior gaps.

    Trailing months of the current year have not been observed and are dropped
    rather than imputed. Interior gaps, if any exist, are filled by time-based
    interpolation. In the current vintage of the global mean product there are
    none, so every modeled value is a reported NASA observation.
    """
    clean = series.loc[:series.last_valid_index()].copy()
    interior_gaps = int(clean.isna().sum())
    if interior_gaps:
        clean = clean.interpolate(method="time")
    return clean, interior_gaps


def build_features(clean, lags=None, roll_windows=None):
    """Convert the univariate series into a supervised learning table.

    The target is the anomaly in the current month. Every predictor is derived
    exclusively from preceding months: the one-month shift applied before each
    rolling calculation is what prevents the target leaking into its own
    predictor.
    """
    lags = config.LAGS if lags is None else lags
    roll_windows = config.ROLL_WINDOWS if roll_windows is None else roll_windows

    frame = pd.DataFrame(index=clean.index)
    frame["y"] = clean

    for lag in lags:
        frame[f"lag_{lag}"] = clean.shift(lag)

    for window in roll_windows:
        frame[f"roll_{window}"] = clean.shift(1).rolling(window).mean()

    frame["month"] = frame.index.month

    return frame.dropna()


def temporal_split(frame, test_months=None, drop_features=None):
    """Split chronologically into training and held-out test sets.

    Returns (X_train, X_test, y_train, y_test, feature_names). The split is by
    position, never randomized, so the test set is strictly the most recent
    block of the record.
    """
    test_months = config.TEST_MONTHS if test_months is None else test_months
    drop_features = config.DROP_FEATURES if drop_features is None else drop_features

    features = [c for c in frame.columns if c != "y" and c not in drop_features]
    X, y = frame[features], frame["y"]

    return (X.iloc[:-test_months], X.iloc[-test_months:],
            y.iloc[:-test_months], y.iloc[-test_months:], features)


def prepare(lags=None, roll_windows=None, test_months=None, drop_features=None):
    """Convenience wrapper running the full pipeline from file to split arrays."""
    series = load_series()
    clean, _ = clean_series(series)
    frame = build_features(clean, lags, roll_windows)
    return temporal_split(frame, test_months, drop_features)
