"""Project-wide configuration.

Every parameter that affects a reported number lives here, so results can be
traced to the settings that produced them.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "GLB.Ts+dSST.csv"
FIGURES_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"

for _d in (FIGURES_DIR, RESULTS_DIR):
    _d.mkdir(exist_ok=True)

# ---------------------------------------------------------------- reproducibility
RANDOM_SEED = 42

# ---------------------------------------------------------------- features
# Lagged anomalies, in months, used as predictors.
LAGS = [1, 2, 3, 6, 12]

# Rolling-mean windows, in months. Each is computed on a series shifted forward
# by one month so the window never contains the month being predicted.
ROLL_WINDOWS = [3, 12]

# Features to exclude from a run; used for ablation experiments.
DROP_FEATURES = []

# ---------------------------------------------------------------- validation
# Months withheld from all training and tuning for the final evaluation.
TEST_MONTHS = 120

# Walk-forward folds used for cross-validation and grid search.
N_SPLITS = 5

# ---------------------------------------------------------------- models
POLY_DEGREES = [2, 3, 4]

RF_GRID = {
    "n_estimators": [200, 400],
    "max_depth": [None, 6, 12],
}

SVR_GRID = {
    "svr__C": [1, 10, 100],
    "svr__gamma": ["scale", "auto"],
}

GRID_SCORING = "neg_root_mean_squared_error"

# ---------------------------------------------------------------- plotting
PLOT_STYLE = "whitegrid"
LINE_COLOR = "#1f4e79"
ACCENT_COLOR = "#c55a11"
FIG_DPI = 150
