# GISTEMP v4 Machine Learning Benchmark

Walk-forward benchmark of classical machine learning models against a naive
persistence baseline on NASA's GISS Surface Temperature Analysis (GISTEMP v4)
monthly global mean temperature anomalies, 1880 to present.

Summer research project, Norwich University, funded by the Vermont Space Grant
Consortium.

- **Student researcher:** Kylie Farris, Mechanical Engineering '27
- **Faculty mentor:** Ali Al Bataineh, Ph.D., Director, AI Center; Associate 
  Professor of Electrical and Computer Engineering

## Research question

Can machine learning models predict the next month's global mean temperature
anomaly more accurately than a naive forecast that simply repeats the current
month's value, and does added model complexity improve that prediction?

## Headline result

Linear regression was the only model to beat the persistence baseline.

| Model | Walk-forward RMSE (°C) | vs. baseline |
|---|---|---|
| **Linear regression** | **0.1120** | **−7.44%** |
| Persistence baseline | 0.1210 | — |
| Polynomial (degree 2) | 0.1212 | +0.21% |
| Random Forest | 0.1609 | +33.04% |
| Polynomial (degree 3) | 0.1926 | +59.24% |
| Support Vector Regression | 0.2417 | +99.81% |
| Polynomial (degree 4) | 0.8881 | +634.21% |

Confirmed on a held-out 120-month block never used for training or tuning:
linear regression 0.1061 °C against the baseline's 0.1144 °C, a 7.28%
improvement closely matching the cross-validated margin.

### Why complexity fails here

Random Forest and SVR cannot predict outside the range of target values seen
during training. A forest averages leaf values, each a mean of training targets,
so the training maximum is a hard ceiling on its output. On a monotonically
warming record every walk-forward test block sits above everything preceding it,
so the ceiling binds in every fold:

| Fold | Training max (°C) | Test max (°C) | Highest RF prediction (°C) | Mean bias (°C) |
|---|---|---|---|---|
| 1 | 0.16 | 0.21 | −0.010 | +0.0473 |
| 2 | 0.21 | 0.42 | 0.015 | −0.0657 |
| 3 | 0.42 | 0.39 | 0.208 | −0.0125 |
| 4 | 0.42 | 0.80 | 0.209 | −0.0825 |
| 5 | 0.80 | 1.36 | 0.486 | −0.1951 |

The bias grows monotonically as the gap widens. The limitation is architectural,
not a tuning failure. Linear regression has no such ceiling: its coefficients
extend indefinitely, so a trend observed in training continues into the test
period at no cost.

Seasonal decomposition anticipates this before any model is fitted. The seasonal
component spans only 0.0525 °C peak to trough while the trend spans 1.344 °C, a
ratio of roughly 27 to 1 by standard deviation. A series dominated by a monotone
trend is close to the ideal case for a linear model on lagged inputs and close to
the worst case for learners that interpolate within a training envelope.

## Methodology notes

**Walk-forward validation throughout.** Ordinary k-fold cross-validation shuffles
observations across folds, which on an autocorrelated series lets a model train
on later months and be tested on earlier ones. Every result here uses
`TimeSeriesSplit`, where each fold trains only on past observations and is tested
on the block immediately following. The hyperparameter grid searches run under
the same splits so tuning cannot exploit future information either.

**Leakage-free features.** Rolling means are computed on a series shifted forward
one month, so no window ever contains the month being predicted.

**Baseline first.** The persistence baseline was computed before any model was
fitted. It scores R² = 0.6310 on the held-out block with zero parameters, which
is why reporting model R² without a baseline comparison is misleading on this
dataset.

## Repository layout

```
data/     NASA source file (vintage: January 1880 – June 2026)
src/      analysis scripts, run in numbered order
figures/  generated plots
results/  generated JSON and CSV metrics
```

## Reproducing

Requires Python 3.10 or later.

```bash
pip install -r requirements.txt
cd src
python 01_explore.py         # coverage, decade means, decomposition
python 02_benchmark.py       # model comparison, importance, robustness checks
python 03_extrapolation.py   # extrapolation ceiling diagnostic
```

The Random Forest and all grid searches are seeded (`RANDOM_SEED = 42`) and
walk-forward splits are deterministic, so every figure and table reproduces
exactly. `02_benchmark.py` re-tunes the full suite at three fold settings and
takes a few minutes.

All parameters affecting a reported number are collected in `src/config.py`.

Developed and verified with Python 3.12, pandas 3.0.2, NumPy 2.4.4,
scikit-learn 1.8.0, statsmodels 0.14.6, Matplotlib 3.10.8, Seaborn 0.13.2.

## Data

`data/GLB.Ts+dSST.csv` is the GISTEMP v4 combined land–ocean global mean series
from NASA GISS: <https://data.giss.nasa.gov/gistemp/>

Values are monthly anomalies in °C relative to the 1951–1980 base period. The
copy committed here covers January 1880 through June 2026 and contains no
interior gaps, so every modeled value is a reported observation rather than an
interpolated estimate.

GISTEMP is a living product. NASA revises it as station records are updated and
appends each new month on publication, so re-running against a later download
will shift reported values slightly and lengthen the held-out window. The
qualitative conclusions are robust to this, as the fold-count and test-window
sensitivity analyses show, but digit-for-digit agreement requires this vintage.

## Limitations

- Predictors derive from the temperature series alone. No CO₂, ENSO, solar, or
  volcanic forcings are included, so the models cannot represent physical drivers.
- One-step-ahead horizon only. Nothing here supports multi-year projection.
- The global mean averages away spatial detail; regional heterogeneity is
  invisible in this target by construction.
- Point predictions are reported without intervals, and GISTEMP's own
  measurement uncertainty is not propagated. The 7% margin over baseline is a
  consistent observation across five folds and one held-out decade, not a
  statistically certified effect.
- Feature importances are impurity-based and biased toward high-cardinality
  continuous predictors; permutation importance would be more defensible.

## Next steps

The most direct follow-up is to detrend the target, model the residual with
Random Forest and SVR, and add the trend back. This tests the extrapolation
mechanism head-on with a falsifiable prediction: on a detrended target the
flexible models should become competitive with or superior to linear regression.

Also planned: ARIMA and SARIMA, which address non-stationarity by differencing;
K-means clustering of regional anomalies; a multi-variable extension using CO₂
and satellite altimetry sea-level records; and diagnostics on the winning linear
model, including multicollinearity among lag features and residual
autocorrelation.

## References

Hansen, J., Ruedy, R., Sato, M., & Lo, K. (2010). Global surface temperature
change. *Reviews of Geophysics*, 48(4), RG4004.

Lenssen, N. J. L., Schmidt, G. A., Hansen, J. E., Menne, M. J., Persin, A.,
Ruedy, R., & Zyss, D. (2019). Improvements in the GISTEMP uncertainty model.
*Journal of Geophysical Research: Atmospheres*, 124(12), 6307–6326.

Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python.
*Journal of Machine Learning Research*, 12, 2825–2830.

Reichstein, M., Camps-Valls, G., Stevens, B., Jung, M., Denzler, J.,
Carvalhais, N., & Prabhat. (2019). Deep learning and process understanding for
data-driven Earth system science. *Nature*, 566(7743), 195–204.

Durhasan, T., Pinar, E., Uluocak, I., & Bilgili, M. (2025). Future forecast of
global mean surface temperature using machine learning and conventional time
series methods. *Theoretical and Applied Climatology*, 156(1), 1–18.
