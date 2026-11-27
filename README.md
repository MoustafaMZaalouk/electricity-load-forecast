# electricity-load-forecast

[![ci](https://github.com/MoustafaMZaalouk/electricity-load-forecast/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MoustafaMZaalouk/electricity-load-forecast/actions/workflows/ci.yml)

Day-ahead hourly forecasts of one household's electricity use, comparing simple seasonal baselines with a LightGBM model on lag features, using a rolling-origin backtest. CPU only, runs in about 10 seconds after the data download.

This is an AI-assisted educational project written by a student. It is not a utility or production forecasting system, not client work, and the results are for one household only.

## Results (mean over 6 backtest folds of 28 days; target is hourly mean power in kW)

| method | MAE (kW) | std of MAE over folds | RMSE (kW) | folds where LightGBM has lower MAE |
|---|---|---|---|---|
| `seasonal_naive_24` | 0.472 | 0.148 | 0.700 | 4 of 6 |
| `seasonal_naive_168` | 0.539 | 0.119 | 0.773 | 6 of 6 |
| `mean_same_hour_last_4_weeks` | 0.474 | 0.053 | 0.643 | 6 of 6 |
| `lightgbm_lags` | 0.402 | 0.087 | 0.553 | n/a |

Per-fold MAE (kW):

| fold | test hours used | seasonal_naive_24 | seasonal_naive_168 | mean_same_hour_last_4_weeks | lightgbm_lags |
|---|---|---|---|---|---|
| 2010-06-12 to 2010-07-10 | 672 | 0.506 | 0.529 | 0.452 | 0.392 |
| 2010-07-10 to 2010-08-07 | 672 | 0.322 | 0.447 | 0.430 | 0.335 |
| 2010-08-07 to 2010-09-04 | 410 | 0.267 | 0.398 | 0.429 | 0.283 |
| 2010-09-04 to 2010-10-02 | 561 | 0.501 | 0.505 | 0.451 | 0.402 |
| 2010-10-02 to 2010-10-30 | 585 | 0.619 | 0.650 | 0.530 | 0.488 |
| 2010-10-30 to 2010-11-27 | 670 | 0.618 | 0.708 | 0.552 | 0.508 |

Plot: `results/backtest.png`. Full numbers: `results/results.json`.

## How to read this
- Every feature is a lag of at least 24 hours, so everything is known at midnight before the forecast day. A test checks that changing the last 24 hours of data does not change the features.
- LightGBM has the lowest mean MAE and RMSE. It has lower MAE than `seasonal_naive_168` and `mean_same_hour_last_4_weeks` in all 6 folds, but only in 4 of 6 against `seasonal_naive_24`: that baseline wins in the July and August folds.
- The mean MAE gain over the best simple baseline (`seasonal_naive_24`, 0.472) is about 0.07 kW. The std of MAE across folds is 0.09 to 0.15 kW, so fold difficulty matters about as much as the model choice, and six folds are too few for a firm ranking.
- The six folds cover June to November 2010 only. Winter heating months are not in the test folds, so the results say nothing about them.
- The hyperparameters of LightGBM are fixed in advance, not tuned on the test folds. It is one run with one random seed.
- 421 of 34,589 hours have no valid reading and are left out of both training and evaluation. The August fold has fewer test hours because of a gap of about 119 hours of missing readings from 17 August 2010; the last fold ends where the data ends (26 November 2010).
- Data is one household in Sceaux, near Paris (about 4 years, December 2006 to November 2010). Nothing here is claimed for other households or for the grid.
- Point forecasts only, no prediction intervals.

## Data
Not included. `make run` downloads the archive from the UCI repository (about 20 MB) and checks its SHA-256 (`9f84b4...3ff`) before use. Dataset: Hebrail, G. and Berard, A. (2006), "Individual Household Electric Power Consumption", UCI Machine Learning Repository, DOI 10.24432/C58K54. UCI lists the dataset under CC BY 4.0. Code here is MIT only.

## Run
```
pip install -r requirements.txt
make test     # 5 tests; downloads the dataset once
make smoke    # 1-fold run
make run      # full run, rewrites results/
```

## Layout
`src/loadfc/` data, features, run | `tests/` | `results/` committed output of the last full run | `.github/workflows/ci.yml`

## License
MIT, code only. Copyright Moustafa Mouhamed Zaalouk.
