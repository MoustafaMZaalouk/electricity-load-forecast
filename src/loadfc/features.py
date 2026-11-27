"""Day-ahead features: every lag is at least 24 hours, so all are known at midnight of the forecast day."""
import numpy as np
import pandas as pd

LAGS = (24, 48, 168)


def make_frame(hourly):
    df = pd.DataFrame({"y": hourly})
    for lag in LAGS:
        df[f"lag_{lag}"] = hourly.shift(lag)
    df["mean_24h_ending_lag24"] = hourly.shift(24).rolling(24, min_periods=12).mean()
    df["mean_7d_ending_lag24"] = hourly.shift(24).rolling(168, min_periods=84).mean()
    idx = df.index
    df["hour"] = idx.hour
    df["dow"] = idx.dayofweek
    df["month"] = idx.month
    return df


FEATURES = ["lag_24", "lag_48", "lag_168", "mean_24h_ending_lag24", "mean_7d_ending_lag24", "hour", "dow", "month"]


def folds(index, n_folds=6, block_days=28):
    """Expanding-window folds: the last n_folds blocks of block_days, each trained on all earlier data."""
    end = index.max().normalize() + pd.Timedelta(days=1)
    out = []
    for k in range(n_folds, 0, -1):
        test_end = end - pd.Timedelta(days=block_days * (k - 1))
        test_start = test_end - pd.Timedelta(days=block_days)
        out.append((test_start, test_end))
    return out


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))
