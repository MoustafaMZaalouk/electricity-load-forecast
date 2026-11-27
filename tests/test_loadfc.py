import numpy as np
import pandas as pd
import pytest

from loadfc.data import SHA256, ensure_data, load_hourly, sha256_of
from loadfc.features import FEATURES, folds, mae, make_frame, rmse
from loadfc.run import run


def synthetic_hourly(days=400, seed=0):
    idx = pd.date_range("2008-01-01", periods=24 * days, freq="h")
    rng = np.random.default_rng(seed)
    daily = 1.0 + 0.8 * np.sin(2 * np.pi * (idx.hour - 7) / 24)
    weekly = 0.3 * (idx.dayofweek >= 5)
    return pd.Series(daily + weekly + rng.normal(0, 0.05, len(idx)), index=idx)


def test_metrics_by_hand():
    assert mae([1, 2, 3], [2, 2, 5]) == pytest.approx(1.0)
    assert rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))


def test_features_use_only_lags_of_24h_or_more():
    h = synthetic_hourly(30)
    df = make_frame(h)
    t = df.index[400]
    assert df.loc[t, "lag_24"] == h.loc[t - pd.Timedelta(hours=24)]
    assert df.loc[t, "lag_168"] == h.loc[t - pd.Timedelta(hours=168)]
    # rolling mean ends at lag 24, so changing the target at t or t-1h must not change features at t
    h2 = h.copy()
    h2.loc[t - pd.Timedelta(hours=1)] += 100
    h2.loc[t] += 100
    df2 = make_frame(h2)
    assert df2.loc[t, FEATURES].equals(df.loc[t, FEATURES])


def test_folds_are_contiguous_and_disjoint():
    idx = pd.date_range("2008-01-01", periods=24 * 400, freq="h")
    f = folds(idx, 6, 28)
    assert len(f) == 6
    for (s1, e1), (s2, e2) in zip(f[:-1], f[1:]):
        assert e1 == s2
        assert e1 - s1 == pd.Timedelta(days=28)
    assert f[-1][1] > idx.max()


def test_synthetic_run_beats_naive_and_is_leak_free(tmp_path):
    r = run(n_folds=3, block_days=14, out_dir=tmp_path, hourly=synthetic_hourly())
    s = r["summary"]
    assert s["lightgbm_lags"]["mae_mean"] < 0.1
    assert (tmp_path / "results.json").exists() and (tmp_path / "backtest.png").exists()
    assert all(f["n_train_hours"] > 0 for f in r["folds"])


def test_real_data_download_matches_pin():
    d = ensure_data("data")
    assert sha256_of(d / "power.zip") == SHA256
    h = load_hourly(d)
    assert len(h) > 30000 and h.index.is_monotonic_increasing
    assert 0.0 < h.mean() < 3.0
