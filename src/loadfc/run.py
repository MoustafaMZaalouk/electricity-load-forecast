import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from .data import ensure_data, load_hourly
from .features import FEATURES, folds, mae, make_frame, rmse

METHODS = ["seasonal_naive_24", "seasonal_naive_168", "mean_same_hour_last_4_weeks", "lightgbm_lags"]


def evaluate(hourly, n_folds=6, block_days=28):
    df = make_frame(hourly)
    # last four weeks, same weekday and hour (lags 168, 336, 504, 672 are all >= 24h)
    shifted = [hourly.shift(168 * k) for k in (1, 2, 3, 4)]
    df["mean_same_hour_last_4_weeks"] = pd.concat(shifted, axis=1).mean(axis=1)
    rows = []
    preds_last = None
    for start, end in folds(df.index, n_folds, block_days):
        train = df[df.index < start].dropna(subset=["y"])
        test = df[(df.index >= start) & (df.index < end)]
        # common evaluation mask: target and the two seasonal-naive inputs present
        test = test.dropna(subset=["y", "lag_24", "lag_168", "mean_same_hour_last_4_weeks"])
        model = LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=40,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.9, random_state=0,
                              n_jobs=1, verbose=-1)
        model.fit(train[FEATURES], train["y"])
        p = {
            "seasonal_naive_24": test["lag_24"].to_numpy(),
            "seasonal_naive_168": test["lag_168"].to_numpy(),
            "mean_same_hour_last_4_weeks": test["mean_same_hour_last_4_weeks"].to_numpy(),
            "lightgbm_lags": model.predict(test[FEATURES]),
        }
        row = {"test_start": str(start.date()), "test_end": str(end.date()), "n_test_hours": int(len(test)),
               "n_train_hours": int(len(train))}
        for m in METHODS:
            row[m] = {"mae": round(mae(test["y"], p[m]), 4), "rmse": round(rmse(test["y"], p[m]), 4)}
        rows.append(row)
        preds_last = (test.index, test["y"].to_numpy(), p)
    return rows, preds_last


def summarize(rows):
    out = {}
    for m in METHODS:
        maes = np.array([r[m]["mae"] for r in rows])
        rm = np.array([r[m]["rmse"] for r in rows])
        out[m] = {
            "mae_mean": round(float(maes.mean()), 4),
            "mae_std_over_folds": round(float(maes.std(ddof=1)) if len(maes) > 1 else 0.0, 4),
            "rmse_mean": round(float(rm.mean()), 4),
            "folds_where_beats_seasonal_naive_168_mae": int(sum(r[m]["mae"] < r["seasonal_naive_168"]["mae"] for r in rows)),
        }
    return out


def plot(rows, last, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    x = np.arange(len(rows))
    w = 0.2
    for i, m in enumerate(METHODS):
        axes[0].bar(x + i * w, [r[m]["mae"] for r in rows], w, label=m)
    axes[0].set_xticks(x + 1.5 * w)
    axes[0].set_xticklabels([r["test_start"] for r in rows], rotation=30, fontsize=7)
    axes[0].set_ylabel("MAE (kW) per 28-day fold")
    axes[0].legend(fontsize=6)
    idx, y, p = last
    n = 24 * 7
    axes[1].plot(idx[:n], y[:n], label="actual", color="k")
    axes[1].plot(idx[:n], p["lightgbm_lags"][:n], label="lightgbm_lags")
    axes[1].plot(idx[:n], p["seasonal_naive_168"][:n], label="seasonal_naive_168", alpha=0.6)
    axes[1].set_title("first week of the last fold", fontsize=9)
    axes[1].tick_params(axis="x", labelrotation=30, labelsize=7)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run(n_folds=6, block_days=28, out_dir="results", data_dir="data", hourly=None):
    if hourly is None:
        ensure_data(data_dir)
        hourly = load_hourly(data_dir)
    rows, last = evaluate(hourly, n_folds, block_days)
    result = {
        "dataset": "UCI Individual Household Electric Power Consumption (one household, Dec 2006 to Nov 2010)",
        "target": "hourly mean Global_active_power (kW)",
        "n_hours": int(len(hourly)),
        "missing_hours": int(hourly.isna().sum()),
        "protocol": f"day-ahead forecasting, expanding-window backtest, last {n_folds} blocks of {block_days} days; "
                    "all features use lags of at least 24 hours; one fixed LightGBM configuration, not tuned on test folds",
        "folds": rows,
        "summary": summarize(rows),
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(result, indent=2))
    plot(rows, last, out / "backtest.png")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=6)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    r = run(n_folds=a.folds, out_dir=a.out)
    for m, s in r["summary"].items():
        print(f"{m:30s} mae={s['mae_mean']:.4f} (std {s['mae_std_over_folds']:.4f}) rmse={s['rmse_mean']:.4f}")


if __name__ == "__main__":
    main()
