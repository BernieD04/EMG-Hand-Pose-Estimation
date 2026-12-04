"""
train_regression.py

Trains a regression model to predict hand clench (0 = open, 1 = fist)
from the windowed EMG features produced by feature_extraction.py.

Splits by time block (via GroupShuffleSplit, grouping on session+block --
see GROUP_BLOCK_SEC in feature_extraction.py) rather than a plain random
split, since adjacent sliding windows are highly correlated -- a random
split would leak near-duplicate windows into both train and test and
overstate accuracy.
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, LeaveOneGroupOut

FEATURES_CSV = "data/features.csv"
MODEL_OUT = "data/curl_model.joblib"
PLOT_OUT = "data/regression_result.png"
METRICS_OUT = "data/metrics.json"

NON_FEATURE_COLS = {"session", "block", "window_start", "n_samples", "label"}


def load_data():
    df = pd.read_csv(FEATURES_CSV)
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    X = df[feature_cols].values
    y = df["label"].values
    groups = (df["session"].astype(str) + "_" + df["block"].astype(str)).values
    return X, y, groups, feature_cols


def make_model():
    return RandomForestRegressor(
        n_estimators=300, max_depth=8, min_samples_leaf=3, random_state=0
    )


def cross_validate(X, y, groups):
    """Leave-one-block-out CV. A single 75/25 split holds out only a few
    blocks, so its score swings a lot with which blocks land in test;
    this gives a mean and spread across every block."""
    fold_r2, fold_mae = [], []
    for train_idx, test_idx in LeaveOneGroupOut().split(X, y, groups):
        model = make_model().fit(X[train_idx], y[train_idx])
        pred = model.predict(X[test_idx])
        fold_mae.append(mean_absolute_error(y[test_idx], pred))
        # R^2 is undefined/unstable on a block with ~constant label
        if np.var(y[test_idx]) > 1e-3:
            fold_r2.append(r2_score(y[test_idx], pred))
    return {
        "cv_folds": len(fold_mae),
        "cv_r2_folds_scored": len(fold_r2),
        "cv_r2_mean": float(np.mean(fold_r2)) if fold_r2 else None,
        "cv_r2_std": float(np.std(fold_r2)) if fold_r2 else None,
        "cv_mae_mean": float(np.mean(fold_mae)),
        "cv_mae_std": float(np.std(fold_mae)),
    }


def main():
    X, y, groups, feature_cols = load_data()
    print(f"Loaded {len(y)} windows, {len(feature_cols)} features, "
          f"{len(set(groups))} time-block groups")

    cv = cross_validate(X, y, groups)
    print(f"Leave-one-block-out CV ({cv['cv_folds']} folds):")
    if cv["cv_r2_mean"] is not None:
        print(f"  R^2: {cv['cv_r2_mean']:.3f} +/- {cv['cv_r2_std']:.3f} "
              f"(over {cv['cv_r2_folds_scored']} blocks with varying label)")
    print(f"  MAE: {cv['cv_mae_mean']:.3f} +/- {cv['cv_mae_std']:.3f}\n")

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    model = make_model()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(f"Test R^2:   {r2:.3f}")
    print(f"Test MAE:   {mae:.3f}")
    print(f"Test RMSE:  {rmse:.3f}")

    metrics = {
        "n_windows": int(len(y)),
        "n_blocks": int(len(set(groups))),
        "holdout_r2": float(r2),
        "holdout_mae": float(mae),
        "holdout_rmse": float(rmse),
        **cv,
    }
    with open(METRICS_OUT, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to {METRICS_OUT}")

    importances = sorted(
        zip(feature_cols, model.feature_importances_), key=lambda p: -p[1]
    )
    print("\nTop features:")
    for name, imp in importances[:10]:
        print(f"  {name:16s} {imp:.3f}")

    os.makedirs(os.path.dirname(MODEL_OUT) or ".", exist_ok=True)
    joblib.dump({"model": model, "feature_cols": feature_cols}, MODEL_OUT)
    print(f"\nSaved model to {MODEL_OUT}")

    order = np.argsort(y_test)
    plt.figure(figsize=(10, 4))
    plt.plot(y_test[order], label="true clench", linewidth=2)
    plt.plot(y_pred[order], label="predicted clench", alpha=0.7)
    plt.xlabel("test windows (sorted by true clench)")
    plt.ylabel("clench (0-1)")
    plt.legend()
    plt.title(f"Hand clench regression (held-out blocks): R2={r2:.3f}  MAE={mae:.3f}")
    plt.tight_layout()
    plt.savefig(PLOT_OUT, dpi=120)
    print(f"Saved plot to {PLOT_OUT}")


if __name__ == "__main__":
    main()
