"""
train_regression.py

Trains a regression model to predict index finger curl (0-1) from the
windowed EMG features produced by feature_extraction.py.

Splits by time block (via GroupShuffleSplit, grouping on session+block --
see GROUP_BLOCK_SEC in feature_extraction.py) rather than a plain random
split, since adjacent sliding windows are highly correlated -- a random
split would leak near-duplicate windows into both train and test and
overstate accuracy.
"""

import os

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

FEATURES_CSV = "data/features.csv"
MODEL_OUT = "data/curl_model.joblib"
PLOT_OUT = "data/regression_result.png"

NON_FEATURE_COLS = {"session", "block", "window_start", "n_samples", "label"}


def load_data():
    df = pd.read_csv(FEATURES_CSV)
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    X = df[feature_cols].values
    y = df["label"].values
    groups = (df["session"].astype(str) + "_" + df["block"].astype(str)).values
    return X, y, groups, feature_cols


def main():
    X, y, groups, feature_cols = load_data()
    print(f"Loaded {len(y)} windows, {len(feature_cols)} features, "
          f"{len(set(groups))} time-block groups")

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    model = RandomForestRegressor(
        n_estimators=300, max_depth=8, min_samples_leaf=3, random_state=0
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(f"Test R^2:   {r2:.3f}")
    print(f"Test MAE:   {mae:.3f}")
    print(f"Test RMSE:  {rmse:.3f}")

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
    plt.plot(y_test[order], label="true curl", linewidth=2)
    plt.plot(y_pred[order], label="predicted curl", alpha=0.7)
    plt.xlabel("test windows (sorted by true curl)")
    plt.ylabel("curl (0-1)")
    plt.legend()
    plt.title(f"Curl regression: R2={r2:.3f}  MAE={mae:.3f}")
    plt.tight_layout()
    plt.savefig(PLOT_OUT, dpi=120)
    print(f"Saved plot to {PLOT_OUT}")


if __name__ == "__main__":
    main()
