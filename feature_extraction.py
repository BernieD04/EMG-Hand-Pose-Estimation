"""
feature_extraction.py

Turns the raw EMG session CSV (timestamp, ch1..chN, target_curl, tracked)
from data_collection.py into a windowed feature table for regression.

For each channel, computes standard EMG time-domain features over a sliding
time window: MAV, RMS, variance, waveform length, zero crossings, and slope
sign changes. The window's label is the mean target_curl within that window.

Collection is one continuous freeform recording (no trial structure), so
windows are instead bucketed into fixed-length time blocks (GROUP_BLOCK_SEC)
and tagged with that block id -- the training script splits train/test by
block so adjacent, highly-correlated windows can't leak across the split.
Windows where the webcam lost hand tracking for too large a fraction of
their samples are dropped, since their label can't be trusted.
"""

import glob
import os

import numpy as np
import pandas as pd

# --- Config ---
DATA_GLOB = "data/session.csv"
OUTPUT_CSV = "data/features.csv"

# Data collection still records all 4 channels; only these are turned into
# features/used for regression.
USE_CHANNELS = ["ch1", "ch2", "ch3"]

WIN_SEC = 0.2          # window length
STEP_SEC = 0.05         # hop between windows (overlap = WIN_SEC - STEP_SEC)
ZC_THRESHOLD = 4.0       # deadband (ADC units) to reject noise-driven crossings
MIN_SAMPLES = 5          # skip windows with too few samples (gaps/dropouts)

GROUP_BLOCK_SEC = 5.0    # bucket size used for train/test grouping
MIN_TRACKED_FRAC = 0.9   # skip windows where hand tracking was lost too often


def zero_crossings(x, threshold):
    x = x - np.mean(x)
    signs = np.sign(x)
    signs[np.abs(x) < threshold] = 0
    nonzero = signs[signs != 0]
    if len(nonzero) < 2:
        return 0
    return int(np.sum(np.diff(nonzero) != 0))


def slope_sign_changes(x, threshold):
    d = np.diff(x)
    signs = np.sign(d)
    signs[np.abs(d) < threshold] = 0
    nonzero = signs[signs != 0]
    if len(nonzero) < 2:
        return 0
    return int(np.sum(np.diff(nonzero) != 0))


def extract_channel_features(x):
    x = np.asarray(x, dtype=float)
    return {
        "MAV": np.mean(np.abs(x)),
        "RMS": np.sqrt(np.mean(x ** 2)),
        "VAR": np.var(x),
        "WL": np.sum(np.abs(np.diff(x))),
        "ZC": zero_crossings(x, ZC_THRESHOLD),
        "SSC": slope_sign_changes(x, ZC_THRESHOLD),
    }


def process_session(path):
    df = pd.read_csv(path)
    ch_cols = [c for c in USE_CHANNELS if c in df.columns]
    session = os.path.basename(path)

    t = df["timestamp"].values
    t0, t1 = t.min(), t.max()

    rows = []
    win_start = t0
    while win_start + WIN_SEC <= t1:
        win_end = win_start + WIN_SEC
        mask = (t >= win_start) & (t < win_end)
        n = int(mask.sum())
        if n >= MIN_SAMPLES:
            window = df.loc[mask]
            tracked_frac = window["tracked"].mean()
            if tracked_frac >= MIN_TRACKED_FRAC:
                row = {
                    "session": session,
                    "block": int((win_start - t0) // GROUP_BLOCK_SEC),
                    "window_start": win_start,
                    "n_samples": n,
                    "label": window["target_curl"].mean(),
                }
                for ch in ch_cols:
                    feats = extract_channel_features(window[ch].values)
                    for name, val in feats.items():
                        row[f"{ch}_{name}"] = val
                rows.append(row)
        win_start += STEP_SEC

    return rows


def main():
    files = sorted(glob.glob(DATA_GLOB))
    if not files:
        print(f"No files matched {DATA_GLOB}")
        return

    all_rows = []
    for path in files:
        rows = process_session(path)
        print(f"{path}: {len(rows)} windows")
        all_rows.extend(rows)

    out_df = pd.DataFrame(all_rows)
    os.makedirs(os.path.dirname(OUTPUT_CSV) or ".", exist_ok=True)
    out_df.to_csv(OUTPUT_CSV, index=False)
    print(f"Wrote {len(out_df)} windows x {len(out_df.columns)} columns to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
