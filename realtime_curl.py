"""
realtime_curl.py

Loads the trained model from train_regression.py and runs it live against
the EMG stream, computing the same sliding-window features as
feature_extraction.py (imported directly, so the two never drift out of
sync) and plotting the predicted hand clench (0 = open, 1 = fist) in real time.
"""

import time
from collections import deque

import joblib
import matplotlib.pyplot as plt
import numpy as np

from config import NUM_CHANNELS, SERIAL_PORT
from emg_reader import EMGReader
from feature_extraction import (
    MIN_SAMPLES,
    STEP_SEC,
    USE_CHANNELS,
    WIN_SEC,
    extract_channel_features,
)

# --- Config ---
MODEL_PATH = "data/curl_model.joblib"

PLOT_HISTORY_SEC = 10
EMA_ALPHA = 0.4  # smoothing on displayed curl; 1.0 = no smoothing

CHANNEL_INDEX = {f"ch{i + 1}": i for i in range(NUM_CHANNELS)}
BUFFER_MARGIN_SEC = WIN_SEC * 1.5  # how much extra history to keep around a window


class CurlPlotter:
    """Scrolling line plot of predicted curl over time, plus a live gauge bar."""

    def __init__(self, history_sec):
        self.history_sec = history_sec
        self.times = deque()
        self.values = deque()

        plt.ion()
        self.fig, (self.ax_line, self.ax_gauge) = plt.subplots(
            2, 1, figsize=(8, 6), gridspec_kw={"height_ratios": [3, 1]}
        )

        (self.line,) = self.ax_line.plot([], [], color="steelblue", linewidth=2)
        self.ax_line.set_ylim(-0.05, 1.05)
        self.ax_line.set_ylabel("predicted curl")
        self.ax_line.set_xlabel("seconds ago")
        self.ax_line.set_title("Hand Clench -- Live Prediction")
        self.ax_line.invert_xaxis()

        self.ax_gauge.set_xlim(0, 1)
        self.ax_gauge.set_ylim(0, 1)
        self.ax_gauge.set_yticks([])
        self.ax_gauge.set_xlabel("curl")
        self.bar = self.ax_gauge.barh(0.5, 0, height=1.0, color="seagreen")[0]
        self.gauge_text = self.ax_gauge.text(
            0.5, 0.5, "0%", ha="center", va="center", fontsize=16, color="black"
        )

        self.fig.tight_layout()
        self.fig_num = self.fig.number

    def update(self, t, curl):
        if not self.is_open():
            return

        self.times.append(t)
        self.values.append(curl)
        cutoff = t - self.history_sec
        while self.times and self.times[0] < cutoff:
            self.times.popleft()
            self.values.popleft()

        xs = [t - ti for ti in self.times]
        self.line.set_data(xs, self.values)
        self.ax_line.set_xlim(self.history_sec, 0)

        self.bar.set_width(curl)
        self.bar.set_color(plt.cm.RdYlGn_r(curl))
        self.gauge_text.set_text(f"{curl * 100:.0f}%")

        plt.pause(0.001)

    def is_open(self):
        return plt.fignum_exists(self.fig_num)

    def close(self):
        if self.is_open():
            plt.close(self.fig)


def build_feature_vector(window_by_channel, feature_cols):
    row = {}
    for ch, values in window_by_channel.items():
        feats = extract_channel_features(np.array(values))
        for name, val in feats.items():
            row[f"{ch}_{name}"] = val
    return [row[c] for c in feature_cols]


def main():
    bundle = joblib.load(MODEL_PATH)
    model, feature_cols = bundle["model"], bundle["feature_cols"]
    print(f"Loaded model with {len(feature_cols)} features: {feature_cols}")

    reader = EMGReader(port=SERIAL_PORT, num_channels=NUM_CHANNELS)
    reader.start()

    plotter = CurlPlotter(history_sec=PLOT_HISTORY_SEC)

    buffer = deque()  # (timestamp, [ch1..chN])
    smoothed_curl = 0.0
    last_predict_time = 0.0

    print("Running... close the plot window to stop.")

    try:
        while plotter.is_open():
            samples = reader.get_latest()
            if samples:
                buffer.extend(samples)

            now = time.time()
            cutoff = now - WIN_SEC - BUFFER_MARGIN_SEC
            while buffer and buffer[0][0] < cutoff:
                buffer.popleft()

            if now - last_predict_time >= STEP_SEC:
                last_predict_time = now
                win_start = now - WIN_SEC
                window_samples = [(ts, vals) for ts, vals in buffer if ts >= win_start]

                if len(window_samples) >= MIN_SAMPLES:
                    window_by_channel = {
                        ch: [vals[CHANNEL_INDEX[ch]] for _, vals in window_samples]
                        for ch in USE_CHANNELS
                    }
                    features = build_feature_vector(window_by_channel, feature_cols)
                    raw_curl = float(model.predict([features])[0])
                    raw_curl = min(max(raw_curl, 0.0), 1.0)
                    smoothed_curl += EMA_ALPHA * (raw_curl - smoothed_curl)
                    plotter.update(now, smoothed_curl)

            time.sleep(0.005)

    except KeyboardInterrupt:
        print("\n[shutdown] Stopped via Ctrl+C.")

    finally:
        reader.stop()
        plotter.close()
        print("Done.")


if __name__ == "__main__":
    main()
