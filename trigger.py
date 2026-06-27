"""
trigger.py

Handles baseline calibration and RMS-based trigger detection for muscle activity.
Designed to be fed samples incrementally from main.py's loop.
"""

import numpy as np
from collections import deque
import time


def calibrate_baseline(reader, duration_sec=3):
    """Reads from the EMGReader for `duration_sec` seconds while the muscle
    is at rest, and returns the average value as the baseline."""
    print(f"Calibrating baseline... relax your muscle for {duration_sec} seconds.")
    samples = []
    start = time.time()
    while time.time() - start < duration_sec:
        for _, val in reader.get_latest():
            samples.append(val)
        time.sleep(0.01)

    baseline = np.mean(samples) if samples else 0
    print(f"Calibrated baseline: {baseline:.1f}")
    return baseline


class TriggerDetector:
    """Tracks a rolling RMS of the baseline-subtracted signal and fires
    on_trigger() once when the RMS crosses above threshold, with hysteresis
    to avoid rapid re-triggering, plus a cooldown timer."""

    def __init__(self, baseline, rms_window=50, threshold=80,
                 reset_ratio=0.7, cooldown_sec=0.3, on_trigger=None):
        self.baseline = baseline
        self.window = deque(maxlen=rms_window)
        self.threshold = threshold
        self.reset_threshold = threshold * reset_ratio
        self.cooldown_sec = cooldown_sec
        self.on_trigger = on_trigger or (lambda rms: print(f"TRIGGER! RMS={rms:.1f}"))

        self._is_active = False
        self._last_trigger_time = 0

    def process_value(self, val):
        """Feed a single new raw sample. Call this for every incoming sample."""
        centered = val - self.baseline
        self.window.append(centered)

        if len(self.window) < self.window.maxlen:
            return None  # not enough data yet to compute a meaningful RMS

        rms = np.sqrt(np.mean(np.square(self.window)))
        now = time.time()

        if (rms > self.threshold and not self._is_active
                and (now - self._last_trigger_time) > self.cooldown_sec):
            self._is_active = True
            self._last_trigger_time = now
            self.on_trigger(rms)
        elif rms < self.reset_threshold:
            self._is_active = False

        return rms