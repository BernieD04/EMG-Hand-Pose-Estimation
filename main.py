"""
main.py

Live viewer for the raw EMG stream. Ties together:
  - emg_reader.EMGReader      (background-threaded serial reading)
  - plotter.LivePlotter       (live raw EMG plot, one subplot per channel)
  - trigger.calibrate_baseline / TriggerDetector  (optional: muscle-activity
    trigger that sends a left mouse click, e.g. to play a one-button game)

The plot and the trigger detector consume the SAME stream of samples from one
EMGReader instance, so there's only one serial connection and no risk of
backlog -- the background thread keeps reading regardless of what the
plotting/trigger code is doing.
"""

import threading
import time

from config import NUM_CHANNELS, SERIAL_PORT
from emg_reader import EMGReader
from plotter import LivePlotter
from trigger import TriggerDetector, calibrate_baseline

# --- Config ---
PLOT_HISTORY = 1500

# Muscle-activity click trigger. Off by default: when enabled, every
# contraction on TRIGGER_CHANNEL above THRESHOLD clicks the left mouse button.
ENABLE_CLICK_TRIGGER = False
TRIGGER_CHANNEL = 0   # 0-based channel index
RMS_WINDOW = 40
THRESHOLD = 75
COOLDOWN_SEC = 0.2


def make_click_trigger():
    from pynput.mouse import Button, Controller
    mouse = Controller()

    def on_muscle_trigger(rms):
        print(f"TRIGGER! RMS={rms:.1f}")
        threading.Thread(target=lambda: mouse.click(Button.left), daemon=True).start()

    return on_muscle_trigger


class _SingleChannel:
    """Adapts EMGReader so calibrate_baseline sees one channel's values."""

    def __init__(self, reader, ch):
        self.reader, self.ch = reader, ch

    def get_latest(self):
        return [(ts, vals[self.ch]) for ts, vals in self.reader.get_latest()]


def main():
    reader = EMGReader(port=SERIAL_PORT, num_channels=NUM_CHANNELS)
    reader.start()

    detector = None
    if ENABLE_CLICK_TRIGGER:
        baseline = calibrate_baseline(_SingleChannel(reader, TRIGGER_CHANNEL))
        detector = TriggerDetector(
            baseline, rms_window=RMS_WINDOW, threshold=THRESHOLD,
            cooldown_sec=COOLDOWN_SEC, on_trigger=make_click_trigger(),
        )

    plotter = LivePlotter(
        num_channels=NUM_CHANNELS,
        history=PLOT_HISTORY,
        y_min=0, y_max=1023,
        figsize=(12, 8),
    )

    print(f"Running... watching {NUM_CHANNELS} channels. Close the plot window to stop.")

    try:
        while plotter.is_open():
            samples = reader.get_latest()
            if not samples:
                time.sleep(0.001)
                continue

            # samples is a list of (timestamp, [ch1, ch2, ...]) tuples
            channel_values = [vals for _, vals in samples]
            if detector is not None:
                for vals in channel_values:
                    detector.process_value(vals[TRIGGER_CHANNEL])
            plotter.update(channel_values)

    except KeyboardInterrupt:
        print("[shutdown] Stopped via Ctrl+C.")

    except Exception as e:
        print(f"[shutdown] Exception: {type(e).__name__}: {e}")

    finally:
        print("[shutdown] Beginning cleanup...")
        reader.stop()
        plotter.close()
        print("Done.")


if __name__ == "__main__":
    main()
