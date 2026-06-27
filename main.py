"""
main.py

Entry point. Ties together:
  - emg_reader.EMGReader      (background-threaded serial reading)
  - trigger.calibrate_baseline / TriggerDetector  (muscle-activity trigger)
  - plotter.LivePlotter       (live raw EMG plot)

Both the plot and the trigger detector consume the SAME stream of samples
from one EMGReader instance, so there's only one serial connection and no
risk of backlog -- the background thread keeps reading regardless of what
the plotting/trigger code is doing.
"""

import time
import threading
from pynput.mouse import Button, Controller
from pynput.mouse import Controller, Button
from emg_reader import EMGReader
from trigger import calibrate_baseline, TriggerDetector
from plotter import LivePlotter

# --- Config ---
SERIAL_PORT = 'COM3'
RMS_WINDOW = 20
THRESHOLD = 40          # TUNE THIS based on observed RMS values
COOLDOWN_SEC = 0.2
PLOT_HISTORY = 500

mouse = Controller()

def on_muscle_trigger(rms):
    print(f"TRIGGER! RMS={rms:.1f}")
    threading.Thread(target=lambda: mouse.click(Button.left), daemon=True).start()

def main():
    reader = EMGReader(port=SERIAL_PORT)
    reader.start()

    baseline = calibrate_baseline(reader, duration_sec=3)

    detector = TriggerDetector(
        baseline=baseline,
        rms_window=RMS_WINDOW,
        threshold=THRESHOLD,
        cooldown_sec=COOLDOWN_SEC,
        on_trigger=on_muscle_trigger,
    )

    plotter = LivePlotter(history=PLOT_HISTORY, y_min=0, y_max=1023, figsize=(4,6),
                           title="Live EMG + Trigger Demo")

    print("Running... flex to test the trigger. Close the plot window to stop.")

    try:
        while plotter.is_open():
            samples = reader.get_latest()
            if not samples:
                time.sleep(0.001)
                continue

            values = [val for _, val in samples]

            # Feed every sample to the trigger detector
            for val in values:
                detector.process_value(val)

            # Update the plot with the whole batch at once
            plotter.update(values)

    except KeyboardInterrupt:
        print("Stopped via Ctrl+C.")

    finally:
        reader.stop()
        plotter.close()
        print("Serial port closed cleanly.")


if __name__ == "__main__":
    main()