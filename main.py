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
RMS_WINDOW = 40
THRESHOLD = 75
COOLDOWN_SEC = 0.2
NUM_CHANNELS = 4
PLOT_HISTORY = 1500

mouse = Controller()

def on_muscle_trigger(rms):
    print(f"TRIGGER! RMS={rms:.1f}")
    threading.Thread(target=lambda: mouse.click(Button.left), daemon=True).start()

def main():
    reader = EMGReader(port=SERIAL_PORT, num_channels=NUM_CHANNELS)
    reader.start()
 
    plotter = LivePlotter(
        num_channels=NUM_CHANNELS,
        history=PLOT_HISTORY,
        y_min=0, y_max=1023,
        figsize=(12, 8),
    )
 
    print("Running... watching all 4 channels. Close the plot window to stop.")
 
    try:
        while plotter.is_open():
            samples = reader.get_latest()
            if not samples:
                time.sleep(0.001)
                continue
 
            # samples is a list of (timestamp, [ch1, ch2, ch3, ch4]) tuples
            # plotter.update() just needs the list of channel value lists
            channel_values = [vals for _, vals in samples]
            plotter.update(channel_values)
 
    except KeyboardInterrupt:
        print("[shutdown] Stopped via Ctrl+C.")
 
    except Exception as e:
        print(f"[shutdown] Exception: {type(e).__name__}: {e}")
 
    finally:
        t0 = time.time()
        print("[shutdown] Beginning cleanup...")
        reader.stop()
        print(f"[shutdown] reader.stop() done after {time.time() - t0:.2f}s")
        plotter.close()
        print(f"[shutdown] plotter.close() done after {time.time() - t0:.2f}s")
        print("Done.")
 
 
if __name__ == "__main__":
    main()