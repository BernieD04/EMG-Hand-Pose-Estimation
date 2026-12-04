"""
data_collection.py

Collects EMG data for a supervised regression task: predicting hand clench
(0.0 = fully open, 1.0 = fully clenched fist) from EMG.

Ground truth comes from webcam-based hand tracking (MediaPipe Hands, via
hand_tracker.py): a clench metric is computed each frame from finger joint
angles, calibrated to your own hand at the start of the session (hold open,
then hold a fist), and logged alongside every EMG sample as that sample's
label.

Recording is continuous and freeform -- there's no scripted timing. Move
your hand naturally (varying speed and range) while both streams run; stop
with 'q' in the camera window or Ctrl+C.

Output: data/session.csv (overwritten on every run) with columns
timestamp, ch1..chN, target_curl, tracked.
"""

import csv
import os
import time

import cv2
import numpy as np

from config import NUM_CHANNELS, SERIAL_PORT
from emg_reader import EMGReader
from hand_tracker import HandTracker, draw_landmarks

# --- Config ---
OUTPUT_CSV = "data/session.csv"
CAMERA_INDEX = 0

CALIB_SEC = 3.0  # duration to hold each calibration pose

WINDOW_NAME = "Hand Clench Data Collection"
BAR_LEN = 30


def countdown_capture(cap, tracker, label, duration_sec):
    """Show the webcam feed for `duration_sec`, prompting the user to hold
    `label`, and return the collected raw clench readings."""
    readings = []
    start = time.time()
    while time.time() - start < duration_sec:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        clench_raw, landmarks = tracker.process(frame)
        if clench_raw is not None:
            readings.append(clench_raw)
            draw_landmarks(frame, landmarks)

        remaining = duration_sec - (time.time() - start)
        cv2.putText(frame, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 255, 255), 2)
        cv2.putText(frame, f"{remaining:.1f}s", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.imshow(WINDOW_NAME, frame)
        cv2.waitKey(1)

    return readings


def calibrate(cap, tracker):
    """Hold hand open, then a fist, to learn this session's clench range."""
    print("Calibration: hold your hand fully OPEN...")
    open_readings = countdown_capture(cap, tracker, "HOLD HAND OPEN", CALIB_SEC)

    print("Calibration: now make a full FIST...")
    closed_readings = countdown_capture(cap, tracker, "MAKE A FIST", CALIB_SEC)

    if not open_readings or not closed_readings:
        raise RuntimeError("No hand detected during calibration -- check camera/lighting.")

    clench_open = float(np.percentile(open_readings, 10))
    clench_closed = float(np.percentile(closed_readings, 90))

    if clench_closed - clench_open < 5.0:
        raise RuntimeError(
            f"Calibration range too small (open={clench_open:.1f}, "
            f"closed={clench_closed:.1f}). Try again with a clearer open/fist contrast."
        )

    print(f"Calibrated: open={clench_open:.1f} deg, closed={clench_closed:.1f} deg")
    return clench_open, clench_closed


def normalize(clench_raw, clench_open, clench_closed):
    curl = (clench_raw - clench_open) / (clench_closed - clench_open)
    return min(max(curl, 0.0), 1.0)


def run_session(cap, tracker, reader, writer, clench_open, clench_closed):
    print("Recording... move your hand naturally. Press 'q' in the camera "
          "window (or Ctrl+C) to stop.")

    reader.get_latest()  # flush backlog accumulated during calibration

    latest_curl = 0.0
    tracked = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        clench_raw, landmarks = tracker.process(frame)

        if clench_raw is not None:
            latest_curl = normalize(clench_raw, clench_open, clench_closed)
            tracked = 1
            draw_landmarks(frame, landmarks)
        else:
            tracked = 0

        for ts, vals in reader.get_latest():
            writer.writerow([ts, *vals, f"{latest_curl:.4f}", tracked])

        filled = int(latest_curl * BAR_LEN)
        bar = "#" * filled + "-" * (BAR_LEN - filled)
        status = "" if tracked else " [NO HAND]"
        cv2.putText(frame, f"[{bar}] {latest_curl * 100:5.1f}%{status}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow(WINDOW_NAME, frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


def open_camera(index):
    """Try each backend OpenCV supports on Windows in turn, since a given
    webcam driver often only cooperates with one of them."""
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            return cap
        cap.release()
    return None


def main():
    os.makedirs("data", exist_ok=True)

    cap = open_camera(CAMERA_INDEX)
    if cap is None:
        raise RuntimeError(
            f"Could not open camera index {CAMERA_INDEX} with any backend. Check: "
            "(1) no other app (Teams/Zoom/Camera app/browser tab) currently has the "
            "webcam open, (2) Windows Settings > Privacy & security > Camera > "
            "'Let desktop apps access your camera' is ON, (3) if your device has "
            "multiple cameras (e.g. RGB + IR for Windows Hello), try CAMERA_INDEX = 1."
        )

    tracker = HandTracker()
    reader = EMGReader(port=SERIAL_PORT, num_channels=NUM_CHANNELS)
    reader.start()

    header = (["timestamp"] + [f"ch{i + 1}" for i in range(NUM_CHANNELS)]
              + ["target_curl", "tracked"])

    try:
        clench_open, clench_closed = calibrate(cap, tracker)
        with open(OUTPUT_CSV, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            run_session(cap, tracker, reader, writer, clench_open, clench_closed)
    except KeyboardInterrupt:
        print("\n[shutdown] Stopped via Ctrl+C.")
    finally:
        reader.stop()
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()
        print(f"Saved data to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
