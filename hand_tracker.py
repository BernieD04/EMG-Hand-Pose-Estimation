"""
hand_tracker.py

Wraps MediaPipe's HandLandmarker task (the current mediapipe.tasks API --
the older mp.solutions.hands API has been removed from the package) to
produce a single-hand "clench" metric: for each of the four fingers
(thumb excluded), the 3D angle between a palm reference vector (wrist ->
middle-finger MCP) and that finger's own vector (its MCP -> fingertip),
averaged across fingers. Near 0 deg when the finger points away from the
wrist alongside the palm (open hand); grows toward ~180 deg as the
fingertip curls back over the palm toward the wrist (fist). Using x/y/z
captures both MCP and PIP flexion in one number and stays meaningful even
as the wrist rotates relative to the camera. This is a raw, uncalibrated
signal -- data_collection.py normalizes it to 0..1 per-session using an
open-hand/fist calibration.

Requires a HandLandmarker model bundle (models/hand_landmarker.task),
downloaded automatically on first use if not already present.
"""

import os
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision.drawing_utils import draw_landmarks as _draw_landmarks
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarksConnections

MODEL_PATH = "models/hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

WRIST = 0
PALM_REF = 9  # middle finger MCP -- defines the palm's "forward" direction

# (MCP, TIP) landmark indices for each non-thumb finger
_FINGER_ENDPOINTS = {
    "index": (5, 8),
    "middle": (9, 12),
    "ring": (13, 16),
    "pinky": (17, 20),
}


def _ensure_model():
    if os.path.exists(MODEL_PATH):
        return
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    print(f"Downloading hand landmark model to {MODEL_PATH}...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


def _vector_angle_deg(v1, v2):
    """Angle between two 3D vectors, in degrees."""
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    if denom < 1e-9:
        return 0.0
    cos_angle = np.clip(np.dot(v1, v2) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


def _to_vec3(point):
    return np.array([point.x, point.y, point.z])


def compute_clench(landmarks):
    """landmarks: a list of 21 NormalizedLandmark for one hand.
    Returns the mean angle (degrees) between the palm reference vector and
    each finger's MCP->tip vector, averaged over the 4 fingers: ~0 for a
    fully open hand, larger (up to ~180) for a clenched fist."""
    wrist = _to_vec3(landmarks[WRIST])
    palm_vec = _to_vec3(landmarks[PALM_REF]) - wrist

    angles = []
    for mcp_i, tip_i in _FINGER_ENDPOINTS.values():
        finger_vec = _to_vec3(landmarks[tip_i]) - _to_vec3(landmarks[mcp_i])
        angles.append(_vector_angle_deg(palm_vec, finger_vec))
    return float(np.mean(angles))


class HandTracker:
    def __init__(self, num_hands=1, detection_confidence=0.6,
                 presence_confidence=0.6, tracking_confidence=0.6):
        _ensure_model()
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=presence_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._start_time = time.time()
        self._last_timestamp_ms = -1

    def process(self, frame_bgr):
        """Returns (clench_raw_degrees, landmarks) for the first detected
        hand, or (None, None) if no hand is found."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        timestamp_ms = int((time.time() - self._start_time) * 1000)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1  # VIDEO mode requires strictly increasing timestamps
        self._last_timestamp_ms = timestamp_ms

        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        if not result.hand_landmarks:
            return None, None
        landmarks = result.hand_landmarks[0]
        return compute_clench(landmarks), landmarks

    def close(self):
        self._landmarker.close()


def draw_landmarks(frame_bgr, landmarks):
    _draw_landmarks(frame_bgr, landmarks, HandLandmarksConnections.HAND_CONNECTIONS)
