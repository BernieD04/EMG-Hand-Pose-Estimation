"""
read_fs.py

Measures the Arduino's actual line rate (samples/sec) over 5 seconds.
"""

import time

import numpy as np
import serial

from config import BAUDRATE, SERIAL_PORT

MEASURE_SEC = 5


def main():
    ser = serial.Serial(SERIAL_PORT, BAUDRATE, timeout=1)
    ser.reset_input_buffer()
    timestamps = []

    print(f"Measuring actual sample rate for {MEASURE_SEC} seconds...")
    start = time.time()
    while time.time() - start < MEASURE_SEC:
        line = ser.readline()
        if line:
            timestamps.append(time.time())
    ser.close()

    if len(timestamps) < 2:
        print("Received fewer than 2 lines -- is the Arduino connected and streaming?")
        return

    actual_fs = (len(timestamps) - 1) / (timestamps[-1] - timestamps[0])
    print(f"Measured sampling rate: {actual_fs:.1f} Hz")


if __name__ == "__main__":
    main()
