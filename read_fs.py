import serial
import time
import numpy as np

ser = serial.Serial('COM3', 115200, timeout=1)
timestamps = []

print("Measuring actual sample rate for 5 seconds...")
start = time.time()
while time.time() - start < 5:
    line = ser.readline()
    if line:
        timestamps.append(time.time())

intervals = np.diff(timestamps)
actual_fs = 1 / np.mean(intervals)
print(f"Measured sampling rate: {actual_fs:.1f} Hz")