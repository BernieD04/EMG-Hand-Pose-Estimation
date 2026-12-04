"""
config.py

Hardware settings shared by every script that talks to the Arduino.
Change SERIAL_PORT to match your machine (e.g. 'COM5' on Windows,
'/dev/ttyACM0' on Linux, '/dev/cu.usbmodem1101' on macOS).
"""

SERIAL_PORT = 'COM3'
BAUDRATE = 115200
NUM_CHANNELS = 4
