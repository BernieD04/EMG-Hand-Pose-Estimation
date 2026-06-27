"""
emg_reader.py

Handles all serial communication with the Arduino in a background thread.
Reading is decoupled from processing/plotting so that a slow consumer
(plotting, filtering, etc.) can never cause the serial buffer to back up.
"""

import serial
import threading
import queue
import time


class EMGReader:
    def __init__(self, port='COM3', baudrate=115200, maxlen=10000):
        self.ser = serial.Serial(port, baudrate, timeout=0.1)
        self.data_queue = queue.Queue(maxsize=maxlen)
        self._running = False
        self._thread = None
        self._leftover = b""

    def start(self):
        """Start the background reading thread."""
        self._running = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def _read_loop(self):
        """Runs continuously in its own thread. Reads all available bytes,
        parses complete lines, and pushes (timestamp, value) tuples onto
        the queue. Never blocks waiting on a consumer."""
        while self._running:
            waiting = self.ser.in_waiting
            if waiting == 0:
                time.sleep(0.001)
                continue

            # Detection only -- does not change behavior. If this fires
            # often, the OS-level serial buffer is backing up (the reading
            # thread itself is falling behind, which shouldn't normally happen).
            if waiting > 5000:
                print(f"[emg_reader] OS serial backlog detected: {waiting} bytes waiting")

            raw_bytes = self.ser.read(waiting)
            chunk = self._leftover + raw_bytes
            lines = chunk.split(b'\n')
            self._leftover = lines[-1]

            for l in lines[:-1]:
                try:
                    val = int(l.decode(errors='ignore').strip())
                except ValueError:
                    continue

                timestamp = time.time()

                # Never let the queue grow unbounded — drop oldest if full
                if self.data_queue.full():
                    print(f"[emg_reader] Queue backlog detected: full at {self.data_queue.maxsize} items, dropping oldest")
                    try:
                        self.data_queue.get_nowait()
                    except queue.Empty:
                        pass
                self.data_queue.put_nowait((timestamp, val))

    def get_latest(self, max_items=None):
        """Pull all currently available samples as a list of (timestamp, value).
        Call this from any consumer whenever it's ready to process new data."""
        items = []
        while not self.data_queue.empty():
            items.append(self.data_queue.get_nowait())
            if max_items and len(items) >= max_items:
                break
        return items

    def stop(self):
        """Stop the reading thread and close the serial port cleanly."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=1)
        self.ser.close()