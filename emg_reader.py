"""
emg_reader.py

Handles all serial communication with the Arduino in a background thread.
Parses comma-separated multi-channel lines into (timestamp, [ch1, ch2, ...]) tuples.

Reading is decoupled from processing/plotting so that a slow consumer
(plotting, filtering, etc.) can never cause the serial buffer to back up.
"""

import serial
import threading
import queue
import time


class EMGReader:
    def __init__(self, port='COM3', baudrate=115200, maxlen=10000, num_channels=4):
        self.ser = serial.Serial(port, baudrate, timeout=0.1)
        self.num_channels = num_channels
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
        parses complete comma-separated lines, and pushes
        (timestamp, [ch1, ch2, ...]) tuples onto the queue."""
        while self._running:
            waiting = self.ser.in_waiting

            if waiting > 5000:
                print(f"[emg_reader] OS serial backlog detected: {waiting} bytes waiting")

            if waiting == 0:
                time.sleep(0.001)
                continue

            raw_bytes = self.ser.read(waiting)
            chunk = self._leftover + raw_bytes
            lines = chunk.split(b'\n')
            self._leftover = lines[-1]

            for l in lines[:-1]:
                try:
                    parts = l.decode(errors='ignore').strip().split(',')
                    vals = [int(p.strip()) for p in parts if p.strip()]
                    # Only accept lines with the expected number of channels
                    if len(vals) != self.num_channels:
                        continue
                except ValueError:
                    continue

                timestamp = time.time()

                if self.data_queue.full():
                    print(f"[emg_reader] Queue backlog detected: full at {self.data_queue.maxsize} items, dropping oldest")
                    try:
                        self.data_queue.get_nowait()
                    except queue.Empty:
                        pass
                self.data_queue.put_nowait((timestamp, vals))

    def get_latest(self, max_items=None):
        """Pull all currently available samples as a list of
        (timestamp, [ch1, ch2, ...]) tuples."""
        items = []
        while not self.data_queue.empty():
            items.append(self.data_queue.get_nowait())
            if max_items and len(items) >= max_items:
                break
        return items

    def stop(self):
        """Stop the reading thread and close the serial port cleanly."""
        t0 = time.time()
        self._running = False
        print(f"[emg_reader] _running set False, requesting thread join...")

        if self._thread:
            self._thread.join(timeout=1)
        print(f"[emg_reader] thread.join() done after {time.time() - t0:.2f}s, "
              f"thread alive: {self._thread.is_alive() if self._thread else 'N/A'}")

        try:
            self.ser.cancel_read()
        except Exception as e:
            print(f"[emg_reader] cancel_read() raised: {e}")

        try:
            self.ser.timeout = 0
        except Exception as e:
            print(f"[emg_reader] setting timeout=0 raised: {e}")

        self.ser.close()
        print(f"[emg_reader] ser.close() done after {time.time() - t0:.2f}s")