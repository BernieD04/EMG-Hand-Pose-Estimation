"""
plotter.py

Handles live plotting of raw EMG values. Designed to be updated incrementally
from main.py's loop rather than owning its own loop.
"""

import matplotlib.pyplot as plt
from collections import deque


class LivePlotter:
    def __init__(self, history=500, y_min=0, y_max=1023, title="Live Raw EMG",
                 figsize=(8, 5)):
        self.buffer = deque([0] * history, maxlen=history)

        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=figsize)
        self.line, = self.ax.plot(self.buffer)
        self.ax.set_ylim(y_min, y_max)
        self.ax.set_title(title)
        self.fig_num = self.fig.number

    def update(self, new_values):
        """Push a batch of new values onto the plot. No-ops safely if the
        window has already been closed, instead of risking a hang inside
        plt.pause() on a dead figure."""
        if not new_values:
            return
        if not self.is_open():
            return
        self.buffer.extend(new_values)
        self.line.set_ydata(self.buffer)
        plt.pause(0.001)

    def is_open(self):
        """Check whether the user has closed the plot window."""
        return plt.fignum_exists(self.fig_num)

    def close(self):
        """Safe to call even if the window was already closed by the user."""
        if self.is_open():
            plt.close(self.fig)