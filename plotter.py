"""
plotter.py

Handles live plotting of raw EMG values across multiple channels.
One subplot per channel, stacked vertically, all sharing the same X axis.
Designed to be updated incrementally from main.py's loop.
"""

import matplotlib.pyplot as plt
from collections import deque


class LivePlotter:
    def __init__(self, num_channels=4, history=500, y_min=0, y_max=1023,
                 figsize=(12, 8)):
        self.num_channels = num_channels
        self.buffers = [deque([0] * history, maxlen=history)
                        for _ in range(num_channels)]

        # Color palette -- one per channel
        colors = ['steelblue', 'tomato', 'seagreen', 'darkorchid']

        plt.ion()
        self.fig, self.axes = plt.subplots(
            num_channels, 1,
            figsize=figsize,
            sharex=True
        )

        # Handle edge case of a single channel (subplots returns non-list)
        if num_channels == 1:
            self.axes = [self.axes]

        self.lines = []
        for i, ax in enumerate(self.axes):
            line, = ax.plot(self.buffers[i], color=colors[i % len(colors)])
            ax.set_ylim(y_min, y_max)
            ax.set_ylabel(f"CH{i+1}")
            self.lines.append(line)

        self.axes[0].set_title("Live EMG — 4 Channels")
        self.axes[-1].set_xlabel("Samples")
        self.fig.tight_layout()
        self.fig_num = self.fig.number

    def update(self, new_samples):
        """Push a batch of new samples onto the plot.
        new_samples: list of [ch1, ch2, ch3, ch4] lists, one per timepoint.
        No-ops safely if the window has already been closed."""
        if not new_samples:
            return
        if not self.is_open():
            return

        # Transpose from list-of-channel-lists to per-channel lists
        # e.g. [[512,487,501,523], [510,489,...]] → [[512,510,...], [487,489,...], ...]
        for ch_idx in range(self.num_channels):
            ch_values = [sample[ch_idx] for sample in new_samples]
            self.buffers[ch_idx].extend(ch_values)
            self.lines[ch_idx].set_ydata(self.buffers[ch_idx])

        plt.pause(0.001)

    def is_open(self):
        """Check whether the user has closed the plot window."""
        return plt.fignum_exists(self.fig_num)

    def close(self):
        """Safe to call even if the window was already closed by the user."""
        if self.is_open():
            plt.close(self.fig)