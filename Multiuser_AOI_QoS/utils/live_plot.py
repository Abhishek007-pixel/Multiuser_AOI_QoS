# utils/live_plot.py

import matplotlib.pyplot as plt

class LivePlotter:
    """Simple live line plot for training curves."""

    def __init__(self, title: str, ylabel: str):
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(6, 3))
        self.line, = self.ax.plot([], [], lw=1.0, label=ylabel)
        self.ax.set_title(title)
        self.ax.set_xlabel("Episode")
        self.ax.set_ylabel(ylabel)
        self.ax.grid(True)
        self.ax.legend(loc="best")
        self.x_data = []
        self.y_data = []

    def update(self, x, y):
        self.x_data.append(x)
        self.y_data.append(y)
        self.line.set_data(self.x_data, self.y_data)
        self.ax.relim()
        self.ax.autoscale_view()
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        plt.pause(0.001)

    def close(self):
        # --- FIX: FORCE CLOSE THE WINDOW ---
        # This destroys the window so your computer doesn't run out of memory.
        plt.close(self.fig)
        plt.ioff()