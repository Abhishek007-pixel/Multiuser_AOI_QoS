import matplotlib.pyplot as plt
import numpy as np

def plot_training(logs):
    episodes = np.arange(len(logs["reward"]))
    plt.figure(figsize=(6,4))
    plt.plot(episodes, logs["sum_rate"], label="Sum-rate")
    plt.plot(episodes, logs["aoi"], label="Avg AoI")
    plt.xlabel("Episode"); plt.legend(); plt.grid(True)
    plt.title("Sum-rate & AoI over Training")
    plt.tight_layout(); plt.show()
