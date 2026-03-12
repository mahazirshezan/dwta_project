# visualization/plot_learning_curves.py

import matplotlib.pyplot as plt
import numpy as np


def plot_learning_curve(rewards, title, save_path):

    rewards = np.array(rewards)

    window = 10

    moving_avg = np.convolve(
        rewards,
        np.ones(window)/window,
        mode="valid"
    )

    plt.figure(figsize=(8,5))

    plt.plot(rewards, alpha=0.3, label="Raw Reward")

    plt.plot(
        range(window-1, len(rewards)),
        moving_avg,
        linewidth=2,
        label="Moving Average"
    )

    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title(title)

    plt.grid(True)
    plt.legend()

    plt.tight_layout()

    plt.savefig(save_path)

    plt.close()