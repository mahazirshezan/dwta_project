# visualization/plot_algorithm_comparison.py

import matplotlib.pyplot as plt
import numpy as np


def plot_algorithm_comparison(dqn_rewards, madqn_rewards, save_path):

    dqn_rewards = np.array(dqn_rewards)
    madqn_rewards = np.array(madqn_rewards)

    window = 10

    dqn_smooth = np.convolve(
        dqn_rewards,
        np.ones(window)/window,
        mode="valid"
    )

    madqn_smooth = np.convolve(
        madqn_rewards,
        np.ones(window)/window,
        mode="valid"
    )

    plt.figure(figsize=(8,5))

    plt.plot(
        range(window-1, len(dqn_rewards)),
        dqn_smooth,
        label="DQN"
    )

    plt.plot(
        range(window-1, len(madqn_rewards)),
        madqn_smooth,
        label="MADQN"
    )

    plt.xlabel("Episode")
    plt.ylabel("Reward")

    plt.title("DQN vs MADQN Learning Performance")

    plt.grid(True)
    plt.legend()

    plt.tight_layout()

    plt.savefig(save_path)

    plt.close()