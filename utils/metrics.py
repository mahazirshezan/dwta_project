# utils/metrics.py

import numpy as np


def compute_average_reward(rewards):

    return np.mean(rewards)


def compute_std_reward(rewards):

    return np.std(rewards)


def compute_success_rate(rewards):

    successes = [r for r in rewards if r > 0]

    return len(successes) / len(rewards)


def compute_convergence_episode(rewards):

    threshold = np.mean(rewards) * 0.9

    for i, r in enumerate(rewards):

        if r >= threshold:
            return i

    return len(rewards)