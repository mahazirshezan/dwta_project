# utils/statistics.py

import numpy as np
from scipy.stats import ttest_ind


def compute_mean_std(data):

    mean = np.mean(data)

    std = np.std(data)

    return mean, std


def significance_test(a, b):

    t, p = ttest_ind(a, b)

    return {
        "t_stat": t,
        "p_value": p
    }