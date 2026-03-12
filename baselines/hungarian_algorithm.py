# baselines/hungarian_algorithm.py

import numpy as np
from scipy.optimize import linear_sum_assignment


def compute_cost_matrix(drones, targets):

    cost = np.zeros((len(drones), len(targets)))

    for i, drone in enumerate(drones):

        for j, target in enumerate(targets):

            dx = drone.x - target.x
            dy = drone.y - target.y

            distance = np.sqrt(dx*dx + dy*dy)

            cost[i, j] = distance / target.threat_level

    return cost


def run_hungarian(scenario):

    from environment.environment_utils import create_drones, create_targets

    drones = create_drones(
        scenario["num_drones"],
        scenario["map_size"]
    )

    targets = create_targets(
        scenario["num_targets"],
        scenario["map_size"]
    )

    cost_matrix = compute_cost_matrix(drones, targets)

    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    reward = 0

    for r, c in zip(row_ind, col_ind):

        target = targets[c]

        success = target.attempt_destroy()

        if success:
            reward += 100 * target.threat_level
        else:
            reward -= 10

    return reward