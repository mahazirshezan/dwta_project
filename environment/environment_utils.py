# environment/environment_utils.py

import numpy as np

from .drone import Drone
from .target import Target


def create_drones(num_drones, map_size):

    drones = []

    for i in range(num_drones):

        x = np.random.uniform(0, map_size)
        y = np.random.uniform(0, map_size)

        drones.append(
            Drone(i, x, y)
        )

    return drones


def create_targets(num_targets, map_size):

    targets = []

    for i in range(num_targets):

        x = np.random.uniform(0, map_size)
        y = np.random.uniform(0, map_size)

        targets.append(
            Target(i, x, y)
        )

    return targets