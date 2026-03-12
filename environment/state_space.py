import numpy as np


def build_state(drones, targets):

    drone_features = []

    for d in drones:

        drone_features.extend([
            d.x,
            d.y,
            d.energy
        ])

    target_features = []

    for t in targets:

        target_features.extend([
            t.x,
            t.y,
            int(t.destroyed)
        ])

    distance_matrix = []

    for d in drones:

        for t in targets:

            dist = np.sqrt(
                (d.x - t.x) ** 2 +
                (d.y - t.y) ** 2
            )

            distance_matrix.append(dist)

    return np.array(
        drone_features +
        target_features +
        distance_matrix
    )