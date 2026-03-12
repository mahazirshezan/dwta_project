def compute_reward(drones, targets):

    reward = 0

    for d in drones:

        if not d.alive:
            continue

        for t in targets:

            if not t.alive:
                continue

            dist = d.distance_to(t)

            reward -= 0.01 * dist

            if dist < 5:
                reward += t.value
                t.destroy()

    return reward