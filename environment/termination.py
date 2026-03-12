# environment/termination.py

def check_termination(drones, targets, step_count, max_steps):

    all_targets_destroyed = all(t.destroyed for t in targets)

    drones_unavailable = all(not d.active for d in drones)

    time_limit = step_count >= max_steps

    return (
        all_targets_destroyed or
        drones_unavailable or
        time_limit
    )