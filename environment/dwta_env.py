# environment/dwta_env.py

import gymnasium as gym
import numpy as np

from .state_space import build_state
from .reward_function import compute_reward
from .termination import check_termination
from .environment_utils import create_drones, create_targets


class DWTAEnv(gym.Env):

    def __init__(self, scenario):

        super(DWTAEnv, self).__init__()

        self.num_drones = scenario["num_drones"]
        self.num_targets = scenario["num_targets"]
        self.map_size = scenario["map_size"]
        self.max_steps = scenario["max_steps"]

        self.step_count = 0

        self.reset()


    def reset(self, seed=None, options=None):

        self.step_count = 0

        self.drones = create_drones(
            self.num_drones,
            self.map_size
        )

        self.targets = create_targets(
            self.num_targets,
            self.map_size
        )

        state = build_state(self.drones, self.targets)

        return state, {}


    def step(self, actions):

        reward = 0

        for drone, action in zip(self.drones, actions):

            if not drone.alive:
                continue

            target = self.targets[action]

            drone.move_towards(target)

            dist = drone.distance_to(target)

            if dist < 1.0:

                success = target.attempt_destroy()

                if success:

                    reward += 100 * target.threat_level

                else:

                    reward -= 5

        self.step_count += 1

        reward += compute_reward(
            self.drones,
            self.targets
        )

        done = check_termination(
            self.drones,
            self.targets,
            self.step_count,
            self.max_steps
        )

        state = build_state(
            self.drones,
            self.targets
        )

        return state, reward, done, False, {}