# agents/replay_buffer.py

import numpy as np


class PrioritizedReplayBuffer:

    def __init__(self, capacity=10000):

        self.capacity = capacity

        self.memory = []
        self.priorities = []

        self.position = 0


    def add(self, state, action, reward, next_state, done):

        max_priority = max(self.priorities) if self.memory else 1.0

        if len(self.memory) < self.capacity:

            self.memory.append(
                (state, action, reward, next_state, done)
            )

            self.priorities.append(max_priority)

        else:

            self.memory[self.position] = (
                state, action, reward, next_state, done
            )

            self.priorities[self.position] = max_priority

        self.position = (self.position + 1) % self.capacity


    def sample(self, batch_size):

        priorities = np.array(self.priorities)

        probs = priorities / priorities.sum()

        indices = np.random.choice(
            len(self.memory),
            batch_size,
            p=probs
        )

        samples = [self.memory[i] for i in indices]

        states, actions, rewards, next_states, dones = zip(*samples)

        return (
            np.array(states),
            np.array(actions),
            np.array(rewards),
            np.array(next_states),
            np.array(dones)
        )


    def __len__(self):

        return len(self.memory)