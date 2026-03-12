# agents/dqn_agent.py

import random
import torch
import numpy as np

from .neural_network import QNetwork
from .replay_buffer import PrioritizedReplayBuffer


class DQNAgent:

    def __init__(self, state_dim, action_dim, lr=0.001):

        self.model = QNetwork(state_dim, action_dim)

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=lr
        )

        self.memory = PrioritizedReplayBuffer()

        self.gamma = 0.99

        self.batch_size = 64

        self.action_dim = action_dim

        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995


    def act(self, state):

        if random.random() < self.epsilon:

            return random.randrange(self.action_dim)

        state = torch.FloatTensor(state)

        with torch.no_grad():

            q_values = self.model(state)

        return torch.argmax(q_values).item()


    def store(self, state, action, reward, next_state, done):

        self.memory.add(state, action, reward, next_state, done)


    def learn(self):

        if len(self.memory) < self.batch_size:
            return

        states, actions, rewards, next_states, dones = \
            self.memory.sample(self.batch_size)

        states = torch.FloatTensor(states)
        next_states = torch.FloatTensor(next_states)

        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        dones = torch.FloatTensor(dones)

        q_values = self.model(states)

        next_q = self.model(next_states).detach()

        target = rewards + self.gamma * \
            torch.max(next_q, dim=1)[0] * (1 - dones)

        current_q = q_values.gather(
            1,
            actions.unsqueeze(1)
        ).squeeze()

        loss = torch.nn.functional.mse_loss(
            current_q,
            target
        )

        self.optimizer.zero_grad()

        loss.backward()

        self.optimizer.step()


    def decay(self):

        if self.epsilon > self.epsilon_min:

            self.epsilon *= self.epsilon_decay