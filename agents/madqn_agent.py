# agents/madqn_agent.py

import random
import torch
import numpy as np

from .neural_network import QNetwork


class MADQNAgent:

    def __init__(self, state_dim, action_dim, lr=0.001):

        self.model = QNetwork(state_dim, action_dim)

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=lr
        )

        self.gamma = 0.99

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


    def learn(self, state, action, reward, next_state, done):

        state = torch.FloatTensor(state)
        next_state = torch.FloatTensor(next_state)

        q_values = self.model(state)

        with torch.no_grad():

            next_q = self.model(next_state)

        target = reward

        if not done:

            target += self.gamma * torch.max(next_q).item()

        target_vec = q_values.clone().detach()

        target_vec[action] = target

        loss = torch.nn.functional.mse_loss(
            q_values,
            target_vec
        )

        self.optimizer.zero_grad()

        loss.backward()

        self.optimizer.step()

        if self.epsilon > self.epsilon_min:

            self.epsilon *= self.epsilon_decay