# training/train_dqn.py

import numpy as np

from environment.dwta_env import DWTAEnv
from agents.dqn_agent import DQNAgent


def train_dqn(scenario, num_episodes=500):

    env = DWTAEnv(scenario)

    state, _ = env.reset()

    state_dim = len(state)

    action_dim = scenario["num_targets"]

    agent = DQNAgent(state_dim, action_dim)

    rewards_history = []

    for episode in range(num_episodes):

        state, _ = env.reset()

        done = False

        episode_reward = 0

        while not done:

            action = agent.act(state)

            next_state, reward, done, _, _ = env.step([action] * scenario["num_drones"])

            agent.store(state, action, reward, next_state, done)

            agent.learn()

            state = next_state

            episode_reward += reward

        agent.decay()

        rewards_history.append(episode_reward)

        if episode % 50 == 0:

            print(f"DQN Episode {episode} Reward {episode_reward}")

    return np.array(rewards_history)