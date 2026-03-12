# training/train_madqn.py

import numpy as np

from environment.dwta_env import DWTAEnv
from agents.madqn_agent import MADQNAgent


def train_madqn(scenario, num_episodes=500):

    env = DWTAEnv(scenario)

    state, _ = env.reset()

    state_dim = len(state)

    action_dim = scenario["num_targets"]

    num_agents = scenario["num_drones"]

    agents = [
        MADQNAgent(state_dim, action_dim)
        for _ in range(num_agents)
    ]

    rewards_history = []

    for episode in range(num_episodes):

        state, _ = env.reset()

        done = False

        episode_reward = 0

        while not done:

            actions = []

            for agent in agents:

                actions.append(agent.act(state))

            next_state, reward, done, _, _ = env.step(actions)

            for i, agent in enumerate(agents):

                agent.learn(
                    state,
                    actions[i],
                    reward,
                    next_state,
                    done
                )

            state = next_state

            episode_reward += reward

        rewards_history.append(episode_reward)

        if episode % 50 == 0:

            print(f"MADQN Episode {episode} Reward {episode_reward}")

    return np.array(rewards_history)