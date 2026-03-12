import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config.scenarios import SCENARIOS

from training.train_dqn import train_dqn
from training.train_madqn import train_madqn

from baselines.hungarian_algorithm import run_hungarian
from baselines.genetic_algorithm import run_genetic

from visualization.plot_learning_curves import plot_learning_curve
from visualization.plot_algorithm_comparison import plot_algorithm_comparison

from utils.metrics import (
    compute_average_reward,
    compute_std_reward,
    compute_success_rate,
    compute_convergence_episode
)

from utils.statistics import significance_test


NUM_RUNS = 10
EPISODES = 500


def run_algorithm(train_function, scenario):

    runs = []

    for run in range(NUM_RUNS):

        print(f"Run {run+1}/{NUM_RUNS}")

        rewards = train_function(
            scenario,
            num_episodes=EPISODES
        )

        runs.append(rewards)

    runs = np.array(runs)

    mean_rewards = np.mean(runs, axis=0)

    return runs, mean_rewards


def save_baseline_plot(results, scenario_name):

    plt.figure(figsize=(6,4))

    plt.bar(
        results.keys(),
        results.values()
    )

    plt.ylabel("Average Reward")

    plt.title(f"Algorithm Comparison Scenario {scenario_name}")

    plt.tight_layout()

    plt.savefig(f"results/plots/baseline_{scenario_name}.png")

    plt.close()


def run_experiments():

    os.makedirs("results/plots", exist_ok=True)
    os.makedirs("results/tables", exist_ok=True)
    os.makedirs("results/data", exist_ok=True)

    table_rows = []

    for scenario_name, scenario in SCENARIOS.items():

        print(f"\n===== Scenario {scenario_name} =====")

        # -------------------
        # DQN
        # -------------------

        dqn_runs, dqn_mean = run_algorithm(
            train_dqn,
            scenario
        )

        np.save(
            f"results/data/dqn_{scenario_name}.npy",
            dqn_runs
        )

        plot_learning_curve(
            dqn_mean,
            f"DQN Scenario {scenario_name}",
            f"results/plots/dqn_{scenario_name}.png"
        )

        # -------------------
        # MADQN
        # -------------------

        madqn_runs, madqn_mean = run_algorithm(
            train_madqn,
            scenario
        )

        np.save(
            f"results/data/madqn_{scenario_name}.npy",
            madqn_runs
        )

        plot_learning_curve(
            madqn_mean,
            f"MADQN Scenario {scenario_name}",
            f"results/plots/madqn_{scenario_name}.png"
        )

        # -------------------
        # RL Comparison Plot
        # -------------------

        plot_algorithm_comparison(
            dqn_mean,
            madqn_mean,
            f"results/plots/comparison_{scenario_name}.png"
        )

        # -------------------
        # Baselines
        # -------------------

        hungarian_reward = run_hungarian(scenario)
        genetic_reward = run_genetic(scenario)

        baseline_results = {

            "DQN": compute_average_reward(dqn_mean),
            "MADQN": compute_average_reward(madqn_mean),
            "Hungarian": hungarian_reward,
            "Genetic": genetic_reward
        }

        save_baseline_plot(
            baseline_results,
            scenario_name
        )

        # -------------------
        # Statistics
        # -------------------

        ttest = significance_test(
            dqn_runs.flatten(),
            madqn_runs.flatten()
        )

        # -------------------
        # Table row
        # -------------------

        table_rows.append({

            "Scenario": scenario_name,

            "DQN Avg Reward":
                compute_average_reward(dqn_mean),

            "DQN Std":
                compute_std_reward(dqn_mean),

            "MADQN Avg Reward":
                compute_average_reward(madqn_mean),

            "MADQN Std":
                compute_std_reward(madqn_mean),

            "DQN Success":
                compute_success_rate(dqn_mean),

            "MADQN Success":
                compute_success_rate(madqn_mean),

            "Hungarian":
                hungarian_reward,

            "Genetic":
                genetic_reward,

            "p-value":
                ttest["p_value"]
        })

    df = pd.DataFrame(table_rows)

    df.to_csv(
        "results/tables/algorithm_comparison.csv",
        index=False
    )

    print("\nExperiments complete.")
    print("Results saved in results/ folder.")