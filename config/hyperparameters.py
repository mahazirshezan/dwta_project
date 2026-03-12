# config/hyperparameters.py

HYPERPARAMETERS = {

    "learning_rate": 0.001,

    "gamma": 0.99,

    "epsilon_start": 1.0,
    "epsilon_min": 0.05,
    "epsilon_decay": 0.995,

    "batch_size": 64,

    "replay_buffer_size": 10000,

    "training_episodes": 500,

    "max_steps": 50
}