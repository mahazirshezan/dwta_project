# utils/logging_utils.py

import os
import json


def save_json(data, path):

    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w") as f:

        json.dump(data, f, indent=4)


def log_experiment(message):

    print("[Experiment]", message)