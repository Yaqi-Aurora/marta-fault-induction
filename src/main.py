"""Train MARTA.

    python src/main.py --config=marta_qmix --env-config=lbf with seed=0 [key=value ...]
"""

import os
import random
import sys
from collections.abc import Mapping
from copy import deepcopy

import numpy as np
import torch as th
import yaml
from sacred import Experiment, SETTINGS
from sacred.observers import FileStorageObserver
from sacred.utils import apply_backspaces_and_linefeeds

from run import run
from utils.logging import get_logger

SETTINGS["CAPTURE_MODE"] = "no"

logger = get_logger()
ex = Experiment("marta", save_git_info=False)
ex.logger = logger
ex.captured_out_filter = apply_backspaces_and_linefeeds

results_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def config_copy(config):
    if isinstance(config, dict):
        return {key: config_copy(value) for key, value in config.items()}
    if isinstance(config, list):
        return [config_copy(value) for value in config]
    return deepcopy(config)


@ex.main
def my_main(_run, _config, _log):
    config = config_copy(_config)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    th.manual_seed(config["seed"])
    config["env_args"]["seed"] = config["seed"]
    run(_run, config, _log)


def _get_config(params, arg_name, subfolder):
    for index, value in enumerate(params):
        if value.split("=")[0] == arg_name:
            config_name = value.split("=")[1]
            del params[index]
            break
    else:
        raise ValueError(f"Missing argument {arg_name}=<name>")
    path = os.path.join(os.path.dirname(__file__), "config", subfolder, f"{config_name}.yaml")
    with open(path) as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def recursive_dict_update(d, u):
    for k, v in u.items():
        if isinstance(v, Mapping):
            d[k] = recursive_dict_update(d.get(k, {}), v)
        else:
            d[k] = v
    return d


if __name__ == "__main__":
    th.set_num_threads(1)
    params = deepcopy(sys.argv)

    with open(os.path.join(os.path.dirname(__file__), "config", "default.yaml")) as f:
        config_dict = yaml.load(f, Loader=yaml.FullLoader)
    env_config = _get_config(params, "--env-config", "envs")
    alg_config = _get_config(params, "--config", "algs")
    config_dict = recursive_dict_update(config_dict, env_config)
    config_dict = recursive_dict_update(config_dict, alg_config)
    ex.add_config(config_dict)

    ex.observers.append(FileStorageObserver(os.path.join(results_path, "sacred", config_dict["name"])))
    ex.run_commandline(params)
