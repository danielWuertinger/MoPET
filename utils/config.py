from copy import deepcopy

import torch.cuda
from hydra import initialize, compose
from omegaconf import DictConfig, OmegaConf
import json
cfg = {}
import sys


def load_config(
    config_path: str = "../configs",
    config_name: str = "config",
    overrides: list[str] | None = None,
):
    """
    Load the Hydra configuration and store it globally in config.cfg.
    """
    if len(sys.argv[1:]) > 0:
        if overrides is None:
            overrides = []
        overrides.extend(sys.argv[1:])

    # Initialize and compose Hydra config
    with initialize(config_path=config_path, version_base=None):
        dict_cfg = compose(config_name=config_name, overrides=overrides)

    dict_c = OmegaConf.to_container(dict_cfg)
    if not "seed" in dict_c:
        dict_c["seed"] = torch.randint(0,2**31-1, (1,), dtype=torch.int64)

    if not "device" in dict_c:
        dict_c["device"] = "cuda" if torch.cuda.is_available() else "cpu"


    cfg.clear()
    cfg.update(dict_c)

def merge_dicts(dict_a: dict, dict_b: dict):

    for key, value in dict_b.items():

        if key in dict_a and isinstance(dict_a[key], dict) and isinstance(value, dict):
            merge_dicts(dict_a[key], value)
        else:
            dict_a[key] = value

    return dict_a


def merge_config(update_dict: dict):

    updated = merge_dicts(deepcopy(cfg), update_dict)
    cfg.clear()
    cfg.update(updated)

def get_cfg_string():
    return json.dumps(cfg, indent=4)

def print_cfg():
    print(get_cfg_string())