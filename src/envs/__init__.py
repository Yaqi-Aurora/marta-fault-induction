import os
import sys
from functools import partial

from .gym_wrapper import GymWrapper
from .multiagentenv import MultiAgentEnv


def env_fn(env, **kwargs) -> MultiAgentEnv:
    return env(**kwargs)


REGISTRY = {"gymma": partial(env_fn, env=GymWrapper)}

# SMAC is optional: it is needed when using StarCraft II environments.
try:
    from smac.env import StarCraft2Env

    REGISTRY["sc2"] = partial(env_fn, env=StarCraft2Env)
except ImportError:
    pass

if sys.platform == "linux":
    os.environ.setdefault("SC2PATH", os.path.join(os.getcwd(), "3rdparty", "StarCraftII"))
