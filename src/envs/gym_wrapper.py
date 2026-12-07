"""PyMARL interface for Level-Based Foraging, Traffic Junction and MPE SimpleTag."""

import numpy as np

from .multiagentenv import MultiAgentEnv


def _flatten(value):
    if isinstance(value, dict):
        pieces = [_flatten(value[key]) for key in sorted(value)]
        return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
    if isinstance(value, (list, tuple)):
        pieces = [_flatten(item) for item in value]
        return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
    return np.asarray(value, dtype=np.float32).reshape(-1)


def _observations(reset_or_step_obs):
    # Gymnasium's reset returns (obs, info); Gym environments return the observations only.
    if isinstance(reset_or_step_obs, tuple) and len(reset_or_step_obs) == 2 and isinstance(reset_or_step_obs[1], dict):
        reset_or_step_obs = reset_or_step_obs[0]
    return list(reset_or_step_obs)


class GymWrapper(MultiAgentEnv):
    """Wraps a multi-agent Gym/Gymnasium environment with one discrete action space per agent.

    ``time_limit`` is the episode length. The environment is seeded once, at its first reset.
    Other keyword arguments are passed to ``gym.make`` (e.g. ``n_max`` for Traffic Junction).
    """

    def __init__(self, key, time_limit, seed=0, **kwargs):
        self.key = key
        self.episode_limit = int(time_limit)
        self._seed = int(seed)
        self._seeded = False
        self._gymnasium = "Foraging" in key or key.startswith("lbforaging:")
        self._traffic_junction = "TrafficJunction" in key

        if self._gymnasium:
            import gymnasium
            import lbforaging  # noqa: F401  (registers the LBF environments)

            self.original_env = gymnasium.make(key, disable_env_checker=True, **kwargs)
        else:
            import gym

            if key.startswith("mpe:"):
                import mpe  # noqa: F401  (registers the MPE environments)
            elif key.startswith("ma_gym:"):
                import ma_gym  # noqa: F401
            self.original_env = gym.make(key, **kwargs)

        space = self.original_env.action_space
        self._action_spaces = list(space.spaces) if hasattr(space, "spaces") else list(space)

        observations = self._reset_raw()
        self.n_agents = len(observations)
        self.n_actions = max(action_space.n for action_space in self._action_spaces)
        self._obs_dim = max(len(_flatten(obs)) for obs in observations)
        self._obs = self._pad(observations)
        self._info = {}

    def _reset_raw(self):
        if self._gymnasium:
            result = self.original_env.reset(seed=None if self._seeded else self._seed)
        else:
            if not self._seeded:
                self.original_env.seed(self._seed)
            result = self.original_env.reset()
        self._seeded = True
        return _observations(result)

    def _pad(self, observations):
        padded = [np.pad(_flatten(obs), (0, self._obs_dim - len(_flatten(obs)))) for obs in observations]
        return np.asarray(padded, dtype=np.float32)

    def reset(self):
        self._steps = 0
        self._collisions = 0
        self._exited = set()
        self._obs = self._pad(self._reset_raw())
        self._info = {}
        return self._obs

    def step(self, actions):
        raw = self.original_env.unwrapped
        result = self.original_env.step([int(action) for action in actions])
        if len(result) == 5:
            observations, reward, terminated, truncated, info = result
            done = bool(np.all(terminated)) or bool(np.all(truncated))
        else:
            observations, reward, terminated, info = result
            done = bool(np.all(terminated))

        self._steps += 1
        hit_limit = self._steps >= self.episode_limit
        done = done or hit_limit
        self._obs = self._pad(_observations(observations))
        self._info = dict(info or {})
        if self._traffic_junction:
            # Episode-level collision and arrival statistics.
            self._collisions += int(self._info.get("step_collisions", 0))
            for index, position in raw.agent_pos.items():
                if position in raw._destination:
                    self._exited.add(index)
            self._info.update({
                "cars_reached_destination": len(self._exited),
                "episode_collisions": self._collisions,
                "episode_collision_occurred": self._collisions > 0,
            })
        if hit_limit:
            self._info["episode_limit"] = True
        return float(np.asarray(reward, dtype=np.float32).sum()), done, self._info

    def get_obs(self):
        return self._obs.copy()

    def get_obs_agent(self, agent_id):
        return self._obs[agent_id].copy()

    def get_obs_size(self):
        return self._obs_dim

    def get_state(self):
        return self._obs.reshape(-1).copy()

    def get_state_size(self):
        return self.n_agents * self._obs_dim

    def get_avail_actions(self):
        return [self.get_avail_agent_actions(i) for i in range(self.n_agents)]

    def get_avail_agent_actions(self, agent_id):
        available = np.zeros(self.n_actions, dtype=np.int32)
        available[: self._action_spaces[agent_id].n] = 1
        return available

    def get_total_actions(self):
        return self.n_actions

    def render(self):
        return self.original_env.render()

    def close(self):
        return self.original_env.close()

    def seed(self):
        return self._seed

    def save_replay(self):
        pass

    def get_stats(self):
        return dict(self._info)
