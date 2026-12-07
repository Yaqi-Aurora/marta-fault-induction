"""Episode runner for MARTA.

Training: at every step the Switcher decides whether an agent malfunctions and
which one. The malfunctioning agent's action is replaced by the Adversary's
action (``fault_policy: worst_case``) or by a uniformly random action
(``fault_policy: uniform``); the other agents follow their own policies.

Evaluation: at every step a malfunction occurs with probability
``fault_probability``. The faulty agent is ``fixed_agent_index`` when
``fix_fault_agent`` is True and is otherwise sampled uniformly from the
eligible agents.
"""

from functools import partial
from numbers import Number
import os

import numpy as np

from components.episode_buffer import EpisodeBatch
from envs import REGISTRY as env_REGISTRY
from learners.switcher import Switcher, SwitcherBuffer


class MARTARunner:
    def __init__(self, args, logger):
        self.args = args
        self.logger = logger
        self.batch_size = args.batch_size_run
        assert self.batch_size == 1, "MARTARunner runs a single environment"

        self.env = env_REGISTRY[args.env](**args.env_args)
        self.episode_limit = self.env.episode_limit
        self.t = 0
        self.t_env = 0

        if args.fault_policy not in {"worst_case", "uniform"}:
            raise ValueError("fault_policy must be 'worst_case' or 'uniform'")
        self.uses_learned_adversary = args.fault_policy == "worst_case"
        self.fault_probability = float(args.fault_probability)
        self.switch_cost = float(args.switch_cost)
        self.termination_probability = float(args.fault_termination_probability)
        if not 0.0 < self.termination_probability <= 1.0:
            raise ValueError("fault_termination_probability must lie in (0, 1]")

        self.targets = self._eligible_targets(args.fault_targets)
        self.fixed_agent = args.fixed_agent_index if args.fix_fault_agent else None
        if self.fixed_agent is not None and self.fixed_agent not in self.targets:
            raise ValueError("fixed_agent_index must be an agent that can fail")

        self.rng = np.random.default_rng(args.seed)
        self._setup_switcher()

        self.train_returns = []
        self.test_returns = []
        self.train_fault_rates = []
        self.test_fault_rates = []
        self.train_stats = {}
        self.test_stats = {}
        self.log_train_stats_t = -1000000

    def _eligible_targets(self, fault_targets):
        """Agents that can malfunction: all of them, or the pursuers in MPE SimpleTag."""
        if fault_targets == "all":
            return tuple(range(self.env.n_agents))
        if fault_targets == "pursuers":
            agents = self.env.original_env.unwrapped.agents
            return tuple(i for i, agent in enumerate(agents) if agent.adversary)
        raise ValueError("fault_targets must be 'all' or 'pursuers'")

    def _setup_switcher(self):
        self.env.reset()
        state_dim = self.env.get_state().shape[0]
        n_actions = 2 if self.fixed_agent is not None else len(self.targets) + 1
        cfg = self.args.switcher
        self.switcher = Switcher(
            state_dim=state_dim,
            action_dim=n_actions,
            hidden_dim=cfg["hidden_dim"],
            actor_lr=cfg["actor_lr"],
            critic_lr=cfg["critic_lr"],
            alpha_lr=cfg["alpha_lr"],
            target_entropy=cfg["target_entropy"],
            tau=cfg["tau"],
            gamma=cfg["gamma"],
            device=self.args.device,
        )
        self.switcher_buffer = SwitcherBuffer(cfg["buffer_size"])

    def setup(self, scheme, groups, preprocess, mac):
        self.new_batch = partial(EpisodeBatch, scheme, groups, self.batch_size, self.episode_limit + 1,
                                 preprocess=preprocess, device=self.args.device)
        self.mac = mac["mac"]
        self.adv_mac = mac["mac_adv"]

    def get_env_info(self):
        return self.env.get_env_info()

    def save_replay(self):
        self.env.save_replay()

    def close_env(self):
        self.env.close()

    def save_models(self, path):
        self.switcher.save_models(path)

    def load_models(self, path):
        if os.path.isfile(os.path.join(path, "switcher.th")):
            self.switcher.load_models(path)

    def reset(self):
        self.batch = self.new_batch()
        self.adv_batch = self.new_batch()
        self.env.reset()
        self.t = 0
        self.n_faults = 0
        self.active_fault = None

    # --- Faults -------------------------------------------------------------

    def _decode(self, switcher_action):
        """Switcher action -> faulty agent (None: no fault)."""
        if switcher_action == 0:
            return None
        return self.fixed_agent if self.fixed_agent is not None else self.targets[switcher_action - 1]

    def _encode(self, agent):
        if agent is None:
            return 0
        return 1 if self.fixed_agent is not None else self.targets.index(agent) + 1

    def _training_fault(self, switcher_action):
        """Return (faulty agent, executed Switcher action).

        An induced fault persists until it ends, which happens with probability
        ``fault_termination_probability`` at each step. With probability 1 the
        Switcher decides afresh at every step.
        """
        if self.termination_probability < 1.0:
            terminated = self.rng.random() < self.termination_probability
            if self.active_fault is not None and not terminated:
                return self.active_fault, self._encode(self.active_fault)
        return self._decode(switcher_action), switcher_action

    def _test_fault(self):
        if float(self.rng.random()) >= self.fault_probability:
            return None
        if self.fixed_agent is not None:
            return self.fixed_agent
        return self.targets[int(self.rng.integers(low=0, high=len(self.targets)))]

    def _fault_action(self, agent, avail_actions, adversarial_actions):
        if self.uses_learned_adversary:
            return int(adversarial_actions[0, agent].item())
        valid = np.flatnonzero(np.asarray(avail_actions[agent]) > 0)
        return int(self.rng.choice(valid)) if valid.size else 0

    def _train_switcher(self):
        cfg = self.args.switcher
        step = self.t_env + self.t + 1
        if step % int(cfg["train_interval"]) != 0 or self.switcher_buffer.size() < int(cfg["batch_size"]):
            return
        self.switcher.update(*self.switcher_buffer.sample(int(cfg["batch_size"])))

    # --- Episodes -----------------------------------------------------------

    def run(self, test_mode=False):
        self.reset()
        terminated = False
        episode_return = 0
        self.mac.init_hidden(batch_size=self.batch_size)
        if self.uses_learned_adversary:
            self.adv_mac.init_hidden(batch_size=self.batch_size)

        while not terminated:
            state = self.env.get_state()
            avail_actions = self.env.get_avail_actions()
            pre_transition_data = {
                "state": [state],
                "avail_actions": [avail_actions],
                "obs": [self.env.get_obs()],
            }
            self.batch.update(pre_transition_data, ts=self.t)
            self.adv_batch.update(pre_transition_data, ts=self.t)

            actions = self.mac.select_actions(
                self.batch, t_ep=self.t, t_env=self.t_env, test_mode=test_mode
            ).to(self.args.device).clone()
            # The Adversary acts at every step so that its recurrent state stays current.
            adversarial_actions = None
            if self.uses_learned_adversary:
                adversarial_actions = self.adv_mac.select_actions(
                    self.adv_batch, t_ep=self.t, t_env=self.t_env, test_mode=test_mode
                ).to(self.args.device)

            if test_mode:
                fault = self._test_fault()
            else:
                fault, switcher_action = self._training_fault(self.switcher.take_action(state))
                self.active_fault = fault
            if fault is not None:
                self.n_faults += 1
                actions[0, fault] = self._fault_action(fault, avail_actions, adversarial_actions)

            reward, terminated, env_info = self.env.step(actions[0])
            next_state = self.env.get_state()
            # Bootstrap through time-limit ends when bootstrap_time_limit is set.
            true_terminated = terminated != (self.args.bootstrap_time_limit and env_info.get("episode_limit", False))
            self.batch.update({"actions": actions, "reward": [(reward,)], "terminated": [(true_terminated,)]}, ts=self.t)
            self.adv_batch.update({"actions": actions, "reward": [(-reward,)], "terminated": [(true_terminated,)]}, ts=self.t)

            if not test_mode:
                switcher_reward = -float(reward) - self.switch_cost * float(fault is not None)
                self.switcher_buffer.add(state, switcher_action, switcher_reward, next_state, terminated)
                self._train_switcher()

            episode_return += reward
            self.t += 1

        last_data = {
            "state": [self.env.get_state()],
            "avail_actions": [self.env.get_avail_actions()],
            "obs": [self.env.get_obs()],
        }
        self.batch.update(last_data, ts=self.t)
        self.adv_batch.update(last_data, ts=self.t)

        if not test_mode:
            self.t_env += self.t
        self._log(episode_return, env_info, test_mode)
        return self.batch, self.adv_batch

    def _log(self, episode_return, env_info, test_mode):
        stats = self.test_stats if test_mode else self.train_stats
        returns = self.test_returns if test_mode else self.train_returns
        fault_rates = self.test_fault_rates if test_mode else self.train_fault_rates
        prefix = "test_" if test_mode else ""

        for key, value in env_info.items():
            if isinstance(value, Number):
                stats[key] = stats.get(key, 0) + value
        stats["n_episodes"] = stats.get("n_episodes", 0) + 1
        stats["ep_length"] = stats.get("ep_length", 0) + self.t
        returns.append(episode_return)
        fault_rates.append(self.n_faults / max(self.t, 1))

        if test_mode:
            if len(returns) < self.args.test_nepisode:
                return
        elif self.t_env - self.log_train_stats_t < self.args.runner_log_interval:
            return

        self.logger.log_stat(prefix + "return_mean", np.mean(returns), self.t_env)
        self.logger.log_stat(prefix + "return_std", np.std(returns), self.t_env)
        self.logger.log_stat(prefix + "fault_rate_mean", np.mean(fault_rates), self.t_env)
        for key, value in stats.items():
            if key != "n_episodes":
                self.logger.log_stat(prefix + key + "_mean", value / stats["n_episodes"], self.t_env)
        returns.clear()
        fault_rates.clear()
        stats.clear()

        if not test_mode:
            if hasattr(self.mac.action_selector, "epsilon"):
                self.logger.log_stat("epsilon", self.mac.action_selector.epsilon, self.t_env)
            self.log_train_stats_t = self.t_env
