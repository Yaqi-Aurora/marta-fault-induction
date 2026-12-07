"""Action selection for the supported QMIX and VDN backbones."""

import torch as th
from torch.distributions import Categorical

from .epsilon_schedules import DecayThenFlatSchedule


class EpsilonGreedyActionSelector:
    def __init__(self, args):
        self.args = args
        self.schedule = DecayThenFlatSchedule(
            args.epsilon_start,
            args.epsilon_finish,
            args.epsilon_anneal_time,
            decay="linear",
        )
        self.epsilon = self.schedule.eval(0)

    def select_action(self, agent_inputs, avail_actions, t_env, test_mode=False):
        self.epsilon = (
            self.args.evaluation_epsilon
            if test_mode
            else self.schedule.eval(t_env)
        )
        masked_q_values = agent_inputs.clone()
        masked_q_values[avail_actions == 0] = -float("inf")

        random_numbers = th.rand_like(agent_inputs[:, :, 0])
        pick_random = (random_numbers < self.epsilon).long()
        random_actions = Categorical(avail_actions.float()).sample().long()
        greedy_actions = masked_q_values.max(dim=2)[1]
        return pick_random * random_actions + (1 - pick_random) * greedy_actions


REGISTRY = {"epsilon_greedy": EpsilonGreedyActionSelector}
