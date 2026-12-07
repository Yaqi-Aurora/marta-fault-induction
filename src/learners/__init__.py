from .q_learner import QLearner
from .maddpg_learner import MADDPGLearner

REGISTRY = {
    "q_learner": QLearner,
    "maddpg_learner": MADDPGLearner,
}
