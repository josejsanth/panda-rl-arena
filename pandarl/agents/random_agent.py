"""A uniformly random agent over the action space."""

from __future__ import annotations

import numpy as np

from ..env.arena_env import ArenaEnv


class RandomAgent:
    """Samples actions from the environment action space."""

    def __init__(self, env: ArenaEnv, seed: int = 0):
        self.env = env
        self.rng = np.random.default_rng(seed)

    def act(self, observation):
        return self.env.action_space.sample(self.rng)

    def reset(self) -> None:
        pass
