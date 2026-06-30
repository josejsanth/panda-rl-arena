"""Optional adapter that exposes ArenaEnv through the gymnasium API.

This module is only useful when gymnasium is installed. The core ArenaEnv
never imports it, so the project has no hard dependency on gymnasium. Import
make_gym_env only inside a try block if you want the gymnasium interface.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..config import ACTION_DISCRETE, OBS_STATE, ArenaConfig
from .arena_env import ArenaEnv

try:
    import gymnasium as gym
    from gymnasium import spaces as gym_spaces

    _HAVE_GYM = True
except ImportError:  # pragma: no cover, exercised only when gymnasium is absent
    gym = None
    gym_spaces = None
    _HAVE_GYM = False


def gymnasium_available() -> bool:
    """Return True when gymnasium can be imported."""
    return _HAVE_GYM


if _HAVE_GYM:

    class ArenaGymEnv(gym.Env):
        """A gymnasium.Env facade over the native ArenaEnv."""

        metadata = ArenaEnv.metadata

        def __init__(self, config: Optional[ArenaConfig] = None):
            super().__init__()
            self._env = ArenaEnv(config)
            cfg = self._env.config

            if cfg.action_mode == ACTION_DISCRETE:
                self.action_space = gym_spaces.Discrete(self._env.action_space.n)
            else:
                self.action_space = gym_spaces.Box(
                    low=-1.0, high=1.0, shape=(2,), dtype=np.float32
                )

            if cfg.obs_mode == OBS_STATE:
                native = self._env.observation_space
                self.observation_space = gym_spaces.Box(
                    low=native.low, high=native.high, shape=native.shape, dtype=native.dtype
                )
            else:
                self.observation_space = gym_spaces.Dict(
                    {
                        "rgb": gym_spaces.Box(
                            low=0, high=255,
                            shape=(cfg.render_height, cfg.render_width, 3), dtype=np.uint8,
                        ),
                        "depth": gym_spaces.Box(
                            low=0.0, high=1.0,
                            shape=(cfg.render_height, cfg.render_width), dtype=np.float32,
                        ),
                    }
                )

        def reset(self, *, seed: Optional[int] = None, options=None):
            obs = self._env.reset(seed=seed)
            return obs, {}

        def step(self, action):
            return self._env.step(action)

        def render(self):
            return self._env.render("rgb_array")

        def close(self):
            self._env.close()


    def make_gym_env(config: Optional[ArenaConfig] = None) -> "ArenaGymEnv":
        """Build a gymnasium environment instance."""
        return ArenaGymEnv(config)

else:

    def make_gym_env(config: Optional[ArenaConfig] = None):  # pragma: no cover
        raise RuntimeError("gymnasium is not installed")
