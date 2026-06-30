"""Panda RL Arena, a deterministic Panda3D reinforcement learning environment.

The public surface is intentionally small. Import the config and the
environment from the top level package.
"""

from .config import (
    ArenaConfig,
    RobotConfig,
    RewardConfig,
    ACTION_DISCRETE,
    ACTION_CONTINUOUS,
    OBS_STATE,
    OBS_IMAGE,
)

__all__ = [
    "ArenaConfig",
    "RobotConfig",
    "RewardConfig",
    "ACTION_DISCRETE",
    "ACTION_CONTINUOUS",
    "OBS_STATE",
    "OBS_IMAGE",
    "ArenaEnv",
]

__version__ = "0.1.0"


def __getattr__(name):
    # Lazily import ArenaEnv so that importing the config does not pull in the
    # simulation module (and indirectly panda3d) until it is actually needed.
    if name == "ArenaEnv":
        from .env.arena_env import ArenaEnv

        return ArenaEnv
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
