"""Baseline agents used to validate the environment.

RandomAgent samples the action space. HeuristicAgent reads the compact state
observation and steers toward the target while using the raycast distances to
avoid obstacles. Neither agent learns, they exist to exercise the env and to
provide a sanity baseline for reward.
"""

from .random_agent import RandomAgent
from .heuristic_agent import HeuristicAgent

__all__ = ["RandomAgent", "HeuristicAgent"]
