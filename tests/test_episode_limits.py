"""Episode termination on target reach, collision budget, and step limit."""

from __future__ import annotations

import numpy as np

from pandarl import ArenaConfig, ArenaEnv
from pandarl.env.arena_env import ACTION_FORWARD, ACTION_STOP
from pandarl.sim.kinematics import heading_to_forward


def test_terminates_on_reaching_target():
    # With no obstacles the robot starts facing the target, so driving forward
    # eventually enters the target zone and terminates.
    cfg = ArenaConfig(obstacle_count=0, max_steps=400, seed=2)
    env = ArenaEnv(cfg)
    env.reset(seed=2)
    terminated = False
    info = {}
    for _ in range(cfg.max_steps):
        _, _, terminated, truncated, info = env.step(ACTION_FORWARD)
        if terminated or truncated:
            break
    assert terminated
    assert info["reached"] is True


def test_truncates_at_max_steps():
    # Stopping every step never reaches the target and never collides, so the
    # episode must hit the step limit and truncate rather than terminate.
    cfg = ArenaConfig(obstacle_count=0, max_steps=15, seed=2)
    env = ArenaEnv(cfg)
    env.reset(seed=2)
    terminated = truncated = False
    info = {}
    for _ in range(cfg.max_steps):
        _, _, terminated, truncated, info = env.step(ACTION_STOP)
    assert truncated
    assert not terminated
    assert info["steps"] == cfg.max_steps


def test_terminates_after_collision_budget():
    # Inject a single obstacle directly ahead of the robot and drive into it.
    # Each step in contact counts one collision, so the episode ends once the
    # collision budget is exhausted.
    budget = 3
    cfg = ArenaConfig(obstacle_count=0, max_steps=200, max_collisions=budget, seed=2)
    env = ArenaEnv(cfg)
    env.reset(seed=2)

    forward = heading_to_forward(env._heading)
    center = env._position.copy()
    center[:2] = env._position[:2] + forward[:2] * 1.2
    center[2] = 0.0
    env.world.obstacles = [(center, 0.6)]
    env.world._build_dynamic_colliders()

    terminated = False
    info = {}
    for _ in range(50):
        _, _, terminated, truncated, info = env.step(ACTION_FORWARD)
        if terminated or truncated:
            break
    assert terminated
    assert info["collisions"] >= budget
    assert info["reached"] is False
