"""The same seed plus the same action sequence must reproduce a trajectory."""

from __future__ import annotations

import numpy as np

from pandarl import ArenaConfig, ArenaEnv


def _rollout(config: ArenaConfig, seed: int, actions):
    env = ArenaEnv(config)
    obs = env.reset(seed=seed)
    states = [np.asarray(obs, dtype=np.float32)]
    positions = []
    rewards = []
    for action in actions:
        obs, reward, terminated, truncated, info = env.step(action)
        states.append(np.asarray(obs, dtype=np.float32))
        positions.append(info["position"].copy())
        rewards.append(reward)
        if terminated or truncated:
            break
    env.close()
    return np.array(states), np.array(positions), np.array(rewards)


def test_state_trajectory_is_bit_identical(base_config):
    actions = [0, 0, 1, 0, 2, 0, 0, 3, 1, 0] * 6
    s1, p1, r1 = _rollout(base_config, seed=123, actions=actions)
    s2, p2, r2 = _rollout(base_config, seed=123, actions=actions)
    assert np.array_equal(s1, s2)
    assert np.array_equal(p1, p2)
    assert np.array_equal(r1, r2)


def test_different_seed_changes_layout(base_config):
    actions = [0] * 20
    _, p1, _ = _rollout(base_config, seed=1, actions=actions)
    _, p2, _ = _rollout(base_config, seed=2, actions=actions)
    # Two different seeds should not produce the same start position.
    assert not np.array_equal(p1[0], p2[0])


def test_continuous_actions_are_deterministic():
    from pandarl.config import ACTION_CONTINUOUS

    cfg = ArenaConfig(action_mode=ACTION_CONTINUOUS, obstacle_count=3, max_steps=80, seed=4)
    actions = [np.array([1.0, 0.2], dtype=np.float32) for _ in range(60)]
    s1, p1, r1 = _rollout(cfg, seed=99, actions=actions)
    s2, p2, r2 = _rollout(cfg, seed=99, actions=actions)
    assert np.array_equal(s1, s2)
    assert np.array_equal(p1, p2)
    assert np.array_equal(r1, r2)
