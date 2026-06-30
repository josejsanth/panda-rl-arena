"""Observation format checks for the state vector and image observations."""

from __future__ import annotations

import numpy as np
import pytest

from pandarl import ArenaConfig, ArenaEnv
from pandarl.config import OBS_IMAGE, OBS_STATE

from .conftest import gl_available


def test_state_vector_shape_and_dtype():
    cfg = ArenaConfig(obs_mode=OBS_STATE, ray_count=8, obstacle_count=3, seed=1)
    env = ArenaEnv(cfg)
    obs = env.reset(seed=1)
    assert obs.dtype == np.float32
    assert obs.shape == (7 + cfg.ray_count,)
    assert env.observation_space.contains(obs)


def test_state_vector_values_are_finite():
    cfg = ArenaConfig(obs_mode=OBS_STATE, seed=3)
    env = ArenaEnv(cfg)
    obs = env.reset(seed=3)
    for _ in range(20):
        obs, _, terminated, truncated, _ = env.step(0)
        assert np.all(np.isfinite(obs))
        if terminated or truncated:
            break


def test_ray_count_changes_observation_dim():
    env4 = ArenaEnv(ArenaConfig(ray_count=4, seed=1))
    env12 = ArenaEnv(ArenaConfig(ray_count=12, seed=1))
    assert env4.reset(seed=1).shape == (11,)
    assert env12.reset(seed=1).shape == (19,)


@pytest.mark.skipif(not gl_available(), reason="no GL context available")
def test_image_observation_shapes():
    cfg = ArenaConfig(obs_mode=OBS_IMAGE, render_width=48, render_height=48, seed=1)
    env = ArenaEnv(cfg)
    obs = env.reset(seed=1)
    assert set(obs.keys()) == {"rgb", "depth"}
    assert obs["rgb"].shape == (48, 48, 3)
    assert obs["rgb"].dtype == np.uint8
    assert obs["depth"].shape == (48, 48)
    assert obs["depth"].dtype == np.float32
    env.close()


@pytest.mark.skipif(not gl_available(), reason="no GL context available")
def test_segmentation_contains_expected_classes():
    from pandarl.render.capture import SceneRenderer
    from pandarl.sim.world import CAT_OBSTACLE, CAT_TARGET

    cfg = ArenaConfig(render_width=96, render_height=96, obstacle_count=5, seed=1)
    env = ArenaEnv(cfg)
    env.reset(seed=1)
    renderer = env._ensure_renderer("rgb_array")
    seg = renderer.capture_segmentation()
    classes = set(np.unique(seg).tolist())
    # The obstacle and target categories should be visible from the camera.
    assert CAT_OBSTACLE in classes
    assert CAT_TARGET in classes
    env.close()
