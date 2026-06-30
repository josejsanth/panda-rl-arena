"""Shared test fixtures and a graphics context probe.

The logic tests run anywhere. The rendering tests need a Panda3D graphics
context, which may be missing on a headless continuous integration box. The
gl_available helper attempts to build an offscreen renderer once and caches
the result so rendering tests can skip cleanly when no GL is present.
"""

from __future__ import annotations

import numpy as np
import pytest

from pandarl import ArenaConfig
from pandarl.sim.world import ArenaWorld

_GL_AVAILABLE = None


def gl_available() -> bool:
    """Return True when an offscreen Panda3D buffer can be created."""
    global _GL_AVAILABLE
    if _GL_AVAILABLE is None:
        try:
            cfg = ArenaConfig(render_width=32, render_height=32)
            world = ArenaWorld(cfg)
            world.generate_layout(np.random.default_rng(0))
            from pandarl.render.capture import SceneRenderer

            renderer = SceneRenderer(world, cfg, offscreen=True)
            renderer.capture_rgb()
            renderer.close()
            _GL_AVAILABLE = True
        except Exception:
            _GL_AVAILABLE = False
    return _GL_AVAILABLE


@pytest.fixture
def base_config() -> ArenaConfig:
    """A small deterministic config used across the logic tests."""
    return ArenaConfig(
        arena_size=16.0,
        obstacle_count=4,
        max_steps=120,
        max_collisions=5,
        seed=7,
    ).validate()


requires_gl = pytest.mark.skipif(not gl_available(), reason="no GL context available")
