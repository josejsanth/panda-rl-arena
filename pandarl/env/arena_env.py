"""ArenaEnv, a deterministic Gymnasium style environment.

The environment wraps the simulation core (world, kinematics, raycasts) and
exposes reset, step, render, and close. Determinism is guaranteed three ways:
a seeded numpy Generator drives every random choice, the world advances with
a fixed dt that is never read from a wall clock, and no hidden state survives
across resets. Given the same seed and the same action sequence the
trajectory is bit for bit identical.

The compact state observation needs no graphics context. The image
observation needs a Panda3D graphics buffer and is created lazily, so a
machine with no GL can still run the full logic path.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..config import (
    ACTION_CONTINUOUS,
    ACTION_DISCRETE,
    OBS_IMAGE,
    OBS_STATE,
    ArenaConfig,
)
from ..sim.kinematics import clamp_to_arena, heading_to_forward, integrate_pose, wrap_heading
from ..sim.raycast import cast_rays
from ..sim.world import ArenaWorld
from .spaces import Box, Discrete

# Discrete action ids.
ACTION_FORWARD = 0
ACTION_TURN_LEFT = 1
ACTION_TURN_RIGHT = 2
ACTION_STOP = 3
DISCRETE_ACTION_COUNT = 4


class ArenaEnv:
    """Navigate a spherical robot to a target while avoiding obstacles."""

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(self, config: Optional[ArenaConfig] = None):
        self.config = (config or ArenaConfig()).validate()
        self.world = ArenaWorld(self.config)

        # Episode state.
        self._rng = np.random.default_rng(self.config.seed)
        self._position = np.zeros(3, dtype=np.float64)
        self._heading = 0.0
        self._steps = 0
        self._collisions = 0
        self._prev_distance = 0.0
        self._reached = False
        self._last_rays = np.zeros(self.config.ray_count, dtype=np.float64)

        # Lazily created renderer for image observations and render().
        self._renderer = None

        self.action_space = self._build_action_space()
        self.observation_space = self._build_observation_space()

    # Space construction.

    def _build_action_space(self):
        if self.config.action_mode == ACTION_DISCRETE:
            return Discrete(DISCRETE_ACTION_COUNT)
        # Continuous: [linear in -1..1, angular in -1..1].
        return Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

    def _build_observation_space(self):
        cfg = self.config
        if cfg.obs_mode == OBS_STATE:
            dim = 7 + cfg.ray_count
            return Box(low=-1.0, high=1.0, shape=(dim,), dtype=np.float32)
        # Image observation is a dict of rgb and depth.
        return {
            "rgb": Box(low=0, high=255, shape=(cfg.render_height, cfg.render_width, 3), dtype=np.uint8),
            "depth": Box(low=0.0, high=1.0, shape=(cfg.render_height, cfg.render_width), dtype=np.float32),
        }

    # Core API.

    def reset(self, seed: Optional[int] = None) -> Any:
        """Reset the episode and return the first observation.

        Passing a seed reseeds the generator so the resulting layout and
        trajectory are reproducible. With no seed the configured seed is used,
        which still yields a deterministic episode.
        """
        if seed is None:
            seed = self.config.seed
        self._rng = np.random.default_rng(seed)

        self.world.generate_layout(self._rng)
        self._position = self.world.robot_start.astype(np.float64).copy()
        # Face roughly toward the target at the start for a sensible baseline.
        to_target = self.world.target_center[:2] - self._position[:2]
        self._heading = wrap_heading(np.degrees(np.arctan2(-to_target[0], to_target[1])))
        self._steps = 0
        self._collisions = 0
        self._reached = False
        self.world.set_robot_pose(self._position, self._heading)
        self._prev_distance = self._distance_to_target()
        self._last_rays = self._compute_rays()
        return self._observe()

    def step(self, action) -> Tuple[Any, float, bool, bool, Dict[str, Any]]:
        """Advance the simulation by one fixed dt step."""
        cfg = self.config
        linear, angular = self._decode_action(action)

        # Integrate the pose with the fixed dt, then keep the robot inside the
        # walls. Wall clamping is deterministic and avoids leaving the arena.
        new_pos, new_heading = integrate_pose(
            self._position, self._heading, linear, angular, cfg.dt
        )
        new_pos, _hit_wall = clamp_to_arena(new_pos, cfg.half_size, cfg.robot.radius)
        self._position = new_pos
        self._heading = new_heading
        self.world.set_robot_pose(self._position, self._heading)

        contacts = self.world.detect_contacts()
        self._last_rays = self._compute_rays()

        # Reward terms.
        new_distance = self._distance_to_target()
        reward = cfg.reward.step_penalty
        reward += cfg.reward.progress_weight * (self._prev_distance - new_distance)
        self._prev_distance = new_distance

        hit_obstacle = contacts["obstacle"]
        if hit_obstacle:
            self._collisions += 1
            reward += cfg.reward.collision

        reached = contacts["target"]
        if reached:
            self._reached = True
            reward += cfg.reward.reach_target

        self._steps += 1

        terminated = bool(reached or self._collisions >= cfg.max_collisions)
        truncated = bool(self._steps >= cfg.max_steps) and not terminated

        info = {
            "steps": self._steps,
            "collisions": self._collisions,
            "distance_to_target": float(new_distance),
            "hit_obstacle": hit_obstacle,
            "reached": reached,
            "position": self._position.copy(),
            "heading": self._heading,
            "rays": self._last_rays.copy(),
            "target": self.world.target_center.copy(),
        }
        return self._observe(), float(reward), terminated, truncated, info

    def render(self, mode: str = "rgb_array"):
        """Render the current scene.

        In rgb_array mode returns an RGB numpy array. In human mode this opens
        a visible window the first time it is called. Both require a graphics
        context, so this raises a clear error when no GL is available.
        """
        renderer = self._ensure_renderer(mode)
        if mode == "human":
            renderer.render_human()
            return None
        return renderer.capture_rgb()

    def close(self) -> None:
        """Release the renderer and any graphics resources."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # Action decoding.

    def _decode_action(self, action) -> Tuple[float, float]:
        """Map an action to (linear, angular) velocities in world units."""
        cfg = self.config
        speed = cfg.robot.linear_speed
        turn = cfg.robot.angular_speed
        if cfg.action_mode == ACTION_DISCRETE:
            a = int(action)
            if a == ACTION_FORWARD:
                return speed, 0.0
            if a == ACTION_TURN_LEFT:
                return 0.0, turn
            if a == ACTION_TURN_RIGHT:
                return 0.0, -turn
            if a == ACTION_STOP:
                return 0.0, 0.0
            raise ValueError(f"invalid discrete action {action!r}")
        # Continuous: clip commands to [-1, 1] and scale.
        arr = np.asarray(action, dtype=np.float64).reshape(-1)
        if arr.shape[0] != 2:
            raise ValueError("continuous action must have two components")
        lin = float(np.clip(arr[0], -1.0, 1.0)) * speed
        ang = float(np.clip(arr[1], -1.0, 1.0)) * turn
        return lin, ang

    # Observations.

    def _observe(self) -> Any:
        if self.config.obs_mode == OBS_STATE:
            return self._state_vector()
        return self._image_observation()

    def _state_vector(self) -> np.ndarray:
        cfg = self.config
        half = cfg.half_size
        to_target = self.world.target_center[:2] - self._position[:2]
        dist = float(np.linalg.norm(to_target))
        if dist > 1e-9:
            to_target_unit = to_target / dist
        else:
            to_target_unit = np.zeros(2, dtype=np.float64)
        h = np.radians(self._heading)

        parts = [
            self._position[0] / half,
            self._position[1] / half,
            np.sin(h),
            np.cos(h),
            to_target_unit[0],
            to_target_unit[1],
            min(dist / (cfg.arena_size * np.sqrt(2.0)), 1.0),
        ]
        rays = self._last_rays / cfg.ray_max_dist
        obs = np.concatenate([np.array(parts, dtype=np.float64), rays]).astype(np.float32)
        return obs

    def _image_observation(self) -> Dict[str, np.ndarray]:
        renderer = self._ensure_renderer("rgb_array")
        rgb = renderer.capture_rgb()
        depth = renderer.capture_depth()
        return {"rgb": rgb, "depth": depth}

    def _compute_rays(self) -> np.ndarray:
        cfg = self.config
        return cast_rays(
            self._position,
            self._heading,
            self.world.obstacles,
            cfg.half_size,
            cfg.ray_count,
            cfg.ray_fov,
            cfg.ray_max_dist,
        )

    def _distance_to_target(self) -> float:
        return float(np.linalg.norm(self.world.target_center[:2] - self._position[:2]))

    # Renderer plumbing.

    def _ensure_renderer(self, mode: str):
        if self._renderer is None:
            from ..render.capture import SceneRenderer

            offscreen = mode != "human"
            self._renderer = SceneRenderer(self.world, self.config, offscreen=offscreen)
        return self._renderer

    # Convenience for agents and tests.

    def forward_vector(self) -> np.ndarray:
        """Current forward direction, useful for heuristic agents."""
        return heading_to_forward(self._heading)
