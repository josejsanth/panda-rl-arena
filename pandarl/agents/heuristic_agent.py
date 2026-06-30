"""A heuristic baseline that navigates toward the target around obstacles.

The agent reads the compact state observation, which encodes the robot
heading, the unit vector to the target, and the fan of normalized raycast
distances. It first checks whether an obstacle is close ahead. If so it
turns toward whichever side has more clearance. Otherwise it turns to align
with the target and drives forward once roughly aligned. The continuous
variant emits proportional linear and angular commands.

State vector layout (see ArenaEnv._state_vector):
    0: pos_x / half        1: pos_y / half
    2: sin(heading)        3: cos(heading)
    4: to_target_unit_x    5: to_target_unit_y
    6: normalized distance to target
    7 .. 7 + ray_count: normalized ray distances, ordered right to left
"""

from __future__ import annotations

import numpy as np

from ..config import ACTION_CONTINUOUS, ArenaConfig
from ..env.arena_env import (
    ACTION_FORWARD,
    ACTION_STOP,
    ACTION_TURN_LEFT,
    ACTION_TURN_RIGHT,
)


class HeuristicAgent:
    """Greedy go to target controller with reactive obstacle avoidance."""

    def __init__(self, config: ArenaConfig, avoid_threshold: float = 0.22, align_tol: float = 0.2):
        self.config = config
        # Distance below which a front ray is treated as a blocking obstacle,
        # expressed as a fraction of the maximum ray range. A separate, larger
        # release threshold gives hysteresis so the agent does not flip flop.
        self.avoid_threshold = avoid_threshold
        self.release_threshold = avoid_threshold + 0.15
        # Alignment tolerance on the sine of the heading error.
        self.align_tol = align_tol
        # Avoidance state. Once the agent starts turning around an obstacle it
        # commits to a single direction until the path ahead is clear, which
        # breaks the livelock of turning back and forth in place.
        self._avoid_dir = 0

    def reset(self) -> None:
        self._avoid_dir = 0

    def _decode_state(self, obs: np.ndarray):
        sin_h = float(obs[2])
        cos_h = float(obs[3])
        tt = np.array([obs[4], obs[5]], dtype=np.float64)
        rays = np.asarray(obs[7:], dtype=np.float64)
        # Forward vector matches heading_to_forward: (-sin, cos).
        forward = np.array([-sin_h, cos_h], dtype=np.float64)
        return forward, tt, rays

    def _turn_sign_to_target(self, forward: np.ndarray, to_target: np.ndarray) -> float:
        """Return +1 to turn left, -1 to turn right, toward the target.

        The z component of forward cross to_target is positive when the target
        lies counterclockwise from the heading, which is a left turn given the
        Panda3D heading convention.
        """
        cross = forward[0] * to_target[1] - forward[1] * to_target[0]
        return 1.0 if cross >= 0.0 else -1.0

    def act(self, observation: np.ndarray):
        forward, to_target, rays = self._decode_state(observation)
        n = rays.shape[0]
        mid = n // 2

        # Front clearance uses the central third of the fan.
        lo = max(0, mid - max(1, n // 6))
        hi = min(n, mid + max(1, n // 6) + 1)
        front_clear = float(np.min(rays[lo:hi])) if hi > lo else 1.0

        turn_to_target = self._turn_sign_to_target(forward, to_target)
        align_error = forward[0] * to_target[1] - forward[1] * to_target[0]

        right_open = float(np.mean(rays[:mid])) if mid > 0 else 0.0
        left_open = float(np.mean(rays[mid:])) if mid < n else 0.0

        # Update the committed avoidance direction with hysteresis.
        if self._avoid_dir == 0:
            if front_clear < self.avoid_threshold:
                # Commit to the more open side, tie break toward the target.
                if abs(left_open - right_open) < 1e-3:
                    self._avoid_dir = 1 if turn_to_target > 0 else -1
                else:
                    self._avoid_dir = 1 if left_open > right_open else -1
        else:
            if front_clear >= self.release_threshold:
                self._avoid_dir = 0

        if self.config.action_mode == ACTION_CONTINUOUS:
            return self._act_continuous(front_clear, turn_to_target, align_error)

        # Discrete policy. While committed to an avoidance turn, only spin in
        # place when an obstacle is very close, otherwise creep forward so the
        # robot actually translates around the obstacle instead of orbiting.
        if self._avoid_dir != 0:
            if front_clear < self.avoid_threshold * 0.6:
                return ACTION_TURN_LEFT if self._avoid_dir > 0 else ACTION_TURN_RIGHT
            return ACTION_FORWARD

        if abs(align_error) > self.align_tol:
            return ACTION_TURN_LEFT if turn_to_target > 0 else ACTION_TURN_RIGHT

        return ACTION_FORWARD

    def _act_continuous(self, front_clear, turn_to_target, align_error):
        if self._avoid_dir != 0:
            angular = 1.0 if self._avoid_dir > 0 else -1.0
            # Creep slowly while the front is still close, otherwise ease ahead
            # so the robot clears the obstacle without brushing it.
            linear = 0.1 if front_clear < self.avoid_threshold else 0.3
            return np.array([linear, angular], dtype=np.float32)
        # Proportional turn toward the target, slow down when turning hard.
        angular = float(np.clip(align_error * 3.0, -1.0, 1.0))
        linear = float(np.clip(1.0 - abs(angular), 0.2, 1.0))
        return np.array([linear, angular], dtype=np.float32)
