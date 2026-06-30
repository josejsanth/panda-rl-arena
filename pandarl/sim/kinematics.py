"""Robot kinematics in Panda3D conventions, implemented in pure numpy.

Panda3D is Z-up and right handed and orients nodes with HPR
(heading, pitch, roll) in degrees. Heading is rotation about the Z axis.
At heading 0 a node faces along +Y. Turning to a positive heading rotates
counterclockwise when viewed from above (from +Z looking down), which moves
the forward vector toward -X.

Forward convention used throughout this project:

    forward(H) = (-sin(radians(H)), cos(radians(H)), 0)

This matches NodePath.getQuat(render).getForward() for a node that only has
a heading applied, so the analytic math here and the scene graph stay in
agreement. Everything is computed without reading any wall clock, the caller
passes an explicit fixed dt so the integration is fully deterministic.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def heading_to_forward(heading_deg: float) -> np.ndarray:
    """Return the unit forward vector in the XY plane for a given heading."""
    h = math.radians(heading_deg)
    return np.array([-math.sin(h), math.cos(h), 0.0], dtype=np.float64)


def wrap_heading(heading_deg: float) -> float:
    """Wrap a heading into the half open range [-180, 180) degrees."""
    return (heading_deg + 180.0) % 360.0 - 180.0


def integrate_pose(
    position: np.ndarray,
    heading_deg: float,
    linear: float,
    angular: float,
    dt: float,
) -> Tuple[np.ndarray, float]:
    """Advance a planar pose by one fixed step.

    The robot first turns by angular velocity, then translates along its new
    heading. linear is in units per second, angular is in degrees per second.
    The integration order is fixed so the result is reproducible.

    Returns the new position (a fresh array) and the new wrapped heading.
    """
    new_heading = wrap_heading(heading_deg + angular * dt)
    forward = heading_to_forward(new_heading)
    new_position = position + forward * (linear * dt)
    return new_position, new_heading


def clamp_to_arena(
    position: np.ndarray, half_size: float, robot_radius: float
) -> Tuple[np.ndarray, bool]:
    """Clamp a position so the robot stays inside the four walls.

    Returns the clamped position and a flag that is True when clamping
    actually moved the robot, which signals that it pressed against a wall.
    """
    limit = half_size - robot_radius
    clamped = position.copy()
    np.clip(clamped[:2], -limit, limit, out=clamped[:2])
    hit_wall = not np.array_equal(clamped[:2], position[:2])
    return clamped, hit_wall
