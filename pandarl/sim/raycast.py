"""Analytic raycasts for the state observation and the heuristic agent.

These are pure numpy ray versus circle and ray versus wall intersections in
the XY plane. They need no graphics context, so the compact state
observation can be produced on a machine with no GPU. The rays fan out
across a field of view centered on the robot heading and report the distance
to the nearest obstacle or wall along each direction, clamped to a maximum
range. Contact detection between the robot body and the target or obstacles
is handled separately by the Panda3D collision system in collision.py.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import numpy as np

from .kinematics import heading_to_forward


def _ray_circle_distance(
    origin: np.ndarray, direction: np.ndarray, center: np.ndarray, radius: float
) -> float:
    """Nearest positive distance from origin along direction to a circle.

    Returns math.inf when the ray does not hit the circle in front of the
    origin. Solves the quadratic for the parameter t where
    |origin + t * direction - center| = radius.
    """
    oc = origin[:2] - center[:2]
    b = float(np.dot(oc, direction[:2]))
    c = float(np.dot(oc, oc)) - radius * radius
    disc = b * b - c
    if disc < 0.0:
        return math.inf
    sqrt_disc = math.sqrt(disc)
    t1 = -b - sqrt_disc
    t2 = -b + sqrt_disc
    if t1 >= 0.0:
        return t1
    if t2 >= 0.0:
        return t2
    return math.inf


def _ray_walls_distance(
    origin: np.ndarray, direction: np.ndarray, half_size: float
) -> float:
    """Distance from origin along direction to the nearest arena wall.

    The arena is the square [-half_size, half_size] in X and Y. The origin is
    assumed to be inside. Returns the smallest positive t at which the ray
    crosses one of the four wall lines.
    """
    best = math.inf
    for axis in (0, 1):
        d = direction[axis]
        if abs(d) < 1e-12:
            continue
        for wall in (-half_size, half_size):
            t = (wall - origin[axis]) / d
            if t > 0.0 and t < best:
                # Confirm the crossing point lies on the finite wall segment.
                other = 1 - axis
                hit = origin[other] + t * direction[other]
                if -half_size - 1e-6 <= hit <= half_size + 1e-6:
                    best = t
    return best


def cast_rays(
    origin: np.ndarray,
    heading_deg: float,
    obstacles: Sequence[Tuple[np.ndarray, float]],
    half_size: float,
    ray_count: int,
    fov_deg: float,
    max_dist: float,
) -> np.ndarray:
    """Cast a fan of rays and return the clamped hit distance for each.

    obstacles is a sequence of (center, radius) pairs. The returned array has
    shape (ray_count,) and dtype float64, with each value in [0, max_dist].
    """
    if ray_count == 1:
        offsets = [0.0]
    else:
        start = -fov_deg / 2.0
        step = fov_deg / (ray_count - 1)
        offsets = [start + i * step for i in range(ray_count)]

    distances = np.empty(ray_count, dtype=np.float64)
    for i, off in enumerate(offsets):
        direction = heading_to_forward(heading_deg + off)
        nearest = _ray_walls_distance(origin, direction, half_size)
        for center, radius in obstacles:
            d = _ray_circle_distance(origin, direction, center, radius)
            if d < nearest:
                nearest = d
        distances[i] = min(nearest, max_dist)
    return distances
