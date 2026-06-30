"""Minimal action and observation space descriptors.

These mirror the small part of the gymnasium spaces API that the env needs,
so the core environment has no hard dependency on gymnasium. A thin adapter
that converts these into real gymnasium spaces lives in gym_wrapper.py and is
only imported when gymnasium is available.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


class Discrete:
    """A finite set of integer actions, 0 .. n - 1."""

    def __init__(self, n: int):
        self.n = int(n)

    def contains(self, action) -> bool:
        return isinstance(action, (int, np.integer)) and 0 <= int(action) < self.n

    def sample(self, rng: np.random.Generator) -> int:
        return int(rng.integers(0, self.n))

    def __repr__(self) -> str:
        return f"Discrete({self.n})"


class Box:
    """A bounded continuous space with a fixed shape and dtype."""

    def __init__(self, low, high, shape: Tuple[int, ...], dtype=np.float32):
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self.low = np.broadcast_to(np.asarray(low, dtype=dtype), self.shape).copy()
        self.high = np.broadcast_to(np.asarray(high, dtype=dtype), self.shape).copy()

    def contains(self, value) -> bool:
        value = np.asarray(value)
        return (
            value.shape == self.shape
            and bool(np.all(value >= self.low - 1e-6))
            and bool(np.all(value <= self.high + 1e-6))
        )

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        out = rng.uniform(self.low, self.high).astype(self.dtype)
        return out

    def __repr__(self) -> str:
        return f"Box(shape={self.shape}, dtype={self.dtype})"
