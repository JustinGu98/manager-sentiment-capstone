"""Stationary bootstrap (Politis and Romano 1994)."""
from __future__ import annotations

import numpy as np


def stationary_indices(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """One resample of indices 0..n-1: blocks start at random points, have geometric lengths with mean
    `mean_block`, and wrap around the end of the sample."""
    p = 1.0 / mean_block
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(n)
    new_block = rng.random(n) < p
    starts = rng.integers(n, size=n)
    for i in range(1, n):
        idx[i] = starts[i] if new_block[i] else (idx[i - 1] + 1) % n
    return idx
