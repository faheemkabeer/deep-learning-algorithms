"""Rotary position embeddings (RoPE) for attention queries and keys.

>>> import numpy as np
>>> x = np.array([[[1., 2., 3., 4.]]])
>>> np.allclose(apply_rope(x, [0]), x)
True
"""

import numpy as np


def apply_rope(x: np.ndarray, positions: np.ndarray, base: float = 10000.0) -> np.ndarray:
    """Rotate adjacent feature pairs in (..., tokens, features) by position."""
    x = np.asarray(x, dtype=float)
    positions = np.asarray(positions, dtype=float)
    if x.ndim < 2 or x.shape[-1] == 0 or x.shape[-1] % 2:
        raise ValueError("the last dimension must be positive and even")
    if positions.shape != (x.shape[-2],):
        raise ValueError("positions must contain one value per token")
    if not np.isfinite(base) or base <= 0 or not np.all(np.isfinite(positions)):
        raise ValueError("base must be positive and positions finite")
    frequencies = base ** (-np.arange(0, x.shape[-1], 2) / x.shape[-1])
    angles = positions[:, None] * frequencies
    even, odd = x[..., 0::2], x[..., 1::2]
    result = np.empty_like(x)
    result[..., 0::2] = even * np.cos(angles) - odd * np.sin(angles)
    result[..., 1::2] = even * np.sin(angles) + odd * np.cos(angles)
    return result
