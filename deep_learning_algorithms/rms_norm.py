"""Root mean square normalization for transformer hidden states.

>>> import numpy as np
>>> np.round(rms_norm(np.array([[3., 4.]])), 3)
array([[0.849, 1.131]])
"""

import numpy as np


def rms_norm(x: np.ndarray, weight: np.ndarray = None, eps: float = 1e-6) -> np.ndarray:
    """Normalize the final axis by its RMS, optionally applying feature weights."""
    x = np.asarray(x, dtype=float)
    if x.ndim < 1 or x.shape[-1] == 0 or not np.isfinite(eps) or eps <= 0:
        raise ValueError("a nonempty feature axis and positive epsilon are required")
    if weight is not None:
        weight = np.asarray(weight, dtype=float)
        if weight.shape != (x.shape[-1],):
            raise ValueError("weight must have one entry per feature")
    normalized = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return normalized if weight is None else normalized * weight
