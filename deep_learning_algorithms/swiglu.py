"""SwiGLU feed-forward blocks used in transformer language models.

>>> import numpy as np
>>> swiglu(np.zeros((1, 2)), np.ones((2, 3)), np.ones((2, 3)), np.ones((3, 2)))
array([[0., 0.]])
"""

import numpy as np


def silu(x: np.ndarray) -> np.ndarray:
    """Apply x * sigmoid(x) with a numerically stable sigmoid."""
    x = np.asarray(x, dtype=float)
    z = np.exp(-np.abs(x))
    sigmoid = np.where(x >= 0, 1 / (1 + z), z / (1 + z))
    return x * sigmoid


def swiglu(x: np.ndarray, gate: np.ndarray, up: np.ndarray, down: np.ndarray) -> np.ndarray:
    """Compute (SiLU(x @ gate) * (x @ up)) @ down."""
    x, gate, up, down = (np.asarray(a, dtype=float) for a in (x, gate, up, down))
    if x.ndim < 1 or any(a.ndim != 2 for a in (gate, up, down)):
        raise ValueError("input needs a feature axis and weights must be matrices")
    if gate.shape != up.shape or x.shape[-1] != gate.shape[0] or down.shape[0] != gate.shape[1]:
        raise ValueError("incompatible SwiGLU projection shapes")
    return (silu(x @ gate) * (x @ up)) @ down
