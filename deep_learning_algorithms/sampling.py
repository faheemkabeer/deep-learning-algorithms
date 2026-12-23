"""Temperature, top-k and nucleus sampling for language model logits.

>>> import numpy as np
>>> sample_token([0., 5., 1.], top_k=1, rng=np.random.default_rng(0))
1
"""

import numpy as np


def sampling_probabilities(logits: np.ndarray, temperature: float = 1.0,
                           top_k: int = None, top_p: float = 1.0) -> np.ndarray:
    """Filter one vocabulary vector, then return normalized probabilities."""
    logits = np.asarray(logits, dtype=float)
    if logits.ndim != 1 or logits.size == 0 or np.isnan(logits).any() or np.isposinf(logits).any():
        raise ValueError("logits must be a nonempty vector without NaN or positive infinity")
    if not np.isfinite(logits).any() or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("at least one finite logit and positive temperature are required")
    if not 0 < top_p <= 1 or (top_k is not None and (not isinstance(top_k, int) or not 1 <= top_k <= logits.size)):
        raise ValueError("top_p must be in (0, 1] and top_k within the vocabulary size")
    order = np.argsort(-logits, kind="stable")
    if top_k is not None:
        order = order[:top_k]
    scores = (logits[order] - logits[order[0]]) / temperature
    probabilities = np.exp(scores)
    probabilities /= probabilities.sum()
    if top_p < 1:
        keep = np.cumsum(probabilities) - probabilities < top_p
        order, probabilities = order[keep], probabilities[keep]
        probabilities /= probabilities.sum()
    result = np.zeros_like(logits)
    result[order] = probabilities
    return result


def sample_token(logits: np.ndarray, temperature: float = 1.0, top_k: int = None,
                 top_p: float = 1.0, rng: np.random.Generator = None) -> int:
    """Sample a token using an optional reproducible NumPy generator."""
    probabilities = sampling_probabilities(logits, temperature, top_k, top_p)
    rng = np.random.default_rng() if rng is None else rng
    return int(rng.choice(probabilities.size, p=probabilities))
