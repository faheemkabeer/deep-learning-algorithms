"""Multi-head self-attention projections for transformer layers.

>>> import numpy as np
>>> x = np.ones((1, 3, 4))
>>> weights = np.eye(4)
>>> multihead_self_attention(x, weights, weights, weights, weights, heads=2)[0].shape
(1, 3, 4)
"""

import numpy as np

from .attention import scaled_dot_product_attention


def multihead_self_attention(x: np.ndarray, query_weight: np.ndarray, key_weight: np.ndarray,
                             value_weight: np.ndarray, output_weight: np.ndarray,
                             heads: int, causal: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Return projected context and weights shaped (batch, heads, tokens, tokens)."""
    x = np.asarray(x, dtype=float)
    weights = [np.asarray(w, dtype=float) for w in
               (query_weight, key_weight, value_weight, output_weight)]
    if x.ndim != 3 or not isinstance(heads, int) or heads < 1:
        raise ValueError("input must be (batch, tokens, features) and heads positive")
    batch, tokens, features = x.shape
    if features == 0 or features % heads or tokens == 0:
        raise ValueError("features must be divisible by heads and tokens nonempty")
    if any(w.shape != (features, features) for w in weights):
        raise ValueError("each projection must have shape (features, features)")
    width = features // heads
    q, k, v = [(x @ w).reshape(batch, tokens, heads, width).transpose(0, 2, 1, 3)
               for w in weights[:3]]
    mask = np.tril(np.ones((tokens, tokens), dtype=bool)) if causal else None
    context, attention = scaled_dot_product_attention(
        q.reshape(batch * heads, tokens, width),
        k.reshape(batch * heads, tokens, width),
        v.reshape(batch * heads, tokens, width), mask)
    context = context.reshape(batch, heads, tokens, width).transpose(0, 2, 1, 3)
    return context.reshape(batch, tokens, features) @ weights[3], attention.reshape(batch, heads, tokens, tokens)
