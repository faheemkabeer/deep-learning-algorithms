"""Incremental key/value storage for autoregressive attention.

>>> import numpy as np
>>> cache = KVCache()
>>> cache.append(np.ones((1, 2, 1, 4)), np.ones((1, 2, 1, 3)))[0].shape
(1, 2, 1, 4)
"""

import numpy as np


class KVCache:
    """Store keys and values shaped (batch, heads, tokens, features)."""

    def __init__(self):
        self.keys = None
        self.values = None

    @property
    def length(self) -> int:
        return 0 if self.keys is None else self.keys.shape[2]

    def append(self, keys: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Append new tokens and return the complete key and value arrays."""
        keys, values = np.asarray(keys), np.asarray(values)
        if keys.ndim != 4 or values.ndim != 4 or keys.shape[:3] != values.shape[:3]:
            raise ValueError("keys and values must share batch, head and token dimensions")
        if self.keys is None:
            self.keys, self.values = keys.copy(), values.copy()
        else:
            if (keys.shape[:2] + keys.shape[3:] != self.keys.shape[:2] + self.keys.shape[3:]
                    or values.shape[:2] + values.shape[3:] != self.values.shape[:2] + self.values.shape[3:]):
                raise ValueError("new tensors must match cached dimensions except token count")
            self.keys = np.concatenate((self.keys, keys), axis=2)
            self.values = np.concatenate((self.values, values), axis=2)
        return self.keys, self.values

    def clear(self) -> None:
        """Release cached tensors before starting a new sequence."""
        self.keys = self.values = None
