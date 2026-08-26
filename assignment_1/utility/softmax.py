import numpy as np

try:
    import cupy as cp
    _HAS_CUPY = True
except ImportError:
    cp = None
    _HAS_CUPY = False


def _xp(x):
    if _HAS_CUPY and isinstance(x, cp.ndarray):
        return cp
    return np


class Softmax:
    def __init__(self, axis=-1):
        self.axis = axis
        self._out = None

    def __call__(self, x):
        xp = _xp(x)
        x_shifted = x - x.max(axis=self.axis, keepdims=True)
        exp_x = xp.exp(x_shifted)
        out = exp_x / exp_x.sum(axis=self.axis, keepdims=True)
        self._out = out
        return out

    def backwards(self, dY):
        s = self._out
        if s is None:
            raise RuntimeError("Softmax.backwards called before __call__")
        dot = (s * dY).sum(axis=self.axis, keepdims=True)
        return s * (dY - dot)
