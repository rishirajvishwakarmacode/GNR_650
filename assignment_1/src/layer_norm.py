import numpy as np

from cuda_ops.matmul import xp_of, to_device


class LayerNorm:
    def __init__(self, dim, eps=1e-5):
        self.dim = dim
        self.eps = eps

        self.gamma = to_device(np.ones((dim,), dtype=np.float32))
        self.beta = to_device(np.zeros((dim,), dtype=np.float32))

        self.dgamma = None
        self.dbeta = None

        self._x_hat = None
        self._std_inv = None

    def forward(self, x):
        xp = xp_of(x)
        mean = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        std_inv = 1.0 / xp.sqrt(var + self.eps)
        x_hat = (x - mean) * std_inv

        self._x_hat = x_hat
        self._std_inv = std_inv

        return self.gamma * x_hat + self.beta

    def backward(self, dY):
        D = self.dim
        x_hat = self._x_hat
        std_inv = self._std_inv

        reduce_axes = tuple(range(dY.ndim - 1))
        self.dbeta = dY.sum(axis=reduce_axes)
        self.dgamma = (dY * x_hat).sum(axis=reduce_axes)

        dxhat = dY * self.gamma
        sum1 = dxhat.sum(axis=-1, keepdims=True)
        sum2 = (dxhat * x_hat).sum(axis=-1, keepdims=True)

        dx = (1.0 / D) * std_inv * (D * dxhat - sum1 - x_hat * sum2)
        return dx
