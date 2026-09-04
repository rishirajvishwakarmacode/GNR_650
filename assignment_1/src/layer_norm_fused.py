import numpy as np

from cuda_ops.matmul import to_device
from cuda_ops.kernels import layernorm_forward, layernorm_backward_dx


class LayerNormFused:
    def __init__(self, dim, eps=1e-5):
        self.dim = dim
        self.eps = eps

        self.gamma = to_device(np.ones((dim,), dtype=np.float32))
        self.beta = to_device(np.zeros((dim,), dtype=np.float32))

        self.dgamma = None
        self.dbeta = None

        self._x = None
        self._mean = None
        self._rstd = None

    def forward(self, x):
        y, mean, rstd = layernorm_forward(x, self.gamma, self.beta, self.eps)
        self._x = x
        self._mean = mean
        self._rstd = rstd
        return y

    def backward(self, dY):
        x = self._x
        mean = self._mean
        rstd = self._rstd

        reduce_axes = tuple(range(dY.ndim - 1))
        x_hat = (x - mean[..., None]) * rstd[..., None]
        self.dbeta = dY.sum(axis=reduce_axes)
        self.dgamma = (dY * x_hat).sum(axis=reduce_axes)

        return layernorm_backward_dx(dY, x, self.gamma, mean, rstd)
