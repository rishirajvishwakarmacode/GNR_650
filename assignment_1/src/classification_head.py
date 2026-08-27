import numpy as np

from cuda_ops.matmul import matmul, xp_of, to_device


class ClassificationHead:
    def __init__(self, embed_dim, num_classes):
        self.embed_dim = embed_dim
        self.num_classes = num_classes

        limit = np.sqrt(6.0 / (embed_dim + num_classes))
        self.W = to_device(np.random.uniform(-limit, limit, (embed_dim, num_classes)).astype(np.float32))
        self.b = to_device(np.zeros((num_classes,), dtype=np.float32))

        self.dW = None
        self.db = None

        self._x_cls = None
        self._tokens_shape = None

    def forward(self, tokens):
        self._tokens_shape = tokens.shape
        x_cls = tokens[:, 0]
        self._x_cls = x_cls
        return matmul(x_cls, self.W) + self.b

    def backward(self, dLogits):
        xp = xp_of(dLogits)
        x_cls = self._x_cls

        self.dW = matmul(x_cls.T, dLogits)
        self.db = dLogits.sum(axis=0)

        dx_cls = matmul(dLogits, self.W.T)

        dTokens = xp.zeros(self._tokens_shape, dtype=dLogits.dtype)
        dTokens[:, 0] = dx_cls
        return dTokens
