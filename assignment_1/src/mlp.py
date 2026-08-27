import numpy as np

from cuda_ops.matmul import matmul, xp_of, to_device


class MLP:
    def __init__(self, embed_dim, hidden_dim):
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim

        limit1 = np.sqrt(6.0 / (embed_dim + hidden_dim))
        limit2 = np.sqrt(6.0 / (hidden_dim + embed_dim))

        self.W1 = to_device(np.random.uniform(-limit1, limit1, (embed_dim, hidden_dim)).astype(np.float32))
        self.b1 = to_device(np.zeros((hidden_dim,), dtype=np.float32))
        self.W2 = to_device(np.random.uniform(-limit2, limit2, (hidden_dim, embed_dim)).astype(np.float32))
        self.b2 = to_device(np.zeros((embed_dim,), dtype=np.float32))

        self.dW1 = None
        self.db1 = None
        self.dW2 = None
        self.db2 = None

        self._x = None
        self._pre = None
        self._tanh_inner = None
        self._hidden = None

        self._gelu_c = float(np.sqrt(2.0 / np.pi))

    def forward(self, x):
        xp = xp_of(x)
        self._x = x

        pre = matmul(x, self.W1) + self.b1

        c = self._gelu_c
        inner = c * (pre + 0.044715 * pre**3)
        tanh_inner = xp.tanh(inner)
        hidden = 0.5 * pre * (1.0 + tanh_inner)

        out = matmul(hidden, self.W2) + self.b2

        self._pre = pre
        self._tanh_inner = tanh_inner
        self._hidden = hidden

        return out

    def backward(self, dY):
        x = self._x
        pre = self._pre
        tanh_inner = self._tanh_inner
        hidden = self._hidden

        D_in = self.embed_dim
        D_h = self.hidden_dim
        flat = int(np.prod(x.shape[:-1]))

        dY_2d = dY.reshape(flat, D_in)
        hidden_2d = hidden.reshape(flat, D_h)
        self.dW2 = matmul(hidden_2d.T, dY_2d)
        self.db2 = dY_2d.sum(axis=0)
        dHidden = matmul(dY, self.W2.T)

        c = self._gelu_c
        dinner_dx = c * (1.0 + 3.0 * 0.044715 * pre**2)
        gelu_grad = 0.5 * (1.0 + tanh_inner) + 0.5 * pre * (1.0 - tanh_inner**2) * dinner_dx
        dPre = dHidden * gelu_grad

        dPre_2d = dPre.reshape(flat, D_h)
        x_2d = x.reshape(flat, D_in)
        self.dW1 = matmul(x_2d.T, dPre_2d)
        self.db1 = dPre_2d.sum(axis=0)
        dx = matmul(dPre, self.W1.T)

        return dx
