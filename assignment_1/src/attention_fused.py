import numpy as np

from cuda_ops.matmul import matmul, to_device
from utility.softmax_fused import SoftmaxFused


class AttentionFused:
    def __init__(self, embed_dim, num_heads):
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.expansion_factor = 1
        assert (self.expansion_factor * embed_dim) % num_heads == 0, \
            "expansion_factor * embed_dim must be divisible by num_heads"
        self.head_dim = (self.expansion_factor * embed_dim) // num_heads

        D_exp = self.expansion_factor * embed_dim
        limit_qkv = np.sqrt(6.0 / (embed_dim + D_exp))
        limit_o = np.sqrt(6.0 / (D_exp + embed_dim))

        self.W_qkv = to_device(
            np.random.uniform(-limit_qkv, limit_qkv, (embed_dim, 3 * D_exp)).astype(np.float32)
        )
        self.b_qkv = to_device(np.zeros((3 * D_exp,), dtype=np.float32))
        self.W_o = to_device(np.random.uniform(-limit_o, limit_o, (D_exp, embed_dim)).astype(np.float32))
        self.b_o = to_device(np.zeros((embed_dim,), dtype=np.float32))

        self.softmax = SoftmaxFused(axis=-1)

        self.dW_qkv = None
        self.db_qkv = None
        self.dW_o = None
        self.db_o = None

        self.input_cache = None
        self.Q = None
        self.K = None
        self.V = None
        self.attention_scores = None
        self.attention_weights = None
        self.context_flat = None

        self._scale = float(1.0 / np.sqrt(self.head_dim))

    def forward(self, x):
        self.input_cache = x
        B, N, D = x.shape
        D_exp = self.expansion_factor * self.embed_dim

        qkv = matmul(x, self.W_qkv) + self.b_qkv
        qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim)
        self.Q = qkv[:, :, 0].transpose(0, 2, 1, 3)
        self.K = qkv[:, :, 1].transpose(0, 2, 1, 3)
        self.V = qkv[:, :, 2].transpose(0, 2, 1, 3)

        self.attention_scores = matmul(self.Q, self.K.transpose(0, 1, 3, 2)) * self._scale
        self.attention_weights = self.softmax.forward(self.attention_scores)

        context = matmul(self.attention_weights, self.V)
        context = context.transpose(0, 2, 1, 3).reshape(B, N, D_exp)
        self.context_flat = context

        output = matmul(context, self.W_o) + self.b_o
        return output

    def backward(self, dY):
        x = self.input_cache
        B, N, D = x.shape
        H, dh = self.num_heads, self.head_dim
        D_exp = self.expansion_factor * self.embed_dim

        dY_flat = dY.reshape(B * N, D)
        context_flat_2d = self.context_flat.reshape(B * N, D_exp)
        self.dW_o = matmul(context_flat_2d.T, dY_flat)
        self.db_o = dY_flat.sum(axis=0)
        dContext_flat = matmul(dY, self.W_o.T)

        dContext = dContext_flat.reshape(B, N, H, dh).transpose(0, 2, 1, 3)

        dAttention_weights = matmul(dContext, self.V.transpose(0, 1, 3, 2))
        dV = matmul(self.attention_weights.transpose(0, 1, 3, 2), dContext)

        dAttention_scores = self.softmax.backward(dAttention_weights)

        dScores = dAttention_scores * self._scale
        dQ = matmul(dScores, self.K)
        dK = matmul(dScores.transpose(0, 1, 3, 2), self.Q)

        dQ_flat = dQ.transpose(0, 2, 1, 3).reshape(B, N, D_exp)
        dK_flat = dK.transpose(0, 2, 1, 3).reshape(B, N, D_exp)
        dV_flat = dV.transpose(0, 2, 1, 3).reshape(B, N, D_exp)

        xp = _xp(x)
        dqkv = xp.stack([dQ_flat, dK_flat, dV_flat], axis=2)
        dqkv_2d = dqkv.reshape(B * N, 3 * D_exp)

        x_2d = x.reshape(B * N, D)
        self.dW_qkv = matmul(x_2d.T, dqkv_2d)
        self.db_qkv = dqkv_2d.sum(axis=0)

        dx = matmul(dqkv_2d, self.W_qkv.T).reshape(B, N, D)
        return dx


def _xp(x):
    try:
        import cupy as cp
        if isinstance(x, cp.ndarray):
            return cp
    except ImportError:
        pass
    return np
