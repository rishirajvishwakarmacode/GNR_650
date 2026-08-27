import numpy as np

from cuda_ops.matmul import matmul, to_device
from utility.softmax import Softmax

class Attention:
    def __init__(self, embed_dim, num_heads):
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.expansion_factor = 1
        assert (self.expansion_factor * embed_dim) % num_heads == 0, \
            "expansion_factor * embed_dim must be divisible by num_heads"
        self.head_dim = (self.expansion_factor*embed_dim) // num_heads

        D_exp = self.expansion_factor * embed_dim
        limit_qkv = np.sqrt(6.0 / (embed_dim + D_exp))
        limit_o = np.sqrt(6.0 / (D_exp + embed_dim))

        self.W_q = to_device(np.random.uniform(-limit_qkv, limit_qkv, (embed_dim, D_exp)).astype(np.float32))
        self.W_k = to_device(np.random.uniform(-limit_qkv, limit_qkv, (embed_dim, D_exp)).astype(np.float32))
        self.W_v = to_device(np.random.uniform(-limit_qkv, limit_qkv, (embed_dim, D_exp)).astype(np.float32))
        self.W_o = to_device(np.random.uniform(-limit_o, limit_o, (D_exp, embed_dim)).astype(np.float32))

        self.b_q = to_device(np.zeros((self.expansion_factor*embed_dim,), dtype=np.float32))
        self.b_k = to_device(np.zeros((self.expansion_factor*embed_dim,), dtype=np.float32))
        self.b_v = to_device(np.zeros((self.expansion_factor*embed_dim,), dtype=np.float32))
        self.b_o = to_device(np.zeros((embed_dim,), dtype=np.float32))

        self.softmax = Softmax(axis=-1)

        self.dW_q = None
        self.dW_k = None
        self.dW_v = None
        self.dW_o = None
        self.db_q = None
        self.db_k = None
        self.db_v = None
        self.db_o = None

        self.input_cache = None
        self.Q = None
        self.K = None
        self.V = None
        self.attention_scores = None
        self.attention_weights = None
        self.context_flat = None

    def forward(self, x):
        self.input_cache = x
        B, N, D = x.shape

        self.Q = matmul(x, self.W_q) + self.b_q
        self.K = matmul(x, self.W_k) + self.b_k
        self.V = matmul(x, self.W_v) + self.b_v

        self.Q = self.Q.reshape(B, N, self.num_heads, self.head_dim).transpose(0, 2, 1, 3) # B, num_heads, N, head_dim
        self.K = self.K.reshape(B, N, self.num_heads, self.head_dim).transpose(0, 2, 1, 3) # B, num_heads, N, head_dim
        self.V = self.V.reshape(B, N, self.num_heads, self.head_dim).transpose(0, 2, 1, 3) # B, num_heads, N, head_dim

        # computing attention scores
        self.attention_scores = matmul(self.Q, self.K.transpose(0,1,3,2)) / np.sqrt(self.head_dim) #B, num_heads, N, N
        self.attention_weights = self.softmax.forward(self.attention_scores)

        context = matmul(self.attention_weights, self.V) # B, num_heads, N, head_dim
        context = context.transpose(0, 2, 1, 3).reshape(B, N, self.expansion_factor*self.embed_dim) # B, N, expansion_factor*embed_dim
        self.context_flat = context

        output = matmul(context, self.W_o) + self.b_o # B, N, embed_dim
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

        dScores = dAttention_scores / np.sqrt(dh)
        dQ = matmul(dScores, self.K)
        dK = matmul(dScores.transpose(0, 1, 3, 2), self.Q)

        dQ_flat = dQ.transpose(0, 2, 1, 3).reshape(B, N, D_exp)
        dK_flat = dK.transpose(0, 2, 1, 3).reshape(B, N, D_exp)
        dV_flat = dV.transpose(0, 2, 1, 3).reshape(B, N, D_exp)

        x_2d = x.reshape(B * N, D)
        self.dW_q = matmul(x_2d.T, dQ_flat.reshape(B * N, D_exp))
        self.dW_k = matmul(x_2d.T, dK_flat.reshape(B * N, D_exp))
        self.dW_v = matmul(x_2d.T, dV_flat.reshape(B * N, D_exp))
        self.db_q = dQ_flat.sum(axis=(0, 1))
        self.db_k = dK_flat.sum(axis=(0, 1))
        self.db_v = dV_flat.sum(axis=(0, 1))

        dx = matmul(dQ_flat, self.W_q.T) + matmul(dK_flat, self.W_k.T) + matmul(dV_flat, self.W_v.T)
        return dx

        
