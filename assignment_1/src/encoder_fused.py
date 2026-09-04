from attention_fused import AttentionFused
from layer_norm_fused import LayerNormFused
from mlp_fused import MLPFused


class EncoderBlockFused:
    def __init__(self, embed_dim, num_heads, mlp_ratio=4):
        hidden_dim = int(embed_dim * mlp_ratio)

        self.ln1 = LayerNormFused(embed_dim)
        self.attn = AttentionFused(embed_dim, num_heads)
        self.ln2 = LayerNormFused(embed_dim)
        self.mlp = MLPFused(embed_dim, hidden_dim)

    def forward(self, x):
        h1 = self.ln1.forward(x)
        a = self.attn.forward(h1)
        x1 = x + a

        h2 = self.ln2.forward(x1)
        m = self.mlp.forward(h2)
        x2 = x1 + m

        return x2

    def backward(self, dY):
        dh2 = self.mlp.backward(dY)
        dx1_from_mlp = self.ln2.backward(dh2)
        dx1 = dY + dx1_from_mlp

        dh1 = self.attn.backward(dx1)
        dx_from_attn = self.ln1.backward(dh1)
        dx = dx1 + dx_from_attn

        return dx


class EncoderFused:
    def __init__(self, num_layers, embed_dim, num_heads, mlp_ratio=4):
        self.blocks = [EncoderBlockFused(embed_dim, num_heads, mlp_ratio) for _ in range(num_layers)]
        self.final_norm = LayerNormFused(embed_dim)

    def forward(self, x):
        for block in self.blocks:
            x = block.forward(x)
        return self.final_norm.forward(x)

    def backward(self, dY):
        dx = self.final_norm.backward(dY)
        for block in reversed(self.blocks):
            dx = block.backward(dx)
        return dx
