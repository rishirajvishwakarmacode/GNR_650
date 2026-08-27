import numpy as np

from cuda_ops.matmul import matmul, xp_of, to_device


class DefaultTokeniser:
    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=768, seed=0):
        assert img_size % patch_size == 0, "img_size must be divisible by patch_size"

        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim

        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.patch_dim = patch_size * patch_size * in_channels

        rng = np.random.default_rng(seed)

        limit = np.sqrt(6.0 / (self.patch_dim + embed_dim))
        self.W_proj = to_device(rng.uniform(-limit, limit, (self.patch_dim, embed_dim)).astype(np.float32))
        self.b_proj = to_device(np.zeros((embed_dim,), dtype=np.float32))

        self.cls_token = to_device((rng.standard_normal((1, 1, embed_dim)) * 0.02).astype(np.float32))
        self.pos_embed = to_device((rng.standard_normal((1, self.num_patches + 1, embed_dim)) * 0.02).astype(np.float32))

        self.dW_proj = None
        self.db_proj = None
        self.dcls_token = None
        self.dpos_embed = None

        self._patches = None
        self._input_shape = None

    def extract_patches(self, images):
        B, H, W, C = images.shape
        P = self.patch_size
        gH, gW = H // P, W // P

        self._input_shape = (B, H, W, C)

        x = images.reshape(B, gH, P, gW, P, C)
        x = x.transpose(0, 1, 3, 2, 4, 5)
        x = x.reshape(B, gH * gW, P * P * C)
        return x

    def linear_project(self, patches):
        self._patches = patches
        return matmul(patches, self.W_proj) + self.b_proj

    def prepend_cls(self, tokens):
        xp = xp_of(tokens)
        B = tokens.shape[0]
        cls = xp.broadcast_to(self.cls_token, (B, 1, self.embed_dim))
        return xp.concatenate([cls, tokens], axis=1)

    def add_positional(self, tokens):
        return tokens + self.pos_embed

    def forward(self, images):
        images = to_device(images)
        patches = self.extract_patches(images)
        tokens = self.linear_project(patches)
        tokens = self.prepend_cls(tokens)
        tokens = self.add_positional(tokens)
        return tokens

    def backward(self, dTokens):
        self.dpos_embed = dTokens.sum(axis=0, keepdims=True)

        self.dcls_token = dTokens[:, 0:1, :].sum(axis=0, keepdims=True)
        dPatchTokens = dTokens[:, 1:, :]

        B, N, D = dPatchTokens.shape
        patches_flat = self._patches.reshape(B * N, self.patch_dim)
        dOut_flat = dPatchTokens.reshape(B * N, D)

        self.dW_proj = matmul(patches_flat.T, dOut_flat)
        self.db_proj = dOut_flat.sum(axis=0)
        dPatches = matmul(dPatchTokens, self.W_proj.T)

        B, H, W, C = self._input_shape
        P = self.patch_size
        gH, gW = H // P, W // P
        dImages = dPatches.reshape(B, gH, gW, P, P, C)
        dImages = dImages.transpose(0, 1, 3, 2, 4, 5)
        dImages = dImages.reshape(B, H, W, C)

        return dImages
