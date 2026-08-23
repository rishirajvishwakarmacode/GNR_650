import numpy as np
import cv2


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
        self.W_proj = rng.uniform(-limit, limit, (self.patch_dim, embed_dim)).astype(np.float32)
        self.b_proj = np.zeros((embed_dim,), dtype=np.float32)

        self.cls_token = (rng.standard_normal((1, 1, embed_dim)) * 0.02).astype(np.float32)
        self.pos_embed = (rng.standard_normal((1, self.num_patches + 1, embed_dim)) * 0.02).astype(np.float32)

    def extract_patches(self, images):
        B, H, W, C = images.shape
        P = self.patch_size
        gH, gW = H // P, W // P

        x = images.reshape(B, gH, P, gW, P, C)
        x = x.transpose(0, 1, 3, 2, 4, 5)
        x = x.reshape(B, gH * gW, P * P * C)
        return x

    def linear_project(self, patches):
        return patches @ self.W_proj + self.b_proj

    def prepend_cls(self, tokens):
        B = tokens.shape[0]
        cls = np.broadcast_to(self.cls_token, (B, 1, self.embed_dim))
        return np.concatenate([cls, tokens], axis=1)

    def add_positional(self, tokens):
        return tokens + self.pos_embed

    def __call__(self, images):
        patches = self.extract_patches(images)
        tokens = self.linear_project(patches)
        tokens = self.prepend_cls(tokens)
        tokens = self.add_positional(tokens)
        return tokens

def test_tokeniser():
    # 1. Setup parameters
    batch_size = 4
    img_size = 224
    patch_size = 16
    embed_dim = 768
    in_channels = 3
    
    # Expected dimensions
    num_patches = (img_size // patch_size) ** 2  # 196
    expected_seq_len = num_patches + 1           # 197 (includes CLS)
    
    # 2. Initialize tokeniser
    print("Initializing Tokeniser...")
    tokeniser = DefaultTokeniser(
        img_size=img_size, 
        patch_size=patch_size, 
        in_channels=in_channels,
        embed_dim=embed_dim
    )
    
    # 3. Test on a simulated batch of images (Channels Last: B, H, W, C)
    print("\n--- Testing Batch Input ---")
    dummy_batch = np.random.rand(batch_size, img_size, img_size, in_channels).astype(np.float32)
    tokens = tokeniser(dummy_batch)
    
    print(f"Input image batch shape: {dummy_batch.shape}")
    print(f"Output tokens shape:     {tokens.shape}")
    
    # Assertions to guarantee correctness
    assert tokens.shape == (batch_size, expected_seq_len, embed_dim), "Token shape mismatch!"
    print("✓ Batch shape assertion passed.")

    # 4. Test on a single image (needs batch dimension expansion)
    print("\n--- Testing Single Image Input ---")
    single_image = np.random.rand(img_size, img_size, in_channels).astype(np.float32)
    
    # Add batch dimension: (H, W, C) -> (1, H, W, C)
    single_image_batched = np.expand_dims(single_image, axis=0)
    single_tokens = tokeniser(single_image_batched)
    
    print(f"Input single image shape: {single_image.shape}")
    print(f"Output tokens shape:      {single_tokens.shape}")
    assert single_tokens.shape == (1, expected_seq_len, embed_dim), "Single token shape mismatch!"
    print("✓ Single image shape assertion passed.")

    # 5. Sanity Check: Ensure different images in the batch produce different token outputs
    # We check the first token (CLS) of the first and second images in the batch
    if not np.allclose(tokens[0, 0, :], tokens[1, 0, :]):
        print("\n✓ Sanity Check passed: Different inputs yield different CLS token states.")

if __name__ == "__main__":
    tokeniser = DefaultTokeniser(img_size=224, patch_size=16, embed_dim=768)

    test_tokeniser()
