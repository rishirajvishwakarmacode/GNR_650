from default_tokeniser import DefaultTokeniser
from encoder_fused import EncoderFused
from classification_head import ClassificationHead


class ViTFused:
    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=768,
                 num_layers=12, num_heads=12, mlp_ratio=4, num_classes=1000, seed=0):
        self.tokeniser = DefaultTokeniser(
            img_size=img_size, patch_size=patch_size, in_channels=in_channels,
            embed_dim=embed_dim, seed=seed,
        )
        self.encoder = EncoderFused(
            num_layers=num_layers, embed_dim=embed_dim,
            num_heads=num_heads, mlp_ratio=mlp_ratio,
        )
        self.head = ClassificationHead(embed_dim=embed_dim, num_classes=num_classes)

    def forward(self, images):
        tokens = self.tokeniser.forward(images)
        tokens = self.encoder.forward(tokens)
        return self.head.forward(tokens)

    def backward(self, dLogits):
        dTokens = self.head.backward(dLogits)
        dTokens = self.encoder.backward(dTokens)
        return self.tokeniser.backward(dTokens)
