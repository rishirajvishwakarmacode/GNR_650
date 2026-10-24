import torch.nn as nn

from models.resnet import resnet18_custom, resnet34_custom
from models.projection_head import ProjectionHead


def build_encoder(name, **kwargs):
    name = name.lower()
    if name in ("resnet18", "resnet18_custom"):
        return resnet18_custom(**kwargs)
    if name in ("resnet34", "resnet34_custom"):
        return resnet34_custom(**kwargs)
    raise ValueError(f"unknown encoder '{name}'")


class SimCLRModel(nn.Module):
    def __init__(self, encoder, projection_head):
        super().__init__()
        self.encoder = encoder
        self.projection_head = projection_head
        self.feature_dim = encoder.feature_dim

    def forward(self, x):
        features = self.encoder(x)
        projections = self.projection_head(features)
        return features, projections

    def encode(self, x):
        return self.encoder(x)


def build_simclr_model(encoder_name="resnet18", proj_hidden_dim=512,
                       proj_out_dim=128, zero_init_residual=False, stem="cifar"):
    encoder = build_encoder(
        encoder_name, zero_init_residual=zero_init_residual, stem=stem)
    head = ProjectionHead(
        in_dim=encoder.feature_dim,
        hidden_dim=proj_hidden_dim,
        out_dim=proj_out_dim,
    )
    return SimCLRModel(encoder, head)
