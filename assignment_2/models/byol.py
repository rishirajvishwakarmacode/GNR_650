import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.simclr import build_encoder


class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim=4096, out_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=True),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim, bias=False),
        )

    def forward(self, x):
        return self.net(x)


def regression_loss(prediction, target):
    p = F.normalize(prediction.float(), dim=-1)
    z = F.normalize(target.float(), dim=-1)
    return (p - z).pow(2).sum(dim=-1)


def target_tau(step, total_steps, base_tau):
    progress = min(1.0, max(0.0, step / max(1, total_steps)))
    return 1.0 - (1.0 - base_tau) * (math.cos(math.pi * progress) + 1.0) / 2.0


class BYOLModel(nn.Module):
    def __init__(self, encoder, projector, predictor):
        super().__init__()
        self.encoder = encoder
        self.projector = projector
        self.predictor = predictor
        self.target_encoder = copy.deepcopy(encoder)
        self.target_projector = copy.deepcopy(projector)
        for p in self.target_parameters():
            p.requires_grad = False
        self.feature_dim = encoder.feature_dim

    def target_parameters(self):
        yield from self.target_encoder.parameters()
        yield from self.target_projector.parameters()

    @torch.no_grad()
    def target_projections(self, images):
        return self.target_projector(self.target_encoder(images))

    def forward(self, view1, view2):
        batch_size = view1.shape[0]
        images = torch.cat([view1, view2], dim=0)
        targets = self.target_projections(images)
        predictions = self.predictor(self.projector(self.encoder(images)))
        p1, p2 = predictions[:batch_size], predictions[batch_size:]
        z1, z2 = targets[:batch_size], targets[batch_size:]
        return (regression_loss(p1, z2) + regression_loss(p2, z1)).mean()

    @torch.no_grad()
    def update_target(self, tau):
        pairs = ((self.encoder, self.target_encoder),
                 (self.projector, self.target_projector))
        for online, target in pairs:
            for p_online, p_target in zip(online.parameters(), target.parameters()):
                p_target.mul_(tau).add_(p_online.detach(), alpha=1.0 - tau)

    def encode(self, x):
        return self.encoder(x)


def build_byol_model(encoder_name="resnet18", zero_init_residual=False, stem="cifar",
                     proj_hidden_dim=4096, proj_out_dim=256, pred_hidden_dim=4096):
    encoder = build_encoder(encoder_name, zero_init_residual=zero_init_residual, stem=stem)
    projector = MLP(encoder.feature_dim, proj_hidden_dim, proj_out_dim)
    predictor = MLP(proj_out_dim, pred_hidden_dim, proj_out_dim)
    return BYOLModel(encoder, projector, predictor)
