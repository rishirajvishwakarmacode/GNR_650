import torch
import torch.nn as nn
import torch.nn.functional as F

from models.simclr import build_encoder
from models.projection_head import ProjectionHead


class SplitBatchNorm(nn.BatchNorm2d):
    def __init__(self, num_features, num_splits, **kwargs):
        super().__init__(num_features, **kwargs)
        self.num_splits = num_splits

    def forward(self, x):
        n, c, h, w = x.shape
        if self.training and self.num_splits > 1 and n % self.num_splits == 0:
            rm = self.running_mean.repeat(self.num_splits)
            rv = self.running_var.repeat(self.num_splits)
            out = F.batch_norm(
                x.view(n // self.num_splits, c * self.num_splits, h, w),
                rm, rv,
                self.weight.repeat(self.num_splits),
                self.bias.repeat(self.num_splits),
                True, self.momentum, self.eps,
            ).view(n, c, h, w)
            self.running_mean.data.copy_(rm.view(self.num_splits, c).mean(dim=0))
            self.running_var.data.copy_(rv.view(self.num_splits, c).mean(dim=0))
            return out
        return F.batch_norm(
            x, self.running_mean, self.running_var, self.weight, self.bias,
            self.training, self.momentum, self.eps,
        )


def convert_splitbn(module, num_splits):
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d) and not isinstance(child, SplitBatchNorm):
            new = SplitBatchNorm(
                child.num_features, num_splits,
                eps=child.eps, momentum=child.momentum,
                affine=child.affine,
                track_running_stats=child.track_running_stats,
            )
            new.load_state_dict(child.state_dict())
            setattr(module, name, new)
        else:
            convert_splitbn(child, num_splits)
    return module


class MoCoModel(nn.Module):
    def __init__(self, encoder_q, head_q, encoder_k, head_k, dim=128,
                 queue_size=4096, momentum=0.99, temperature=0.2):
        super().__init__()
        self.encoder = encoder_q
        self.projection_head = head_q
        self.encoder_k = encoder_k
        self.projection_head_k = head_k
        self.feature_dim = encoder_q.feature_dim
        self.momentum = momentum
        self.temperature = temperature
        self.queue_size = queue_size

        self.encoder_k.load_state_dict(self.encoder.state_dict())
        self.projection_head_k.load_state_dict(self.projection_head.state_dict())
        for p in self.encoder_k.parameters():
            p.requires_grad = False
        for p in self.projection_head_k.parameters():
            p.requires_grad = False

        self.register_buffer("queue", F.normalize(torch.randn(dim, queue_size), dim=0))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _momentum_update(self):
        m = self.momentum
        for pq, pk in zip(self.encoder.parameters(), self.encoder_k.parameters()):
            pk.data.mul_(m).add_(pq.data, alpha=1.0 - m)
        for pq, pk in zip(self.projection_head.parameters(),
                          self.projection_head_k.parameters()):
            pk.data.mul_(m).add_(pq.data, alpha=1.0 - m)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        keys = keys.detach()
        batch_size = keys.shape[0]
        ptr = int(self.queue_ptr)
        kt = keys.t()
        if ptr + batch_size <= self.queue_size:
            self.queue[:, ptr:ptr + batch_size] = kt
        else:
            first = self.queue_size - ptr
            self.queue[:, ptr:] = kt[:, :first]
            self.queue[:, :batch_size - first] = kt[:, first:]
        self.queue_ptr[0] = (ptr + batch_size) % self.queue_size

    def encode(self, x):
        return self.encoder(x)

    def forward(self, view1, view2):
        q = F.normalize(self.projection_head(self.encoder(view1)), dim=1)

        with torch.no_grad():
            self._momentum_update()
            k = F.normalize(self.projection_head_k(self.encoder_k(view2)), dim=1)

        l_pos = (q * k).sum(dim=1, keepdim=True)
        l_neg = q @ self.queue.clone().detach()
        logits = torch.cat([l_pos, l_neg], dim=1) / self.temperature
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        loss = F.cross_entropy(logits, labels)

        self._dequeue_and_enqueue(k)
        return loss, logits


def build_moco_model(encoder_name="resnet18", proj_hidden_dim=512,
                     proj_out_dim=128, zero_init_residual=False,
                     queue_size=4096, momentum=0.99, temperature=0.2,
                     bn_splits=8):
    encoder_q = build_encoder(encoder_name, zero_init_residual=zero_init_residual)
    encoder_k = build_encoder(encoder_name, zero_init_residual=zero_init_residual)
    if bn_splits > 1:
        convert_splitbn(encoder_q, bn_splits)
        convert_splitbn(encoder_k, bn_splits)
    head_q = ProjectionHead(
        in_dim=encoder_q.feature_dim, hidden_dim=proj_hidden_dim, out_dim=proj_out_dim)
    head_k = ProjectionHead(
        in_dim=encoder_k.feature_dim, hidden_dim=proj_hidden_dim, out_dim=proj_out_dim)
    return MoCoModel(
        encoder_q, head_q, encoder_k, head_k, dim=proj_out_dim,
        queue_size=queue_size, momentum=momentum, temperature=temperature)
