import torch
import torch.nn as nn
import torch.nn.functional as F


class NTXentLoss(nn.Module):
    def __init__(self, temperature=0.5):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature

    def forward(self, z1, z2):
        batch_size = z1.shape[0]
        device = z1.device

        z = torch.cat([z1, z2], dim=0)
        z = F.normalize(z, dim=1)

        sim = torch.matmul(z, z.t()) / self.temperature

        diag_mask = torch.eye(2 * batch_size, dtype=torch.bool, device=device)
        sim = sim.masked_fill(diag_mask, float("-inf"))

        targets = torch.cat([
            torch.arange(batch_size, device=device) + batch_size,
            torch.arange(batch_size, device=device),
        ], dim=0)

        return F.cross_entropy(sim, targets)
