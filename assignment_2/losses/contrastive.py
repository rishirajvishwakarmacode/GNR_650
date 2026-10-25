import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from losses.nt_xent import NTXentLoss

LOSSES = ("ntxent", "dcl", "dclw", "hcl")


def _similarities(z1, z2, temperature):
    batch_size = z1.shape[0]
    z = F.normalize(torch.cat([z1, z2], dim=0).float(), dim=1)
    sim = z @ z.t() / temperature
    idx = torch.arange(2 * batch_size, device=z.device)
    pos_idx = torch.cat([idx[batch_size:], idx[:batch_size]])
    neg_mask = torch.ones_like(sim, dtype=torch.bool)
    neg_mask[idx, idx] = False
    neg_mask[idx, pos_idx] = False
    return sim, sim[idx, pos_idx], neg_mask


class DCLLoss(nn.Module):
    def __init__(self, temperature=0.1, weighted=False, sigma=0.5):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature
        self.weighted = weighted
        self.sigma = sigma

    def forward(self, z1, z2):
        sim, pos, neg_mask = _similarities(z1, z2, self.temperature)
        neg_lse = torch.logsumexp(sim.masked_fill(~neg_mask, float("-inf")), dim=1)
        if self.weighted:
            cos_pos = pos * self.temperature
            weight = 2.0 - pos.numel() * F.softmax(cos_pos / self.sigma, dim=0)
            pos = weight * pos
        return (neg_lse - pos).mean()


class HCLLoss(nn.Module):
    def __init__(self, temperature=0.5, beta=1.0, tau_plus=0.1):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if not 0.0 <= tau_plus < 1.0:
            raise ValueError("tau_plus must be in [0, 1)")
        self.temperature = temperature
        self.beta = beta
        self.tau_plus = tau_plus

    def forward(self, z1, z2):
        sim, pos, neg_mask = _similarities(z1, z2, self.temperature)
        rows = sim.shape[0]
        neg_sim = sim[neg_mask].view(rows, rows - 2)
        n_neg = rows - 2
        pos_exp = pos.exp()
        neg_exp = neg_sim.exp()
        importance = (self.beta * neg_sim).exp()
        reweighted = (importance * neg_exp).sum(dim=1) / importance.mean(dim=1)
        neg_term = (reweighted - self.tau_plus * n_neg * pos_exp) / (1.0 - self.tau_plus)
        neg_term = neg_term.clamp(min=n_neg * math.exp(-1.0 / self.temperature))
        return (-torch.log(pos_exp / (pos_exp + neg_term))).mean()


def build_contrastive_loss(config):
    name = config.get("loss", "ntxent").lower()
    temperature = config["temperature"]
    if name == "ntxent":
        return NTXentLoss(temperature=temperature)
    if name == "dcl":
        return DCLLoss(temperature=temperature)
    if name == "dclw":
        return DCLLoss(temperature=temperature, weighted=True,
                       sigma=config.get("dclw_sigma", 0.5))
    if name == "hcl":
        return HCLLoss(temperature=temperature, beta=config.get("hcl_beta", 1.0),
                       tau_plus=config.get("hcl_tau_plus", 0.1))
    raise ValueError(f"unknown loss '{name}', expected one of {LOSSES}")
