"""
Linear-probe training shared by fit_submission.py, noise.py and scripts/noise_audit.py.

train_probe keeps the original plain path (hard labels, nn.CrossEntropyLoss with label
smoothing) bit-for-bit when no robustness option is used. Robustness options for noisy labels:
  targets      soft target distribution per sample (bootstrapped labels / OOD soft targets)
  weights      per-sample loss weights (trust weighting)
  loss_type    "ce" | "gce" (Generalized CE, Zhang & Sabuncu 2018) | "sce" (Symmetric CE,
               Wang et al. 2019)
  mixup_alpha  feature-space mixup of inputs, targets and weights (Zhang et al. 2018)
average_probes turns several probes on the same standardized features into one nn.Linear
whose logits equal the mean of their logits.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

LOSSES = ("ce", "gce", "sce")
SCE_ALPHA = 1.0
SCE_BETA = 1.0
RCE_LOG_FLOOR = 1e-4


def stratified_folds(labels, k, seed):
    generator = torch.Generator().manual_seed(seed)
    folds = torch.empty(len(labels), dtype=torch.long)
    for c in labels.unique():
        idx = (labels == c).nonzero().flatten()
        idx = idx[torch.randperm(len(idx), generator=generator)]
        folds[idx] = torch.arange(len(idx)) % k
    return folds


def per_sample_loss(logits, targets, loss_type, gce_q=0.7):
    log_p = F.log_softmax(logits.float(), dim=1)
    if loss_type == "ce":
        return -(targets * log_p).sum(dim=1)
    p = log_p.exp()
    if loss_type == "gce":
        return (targets * (1.0 - p.clamp_min(1e-7) ** gce_q)).sum(dim=1) / gce_q
    if loss_type == "sce":
        ce = -(targets * log_p).sum(dim=1)
        rce = -(p * targets.clamp_min(RCE_LOG_FLOOR).log()).sum(dim=1)
        return SCE_ALPHA * ce + SCE_BETA * rce
    raise ValueError(f"unknown loss {loss_type!r}; expected one of {LOSSES}")


def train_probe(feats_std, labels, num_classes, epochs, lr, weight_decay,
                label_smoothing, batch_size, device, seed, eval_x=None, eval_y=None,
                targets=None, weights=None, loss_type="ce", gce_q=0.7, mixup_alpha=0.0):
    torch.manual_seed(seed)
    probe = nn.Linear(feats_std.shape[1], num_classes).to(device)
    optimizer = torch.optim.Adam(probe.parameters(), lr=lr, weight_decay=weight_decay)
    plain = targets is None and weights is None and loss_type == "ce" and mixup_alpha <= 0
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    x = feats_std.to(device)
    y = labels.to(device)
    n = x.shape[0]
    if not plain:
        t = F.one_hot(y, num_classes).float() if targets is None else targets.to(device).float()
        t = (1.0 - label_smoothing) * t + label_smoothing / num_classes
        w = torch.ones(n, device=device) if weights is None else weights.to(device).float()
        beta = (torch.distributions.Beta(float(mixup_alpha), float(mixup_alpha))
                if mixup_alpha > 0 else None)
    if eval_x is not None:
        eval_x, eval_y = eval_x.to(device), eval_y.to(device)
    history = []
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            if plain:
                loss = criterion(probe(x[idx]), y[idx])
            else:
                xb, tb, wb = x[idx], t[idx], w[idx]
                if beta is not None:
                    lam = beta.sample().item()
                    mix = torch.randperm(len(idx), device=device)
                    xb = lam * xb + (1.0 - lam) * xb[mix]
                    tb = lam * tb + (1.0 - lam) * tb[mix]
                    wb = lam * wb + (1.0 - lam) * wb[mix]
                losses = per_sample_loss(probe(xb), tb, loss_type, gce_q)
                loss = (losses * wb).sum() / wb.sum().clamp_min(1e-12)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if eval_x is not None:
            with torch.no_grad():
                history.append((probe(eval_x).argmax(dim=1) == eval_y).float().mean().item())
    return probe.eval().cpu(), history


def average_probes(probes):
    if len(probes) == 1:
        return probes[0]
    out = nn.Linear(probes[0].in_features, probes[0].out_features)
    with torch.no_grad():
        out.weight.copy_(torch.stack([p.weight for p in probes]).mean(dim=0))
        out.bias.copy_(torch.stack([p.bias for p in probes]).mean(dim=0))
    return out.eval()
