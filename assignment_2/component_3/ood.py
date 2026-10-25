import numpy as np
import torch
import torch.nn.functional as F

SCORERS = ("msp", "energy", "ncm")


def fit_standardizer(feats):
    mu = feats.mean(dim=0, keepdim=True)
    sigma = feats.std(dim=0, keepdim=True).clamp_min(1e-6)
    return mu, sigma


def standardize(feats, mu, sigma):
    return (feats - mu) / sigma


def class_centroids(feats_std, labels, num_classes):
    z = F.normalize(feats_std.float(), dim=1)
    centroids = torch.zeros(num_classes, z.shape[1], dtype=z.dtype)
    for c in range(num_classes):
        mask = labels == c
        if mask.any():
            centroids[c] = z[mask].mean(dim=0)
    return F.normalize(centroids, dim=1)


def msp_score(logits):
    return -F.softmax(logits.float(), dim=1).max(dim=1).values


def energy_score(logits, temperature=1.0):
    return -temperature * torch.logsumexp(logits.float() / temperature, dim=1)


def ncm_score(feats_std, centroids):
    z = F.normalize(feats_std.float(), dim=1)
    return 1.0 - (z @ centroids.t()).max(dim=1).values


def compute_scores(feats_std, logits, centroids, energy_t=1.0):
    return {
        "msp": msp_score(logits),
        "energy": energy_score(logits, energy_t),
        "ncm": ncm_score(feats_std, centroids),
    }


def calibrate_threshold(known_scores, quantile):
    return float(torch.quantile(torch.as_tensor(known_scores).float(), quantile))


def apply_unknown(logits, scores, threshold, unknown_label):
    preds = logits.argmax(dim=1)
    preds[scores > threshold] = unknown_label
    return preds


def auroc(known_scores, ood_scores):
    known = np.asarray(known_scores, dtype=np.float64).ravel()
    ood = np.asarray(ood_scores, dtype=np.float64).ravel()
    if known.size == 0 or ood.size == 0:
        return float("nan")
    scores = np.concatenate([known, ood])
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(scores.size, dtype=np.float64)
    ranks[order] = np.arange(1, scores.size + 1)
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = (np.bincount(inverse, weights=ranks) / counts)[inverse]
    n_ood = ood.size
    return float((ranks[known.size:].sum() - n_ood * (n_ood + 1) / 2) / (n_ood * known.size))


def select_best_scorer(known_by_scorer, proxies, default="energy"):
    table = {name: {proxy: auroc(known_by_scorer[name], scores[name])
                    for proxy, scores in proxies.items()}
             for name in known_by_scorer}
    if not proxies:
        return default, table
    best = max(table, key=lambda name: float(np.mean(list(table[name].values()))))
    return best, table


def patch_shuffle(images, grid=4, generator=None):
    b, c, h, w = images.shape
    ph, pw = h // grid, w // grid
    x = images[:, :, :ph * grid, :pw * grid]
    x = x.reshape(b, c, grid, ph, grid, pw).permute(0, 2, 4, 1, 3, 5)
    x = x.reshape(b, grid * grid, c, ph, pw)
    perm = torch.stack([torch.randperm(grid * grid, generator=generator) for _ in range(b)])
    x = x[torch.arange(b)[:, None], perm]
    x = x.reshape(b, grid, grid, c, ph, pw).permute(0, 3, 1, 4, 2, 5)
    out = images.clone()
    out[:, :, :ph * grid, :pw * grid] = x.reshape(b, c, ph * grid, pw * grid)
    return out
