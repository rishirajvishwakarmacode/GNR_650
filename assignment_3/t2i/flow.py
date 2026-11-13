"""Rectified flow (linear interpolant) training and sampling.

x_t = (1 - t) x0 + t eps,  t in [0, 1];  the model predicts v = eps - x0.
Training t ~ logit-normal(m, s), shifted toward noise for higher resolution
(SD3: t' = k t / (1 + (k - 1) t)). Sampling integrates dx/dt = v from t=1 to 0
with Euler or Heun steps on the same shifted schedule, with classifier-free
guidance (conditional and unconditional passes in one batch).
"""

from __future__ import annotations

import torch


def shift_t(t, k):
    return k * t / (1 + (k - 1) * t)


def sample_t(n, device, mean=0.0, std=1.0, shift=1.0):
    t = torch.sigmoid(torch.randn(n, device=device) * std + mean)
    return shift_t(t, shift).clamp(1e-5, 1 - 1e-5)


def flow_loss(model, x0, ids, mask, t_cfg):
    t = sample_t(x0.shape[0], x0.device, t_cfg["mean"], t_cfg["std"], t_cfg["shift"])
    eps = torch.randn_like(x0)
    tt = t[:, None, None, None]
    xt = (1 - tt) * x0 + tt * eps
    v = model(xt, t, ids, mask)
    return torch.mean((v.float() - (eps - x0)) ** 2)


def schedule(steps, shift, device):
    return shift_t(torch.linspace(1.0, 0.0, steps + 1, device=device), shift)


@torch.no_grad()
def sample(model, ids, mask, null_ids, null_mask, *, steps=28, cfg=4.0, shift=2.0, size=128,
           method="euler", generator=None, noise=None, dtype=torch.bfloat16):
    """ids/mask: (B, L) prompts. null_*: (1, L) empty caption. noise: optional
    (B, 3, size, size) start noise (per-image seeds). -> images in [-1, 1], float32."""
    device = ids.device
    b = ids.shape[0]
    with torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
        tok_c, pool_c = model.encode_text(ids, mask)
        tok_u, pool_u = model.encode_text(null_ids, null_mask)
    if cfg != 1.0:  # one batched pass for cond + uncond
        text = (torch.cat([tok_c, tok_u.expand(b, -1, -1)]), torch.cat([pool_c, pool_u.expand(b, -1)]),
                torch.cat([mask, null_mask.expand(b, -1)]))
    else:
        text = (tok_c, pool_c, mask)
    x = noise.to(device).float() if noise is not None else torch.randn(b, 3, size, size, device=device, generator=generator)
    ts = schedule(steps, shift, device)

    def velocity(x, t):
        tb = t.expand(x.shape[0])
        with torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
            if cfg != 1.0:
                v = model(torch.cat([x, x]), torch.cat([tb, tb]), text=text).float()
                vc, vu = v.chunk(2)
                return vu + cfg * (vc - vu)
            return model(x, tb, text=text).float()

    for i in range(steps):
        t, t_next = ts[i], ts[i + 1]
        v = velocity(x, t)
        if method == "heun" and t_next > 0:
            x_pred = x + (t_next - t) * v
            x = x + (t_next - t) * 0.5 * (v + velocity(x_pred, t_next))
        else:
            x = x + (t_next - t) * v
    return x.clamp(-1, 1)


def to_uint8(x):
    """(B, 3, H, W) in [-1, 1] -> (B, H, W, 3) uint8 numpy."""
    return ((x + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
