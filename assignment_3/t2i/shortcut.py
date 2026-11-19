"""Improved shortcut models (iSM) training and few-step sampling.

Shortcut models: Frans, Hafner, Levine, Abbeel, "One Step Diffusion via Shortcut Models", ICLR 2025.
iSM: Nguyen et al., "Improved Training Technique for Shortcut Models", NeurIPS 2025, arXiv:2510.21250.

Written in this repo's rectified-flow convention (the papers use the opposite time direction):

    x_t = (1 - t) x0 + t eps,   t = 1 is noise, t = 0 is data,   flow velocity v = eps - x0
    s(x_t, t, d, w) = average velocity over a step of size d toward the data:
                      x_{t-d} = x_t - d * s(x_t, t, d, w)
    d = 0 is the instantaneous (flow) velocity; the finest step 2**-L is coded like d = 0 (as in
    the shortcut-models reference code), so N = 2**L steps is plain Euler on the flow.

One batch = flow-matching part (d = 0) + self-consistency part (fraction sc_frac):

  * velocity / intrinsic-guidance loss (d = 0), w drawn from {0, w_step, ..., w_max}:
        target = v + w_eff * sg( s(x_t, t, c, 0, 0) - s(x_t, t, null, 0, 0) )
    with w_eff = w when guidance is "on" at t, else 0 (interval guidance: off near noise,
    t > 1 - t_interval; the paper's t_interval = 0.3 in its t = 0-is-noise convention).
    The network always receives w, so at test time guidance costs no extra pass.
  * self-consistency loss: pick the jump 2d = 2**-k (k = 0..L-1) and t on the d-grid with t >= 2d;
        s1 = T(x_t, t, d, w),  s2 = T(x_t - d s1, t - d, d, w),  target = (s1 + s2) / 2
    T = fast "target" EMA (twin EMA, decay 0.95); the slow EMA is used only for sampling.
  * loss = mean over the batch of the multi-level Haar wavelet MSE (see wavelet_mse).
  * noise is paired with images by optimal transport over a pool of K batches (OTBatches).
"""

from __future__ import annotations

import torch

from .flow import sample_t


# --------------------------------------------------
# losses
# --------------------------------------------------
def haar_dwt(x):
    """Orthonormal 2-D Haar transform. (B, C, H, W) -> (B, 4C, H/2, W/2) as [LL, LH, HL, HH] blocks."""
    a, b = x[..., 0::2, 0::2], x[..., 0::2, 1::2]
    c, d = x[..., 1::2, 0::2], x[..., 1::2, 1::2]
    return torch.cat([(a + b + c + d), (a - b + c - d), (a + b - c - d), (a - b - c + d)], dim=1) * 0.5


def wavelet_mse(pred, target, levels=0, hf_weight=1.0):
    """Per-sample multi-level wavelet loss (iSM Appendix B, Algorithm 1): the mean of the plain MSE and
    the MSE of each of `levels` recursive Haar decompositions (every level decomposes all sub-bands of
    the previous one). Sub-bands that contain any high-pass filtering get weight hf_weight, the pure
    low-pass chain weight 1 (weights normalised to mean 1).

    Note: with an orthonormal transform and hf_weight = 1 (the paper's equal weights) every level has
    exactly the MSE of the input, so the loss equals the plain MSE; hf_weight > 1 is what actually
    shifts emphasis to high frequencies. -> (B,) float32"""
    err = (pred.float() - target.float())
    levels = min(int(levels), *(int(s).bit_length() - 1 for s in err.shape[-2:]))
    terms = [err.square().flatten(1).mean(1)]
    c0 = err.shape[1]
    for _ in range(levels):
        err = haar_dwt(err)
        if hf_weight == 1.0:
            terms.append(err.square().flatten(1).mean(1))
            continue
        w = torch.full((err.shape[1],), float(hf_weight), device=err.device)
        w[:c0] = 1.0  # the LL...LL chain is always the first C channels
        w = w / w.mean()
        terms.append((err.square().mean((2, 3)) * w).mean(1))
    return torch.stack(terms).mean(0)


def _draw_guidance(has_text, ic, device, generator=None):
    """Per-sample guidance scale w, (B,) float. Null captions always get 0. A captioned sample is
    guided with probability guided_frac (default 0.5); a guided sample takes a nonzero grid value
    in {w_step, ..., w_max}. The rest (and every null caption) train the plain velocity, so the
    plain share of the batch no longer depends on the size of the grid."""
    n = has_text.shape[0]
    zeros = torch.zeros(n, device=device)
    k = int(round(ic["w_max"] / ic["w_step"]))
    if k == 0:
        return zeros
    idx = torch.randint(1, k + 1, (n,), device=device, generator=generator).float()
    guided = torch.rand(n, device=device, generator=generator) < float(ic.get("guided_frac", 0.5))
    return torch.where(has_text & guided, idx * float(ic["w_step"]), zeros)


def ism_loss(model, target_model, x0, eps, ids, mask, null_ids, null_mask, has_text, ic, t_cfg, levels,
             generator=None, guid_model=None, guidance_on=True):
    """iSM objective for one batch. model / target_model are callables with the TextToImage.forward
    signature (online weights / fast target EMA). null_ids/null_mask: (1, L) tokenised empty caption.
    has_text: (B,) bool, False for dropped (null) captions; those always get w = 0.
    guid_model: the slow EMA used for the guidance gap s_c - s_u (required when guidance is on). Using
    the training model here lets the target drift with the weights it trains (the feedback loop).
    guidance_on: False before ism.guidance_start, so the plain model learns conditioning first.
    -> (loss, {"fm", "guid", "sc"}: per-part mean losses as floats, NaN when a part is empty)"""
    b, dev = x0.shape[0], x0.device
    n_sc = int(round(b * ic["sc_frac"])) if b > 1 else 0
    n_fm = b - n_sc
    w = _draw_guidance(has_text, ic, dev, generator) if guidance_on else torch.zeros(b, device=dev)

    # ---- flow matching + intrinsic guidance targets (d = 0)
    t_fm = sample_t(n_fm, dev, t_cfg["mean"], t_cfg["std"], t_cfg["shift"])
    e_fm, x_fm = eps[:n_fm], x0[:n_fm]
    tt = t_fm[:, None, None, None]
    xt_fm = (1 - tt) * x_fm + tt * e_fm
    w_eff = w[:n_fm] * (t_fm <= 1.0 - ic["t_interval"]).float()
    target_fm = e_fm - x_fm
    if ic["w_max"] > 0 and guidance_on:
        if guid_model is None:
            raise ValueError("ism_loss: guid_model (slow EMA) is required when guidance is on")
        with torch.no_grad():
            s = guid_model(torch.cat([xt_fm, xt_fm]), torch.cat([t_fm, t_fm]),
                      torch.cat([ids[:n_fm], null_ids.expand(n_fm, -1)]),
                      torch.cat([mask[:n_fm], null_mask.expand(n_fm, -1)]), d=0.0, w=0.0).float()
            s_c, s_u = s.chunk(2)
        target_fm = target_fm + w_eff[:, None, None, None] * (s_c - s_u)

    # ---- self-consistency targets
    if n_sc:
        k = torch.randint(0, levels, (n_sc,), device=dev, generator=generator)  # jump 2d = 2**-k
        jump = 2.0 ** -k.float()
        half = jump / 2
        n_half = (1.0 / half).round()  # t on the d-grid, t in {2d, 3d, ..., 1}
        j = 2 + (torch.rand(n_sc, device=dev, generator=generator) * (n_half - 1)).floor()
        t_sc = (j * half).clamp(max=1.0)
        d_query = torch.where(k + 1 >= levels, torch.zeros_like(half), half)  # finest step -> flow (d = 0)
        tt = t_sc[:, None, None, None]
        xt_sc = (1 - tt) * x0[n_fm:] + tt * eps[n_fm:]
        with torch.no_grad():
            ids_sc, mask_sc, w_sc = ids[n_fm:], mask[n_fm:], w[n_fm:]
            s1 = target_model(xt_sc, t_sc, ids_sc, mask_sc, d=d_query, w=w_sc).float()
            x_mid = xt_sc - half[:, None, None, None] * s1
            s2 = target_model(x_mid, t_sc - half, ids_sc, mask_sc, d=d_query, w=w_sc).float()
            target_sc = 0.5 * (s1 + s2)
        x_in, t_in = torch.cat([xt_fm, xt_sc]), torch.cat([t_fm, t_sc])
        d_in = torch.cat([torch.zeros(n_fm, device=dev), jump])
        target = torch.cat([target_fm, target_sc])
    else:
        x_in, t_in, d_in, target = xt_fm, t_fm, torch.zeros(n_fm, device=dev), target_fm

    pred = model(x_in, t_in, ids, mask, d=d_in, w=w)
    per = wavelet_mse(pred, target.detach(), ic.get("wavelet", {}).get("levels", 0),
                      ic.get("wavelet", {}).get("hf_weight", 1.0))
    with torch.no_grad():
        guided = w_eff > 0
        logs = {"fm": per[:n_fm][~guided].mean().item() if (~guided).any() else float("nan"),
                "guid": per[:n_fm][guided].mean().item() if guided.any() else float("nan"),
                "sc": per[n_fm:].mean().item() if n_sc else float("nan")}
    return per.mean(), logs


# --------------------------------------------------
# minibatch optimal transport (sOT)
# --------------------------------------------------
@torch.no_grad()
def auction_assignment(cost, eps_final=None, scale=4.0, max_rounds=200_000):
    """Min-cost perfect matching for a square cost matrix (Bertsekas' auction algorithm, Jacobi
    bidding, epsilon scaling), in torch so it runs on the GPU with no extra dependency.
    Returns col (n,) with row i matched to column col[i]; optimal within n * eps_final of the
    cost range (costs are normalised to [0, 1])."""
    n = cost.shape[0]
    dev = cost.device
    if n == 1:
        return torch.zeros(1, dtype=torch.long, device=dev)
    c = cost.double()
    benefit = -(c - c.min()) / (c.max() - c.min()).clamp_min(1e-12)
    eps_final = eps_final if eps_final is not None else 1e-3 / n
    prices = torch.zeros(n, dtype=torch.float64, device=dev)
    eps, rounds = 0.25, 0
    while True:
        owner = torch.full((n,), -1, dtype=torch.long, device=dev)     # object -> person
        assigned = torch.full((n,), -1, dtype=torch.long, device=dev)  # person -> object
        while True:
            free = (assigned < 0).nonzero().squeeze(1)
            if free.numel() == 0:
                break
            rounds += 1
            if rounds > max_rounds:
                raise RuntimeError("auction did not converge")
            v, j = (benefit[free] - prices).topk(2, dim=1)
            j1 = j[:, 0]
            bid = prices[j1] + (v[:, 0] - v[:, 1]) + eps
            best = torch.full((n,), float("-inf"), dtype=torch.float64, device=dev).scatter_reduce(0, j1, bid, "amax")
            win = bid >= best[j1]
            winner = torch.full((n,), -1, dtype=torch.long, device=dev).scatter_(0, j1[win], free[win])
            objs = (winner >= 0).nonzero().squeeze(1)
            prev = owner[objs]
            assigned[prev[prev >= 0]] = -1
            owner[objs] = winner[objs]
            assigned[winner[objs]] = objs
            prices[objs] = best[objs]
        if eps <= eps_final:
            break
        eps = max(eps / scale, eps_final)
    return assigned


class OTBatches:
    """Wraps an endless (x0, captions) batch iterator and yields (x0, captions, eps) with the noise
    paired to the images by an L2 optimal-transport plan over a pool of `pool` batches (iSM "scaling
    OT", K = 32 in the paper). pool <= 0 yields independent noise."""

    def __init__(self, batches, pool=32, generator=None):
        self.batches, self.pool, self.gen, self.queue = batches, int(pool), generator, []

    def __iter__(self):
        return self

    def __next__(self):
        if not self.queue:
            self._refill()
        return self.queue.pop(0)

    def _refill(self):
        k = max(self.pool, 1)
        drawn = [next(self.batches) for _ in range(k)]
        x = torch.cat([b[0] for b in drawn])
        eps = torch.randn(x.shape, device=x.device, generator=self.gen)
        if self.pool > 0 and len(x) > 1:
            xf, ef = x.flatten(1).float(), eps.flatten(1).float()
            cost = (xf.square().sum(1)[:, None] + ef.square().sum(1)[None] - 2 * xf @ ef.T)
            eps = eps[auction_assignment(cost)]
        n = len(drawn[0][0])
        self.queue = [(x[i * n:(i + 1) * n], drawn[i][1], eps[i * n:(i + 1) * n]) for i in range(k)]


# --------------------------------------------------
# sampling
# --------------------------------------------------
def is_shortcut_steps(steps, levels):
    return steps >= 1 and steps & (steps - 1) == 0 and steps <= 2 ** levels


@torch.no_grad()
def sample_shortcut(model, ids, mask, *, steps=4, omega=3.0, levels=7, shift=2.0, size=128, generator=None,
                    noise=None, dtype=torch.bfloat16):
    """steps a power of two <= 2**levels: uniform grid, step size d = 1/steps (one network pass per step,
    guidance via the omega input, no CFG batch). Other step counts: Euler on the flow (d = 0) over the
    shifted schedule. -> images in [-1, 1], float32."""
    from .flow import schedule
    device = ids.device
    b = ids.shape[0]
    with torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
        tokens, pooled = model.encode_text(ids, mask)
    text = (tokens, pooled, mask)
    x = noise.to(device).float() if noise is not None else torch.randn(b, 3, size, size, device=device, generator=generator)
    if is_shortcut_steps(steps, levels):
        ts = torch.linspace(1.0, 0.0, steps + 1, device=device)
        d = 0.0 if steps == 2 ** levels else 1.0 / steps
    else:
        ts, d = schedule(steps, shift, device), 0.0
    for i in range(steps):
        t, dt = ts[i], ts[i] - ts[i + 1]
        with torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
            s = model(x, t.expand(b), text=text, d=d, w=omega).float()
        x = x - dt * s
    return x.clamp(-1, 1)
