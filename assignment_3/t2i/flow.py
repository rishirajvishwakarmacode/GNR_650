"""Flow-matching training, loss weighting, and ODE sampling.

Two probability paths are supported: a linear rectified-flow path and a
cosine variance-preserving path. The network predicts d(x_t)/dt. Training
supports uniform or logit-normal timesteps and no reweighting, Min-SNR-gamma,
the monotonic sigmoid weighting from Kingma & Gao (2023), or EDM denoiser
weighting with EDM log-normal noise-level sampling.
"""

from __future__ import annotations

import math

import torch


def shift_t(t, k):
    """Resolution-dependent rational timestep shift used by SD3-style flows."""
    return k * t / (1 + (k - 1) * t)


def sigma_to_t(sigma, path="linear"):
    """Map the EDM noise-to-signal ratio sigma to this model's time coordinate."""
    if path == "linear":
        return sigma / (1 + sigma)
    if path == "cosine":
        return (2 / math.pi) * torch.atan(sigma)
    raise ValueError(f"unknown probability path: {path}")


def sample_t(n, device, mean=0.0, std=1.0, shift=1.0, distribution="logit_normal", generator=None,
             path="linear", edm_p_mean=-1.2, edm_p_std=1.2):
    """Draw training times. generator makes validation draws repeatable."""
    if distribution == "logit_normal":
        t = torch.sigmoid(torch.randn(n, device=device, generator=generator) * std + mean)
    elif distribution == "uniform":
        t = torch.rand(n, device=device, generator=generator)
    elif distribution == "edm_lognormal":
        sigma = torch.exp(
            torch.randn(n, device=device, generator=generator) * float(edm_p_std) + float(edm_p_mean)
        )
        t = sigma_to_t(sigma, path)
    else:
        raise ValueError(f"unknown timestep distribution: {distribution}")
    return shift_t(t, shift).clamp(1e-5, 1 - 1e-5)


def path_coefficients(t, path="linear"):
    """Return a, b, da/dt, db/dt for x_t = a*x0 + b*eps."""
    if path == "linear":
        return 1 - t, t, -torch.ones_like(t), torch.ones_like(t)
    if path == "cosine":
        angle = 0.5 * math.pi * t
        a, b = torch.cos(angle), torch.sin(angle)
        scale = 0.5 * math.pi
        return a, b, -scale * b, scale * a
    raise ValueError(f"unknown probability path: {path}")


def make_noisy(x0, eps, t, path="linear"):
    """Construct x_t and its exact conditional velocity target."""
    a, b, da, db = path_coefficients(t, path)
    shape = (-1,) + (1,) * (x0.ndim - 1)
    a, b, da, db = (v.reshape(shape) for v in (a, b, da, db))
    return a * x0 + b * eps, da * x0 + db * eps


def log_snr(t, path="linear"):
    a, b, _, _ = path_coefficients(t, path)
    tiny = torch.finfo(t.dtype).tiny
    return 2 * (torch.log(a.clamp_min(tiny)) - torch.log(b.clamp_min(tiny)))


def _negative_log_snr_derivative(t, path):
    if path == "linear":
        return 2 / (t * (1 - t))
    if path == "cosine":
        angle = 0.5 * math.pi * t
        return 2 * math.pi / torch.sin(2 * angle).clamp_min(torch.finfo(t.dtype).tiny)
    raise ValueError(f"unknown probability path: {path}")


def loss_weights(t, path="linear", weighting="none", min_snr_gamma=5.0, sigmoid_k=2.0,
                 edm_sigma_data=0.5, normalize=False):
    """Return a per-example multiplier for velocity-prediction MSE.

    Min-SNR is converted through the equivalent x0-prediction error. Sigmoid
    weighting is Equation 4 of Kingma & Gao (2023), converted from epsilon
    prediction to the velocity parameterization of the selected path.
    """
    if weighting in (None, "none"):
        return torch.ones_like(t)

    a, b, da, db = path_coefficients(t, path)
    determinant = (a * db - b * da).clamp_min(torch.finfo(t.dtype).tiny)
    snr = (a / b.clamp_min(torch.finfo(t.dtype).tiny)).square()

    if weighting == "min_snr":
        # x0_hat = (db*x_t - b*v_hat) / determinant.
        weights = torch.minimum(snr, torch.full_like(snr, float(min_snr_gamma))) * (b / determinant).square()
    elif weighting == "sigmoid":
        # epsilon_hat = (-da*x_t + a*v_hat) / determinant.
        lam = log_snr(t, path)
        objective_weight = torch.sigmoid(float(sigmoid_k) - lam)
        weights = 0.5 * objective_weight * _negative_log_snr_derivative(t, path) * (a / determinant).square()
    elif weighting == "elbo":
        weights = 0.5 * _negative_log_snr_derivative(t, path) * (a / determinant).square()
    elif weighting == "edm":
        # Karras et al. denoiser weighting, converted via
        # x0_hat = (db*x_t - b*v_hat) / determinant.
        sigma = b / a.clamp_min(torch.finfo(t.dtype).tiny)
        sigma_data = float(edm_sigma_data)
        denoiser_weight = (sigma.square() + sigma_data ** 2) / (
            sigma.square() * sigma_data ** 2
        ).clamp_min(torch.finfo(t.dtype).tiny)
        weights = denoiser_weight * (b / determinant).square()
    else:
        raise ValueError(f"unknown loss weighting: {weighting}")

    weights = weights.clamp_min(1e-8)
    if normalize:
        weights = weights / weights.mean().clamp_min(1e-8)
    return weights


def flow_loss(model, x0, ids, mask, t_cfg, generator=None, return_details=False):
    """Flow-matching objective with configurable path and timestep weighting."""
    path = t_cfg.get("path", "linear")
    t = sample_t(
        x0.shape[0], x0.device,
        mean=t_cfg.get("mean", 0.0),
        std=t_cfg.get("std", 1.0),
        shift=t_cfg.get("shift", 1.0),
        distribution=t_cfg.get("distribution", "logit_normal"),
        generator=generator,
        path=path,
        edm_p_mean=t_cfg.get("edm_p_mean", -1.2),
        edm_p_std=t_cfg.get("edm_p_std", 1.2),
    )
    eps = torch.randn(x0.shape, device=x0.device, dtype=x0.dtype, generator=generator)
    xt, target = make_noisy(x0, eps, t, path)
    prediction = model(xt, t, ids, mask)
    per_example = (prediction.float() - target.float()).square().flatten(1).mean(1)
    weights = loss_weights(
        t, path=path,
        weighting=t_cfg.get("weighting", "none"),
        min_snr_gamma=t_cfg.get("min_snr_gamma", 5.0),
        sigmoid_k=t_cfg.get("sigmoid_k", 2.0),
        edm_sigma_data=t_cfg.get("edm_sigma_data", 0.5),
        normalize=t_cfg.get("normalize_weights", False),
    )
    loss = (weights.float() * per_example).mean()
    if return_details:
        return loss, {"t": t.detach(), "weights": weights.detach(), "per_example": per_example.detach()}
    return loss


def schedule(steps, shift, device, kind="linear", path="linear", edm_rho=7.0,
             edm_sigma_min=0.002, edm_sigma_max=80.0):
    if kind == "linear":
        return shift_t(torch.linspace(1.0, 0.0, steps + 1, device=device), shift)
    if kind == "edm":
        if steps < 2:
            return torch.tensor([1.0, 0.0], device=device)
        ramp = torch.linspace(0, 1, steps - 1, device=device)
        sigma_max_root = float(edm_sigma_max) ** (1 / float(edm_rho))
        sigma_min_root = float(edm_sigma_min) ** (1 / float(edm_rho))
        sigmas = (sigma_max_root + ramp * (sigma_min_root - sigma_max_root)) ** float(edm_rho)
        interior = sigma_to_t(sigmas, path)
        return torch.cat([torch.ones(1, device=device), interior, torch.zeros(1, device=device)])
    raise ValueError(f"unknown time schedule: {kind}")


@torch.no_grad()
def guided_velocity(model, x, t, text, cfg, dtype=torch.bfloat16):
    """Evaluate conditional/unconditional velocity, batching CFG when needed."""
    device = x.device
    tb = t.expand(x.shape[0])
    with torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
        if cfg != 1.0:
            v = model(torch.cat([x, x]), torch.cat([tb, tb]), text=text).float()
            conditional, unconditional = v.chunk(2)
            return unconditional + cfg * (conditional - unconditional)
        return model(x, tb, text=text).float()


@torch.no_grad()
def ode_step(velocity, x, t, t_next, method="euler"):
    """One explicit ODE solver step. velocity(x, t) must return float32."""
    dt = t_next - t
    if method == "euler":
        return x + dt * velocity(x, t)
    if method == "midpoint":
        k1 = velocity(x, t)
        return x + dt * velocity(x + 0.5 * dt * k1, t + 0.5 * dt)
    if method == "heun":
        k1 = velocity(x, t)
        return x + 0.5 * dt * (k1 + velocity(x + dt * k1, t_next))
    if method == "rk4":
        k1 = velocity(x, t)
        k2 = velocity(x + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = velocity(x + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = velocity(x + dt * k3, t_next)
        return x + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    raise ValueError(f"unknown sampler method: {method}")


@torch.no_grad()
def sample(model, ids, mask, null_ids, null_mask, *, steps=28, cfg=4.0, shift=2.0, size=128,
           method="euler", generator=None, noise=None, dtype=torch.bfloat16, path="linear",
           time_schedule="linear", edm_rho=7.0, edm_sigma_min=0.002, edm_sigma_max=80.0):
    """Generate images by integrating the learned probability-flow ODE."""
    if path not in ("linear", "cosine"):
        raise ValueError(f"unknown probability path: {path}")
    device = ids.device
    b = ids.shape[0]
    with torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
        tok_c, pool_c = model.encode_text(ids, mask)
        tok_u, pool_u = model.encode_text(null_ids, null_mask)
    if cfg != 1.0:
        text = (torch.cat([tok_c, tok_u.expand(b, -1, -1)]), torch.cat([pool_c, pool_u.expand(b, -1)]),
                torch.cat([mask, null_mask.expand(b, -1)]))
    else:
        text = (tok_c, pool_c, mask)
    x = noise.to(device).float() if noise is not None else torch.randn(
        b, 3, size, size, device=device, generator=generator
    )
    ts = schedule(
        steps, shift, device, kind=time_schedule, path=path, edm_rho=edm_rho,
        edm_sigma_min=edm_sigma_min, edm_sigma_max=edm_sigma_max,
    )

    def velocity(state, time):
        return guided_velocity(model, state, time, text, cfg, dtype)

    for i in range(steps):
        t, t_next = ts[i], ts[i + 1]
        # Avoid evaluating the velocity at the potentially ill-conditioned t=0 endpoint.
        step_method = "euler" if t_next <= 0 and method in ("heun", "rk4") else method
        x = ode_step(velocity, x, t, t_next, step_method)
    return x.clamp(-1, 1)


def to_uint8(x):
    """(B, 3, H, W) in [-1, 1] -> (B, H, W, 3) uint8 numpy."""
    return ((x + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
