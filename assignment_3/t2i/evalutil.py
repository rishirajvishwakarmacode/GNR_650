"""Helpers shared by tools/evaluate.py and tools/latency_compare.py:
sampler-setting strings, NFE counting, and opening a generator from either an
exported checkpoint or a training run directory.

A setting is a comma-separated override of the checkpoint's `sample` config:
    "steps=28,cfg=4"   rectified flow, 28 Euler steps, CFG 4   -> 56 NFE
    "steps=4,cfg=1"    rectified flow, 4 steps, no CFG          -> 4 NFE
    "steps=4"          shortcut (iSM) model, 4 steps            -> 4 NFE
"""

from __future__ import annotations

from pathlib import Path

INT_KEYS = {"steps"}


def _coerce(key, value):
    if key in INT_KEYS:
        return int(value)
    try:
        return float(value)
    except ValueError:
        return value


def parse_setting(text):
    """'steps=4, cfg=1,method=heun' -> {'steps': 4, 'cfg': 1.0, 'method': 'heun'}"""
    out = {}
    for part in (p.strip() for p in (text or "").split(",")):
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"bad setting {part!r} in {text!r}: expected key=value")
        k, v = (s.strip() for s in part.split("=", 1))
        out[k] = _coerce(k, v)
    return out


def setting_tag(setting):
    """File-name-safe label: {'steps': 4, 'cfg': 1.0} -> 'steps4_cfg1'."""
    parts = [f"{k}{v:g}" if isinstance(v, float) else f"{k}{v}" for k, v in setting.items()]
    return "_".join(parts) or "default"


def check_setting(setting, sample_cfg):
    """Unknown keys would be silently ignored by the sampler, so reject them."""
    bad = sorted(set(setting) - set(sample_cfg))
    if bad:
        raise ValueError(f"unknown sampler key(s) {bad}; this checkpoint's sample config has {sorted(sample_cfg)}")


def nfe_per_image(sc):
    """Network evaluations per image for a full sample config (text encoder excluded).
    flow (t2i.flow.sample / ode_step): Euler steps, midpoint 2*steps, Heun 2*steps-1, RK4 4*steps-3
    (Heun and RK4 take a plain Euler last step), doubled when CFG != 1.
    shortcut: one evaluation per step, guidance is inside the model."""
    steps = int(sc["steps"])
    if sc.get("family", "flow") == "shortcut":
        return steps
    per_step, saved_on_last = {"euler": (1, 0), "midpoint": (2, 0), "heun": (2, 1), "rk4": (4, 3)}[
        sc.get("method", "euler")]
    evals = per_step * steps - (saved_on_last if steps > 0 else 0)
    return evals * (2 if float(sc.get("cfg", 1.0)) != 1.0 else 1)


def open_generator(path, device=None, ema=None, ckpt="ckpt_last.pt", workdir=None):
    """path: an exported checkpoint (model.pt, config.json, tokenizer.json) or a training run
    dir (ckpt_last.pt ...). A run dir is first exported to `workdir` (bf16 EMA weights, the same
    file test.py would load). -> (Generator, info dict)"""
    from .inference import Generator
    p = Path(path)
    if (p / "model.pt").exists():
        return Generator(p, device=device), {"checkpoint_dir": str(p)}
    if (p / ckpt).exists():
        from .export import export
        if workdir is None:
            raise ValueError("open_generator: a run dir needs a workdir to export into")
        info = export(p, workdir, ema, ckpt)
        return Generator(workdir, device=device), info["source"]
    raise FileNotFoundError(f"{p}: neither an exported checkpoint (model.pt) nor a run dir ({ckpt})")
