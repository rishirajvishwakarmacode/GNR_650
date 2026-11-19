"""Train the text-to-image model (resumable).

    python -m t2i.train --config configs/t2i_unet128.json
    python -m t2i.train --config configs/t2i_unet128.json --smoke   # ~300 steps, small batch

Resumes from <out_dir>/ckpt_last.pt automatically. Stops cleanly (checkpoint
saved) after train.max_hours so a SLURM time limit never loses work; resubmit
the same command to continue.

out_dir contents: config.json, tokenizer.json, ckpt_last.pt, ema_<step>.pt
(milestones), metrics.jsonl, train.log, samples/step_<k>.png (+ prompts.txt).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "t2i"

from .data import DeviceBatches, PackedDataset, action_weights, read_meta
from .flow import flow_loss, sample, to_uint8
from .model import build_model, param_breakdown
from .shortcut import OTBatches, ism_loss, sample_shortcut
from .tokenizer import TextTokenizer

REPO = Path(__file__).resolve().parent.parent


class Log:
    def __init__(self, out_dir):
        self.path = Path(out_dir) / "train.log"

    def __call__(self, msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def smoke_overrides(cfg):
    cfg = copy.deepcopy(cfg)
    cfg["train"].update(batch_size=min(cfg["train"]["batch_size"], 32), total_steps=300, warmup_steps=50,
                        log_every=10, sample_every=150, ckpt_every=150, keep_every=10**9, val_every=150)
    cfg["out_dir"] = str(Path(cfg["out_dir"]).with_name(Path(cfg["out_dir"]).name + "_smoke"))
    return cfg


def save_atomic(obj, path):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def lr_at(step, cfg):
    return cfg["lr"] * min(1.0, (step + 1) / max(cfg["warmup_steps"], 1))


def ema_for(emas, step):
    """Slowest EMA that has averaged over at least ~2 of its horizons, else the fastest."""
    ready = [d for d in emas if step * (1 - d) >= 2.0]
    return emas[max(ready)] if ready else emas[min(emas)]


@torch.no_grad()
def ema_update(ema_params, params, decay):
    torch._foreach_lerp_(ema_params, params, 1.0 - decay)


@torch.no_grad()
def val_loss(model, val_x, val_ids, val_mask, t_cfg, device, seed=1234):
    """Fixed images, noise and timesteps, so values are comparable across steps."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    total, n = 0.0, 0
    for s in range(0, len(val_x), 64):
        x0 = val_x[s:s + 64].to(device)
        t = torch.sigmoid(torch.randn(len(x0), generator=g) * t_cfg["std"] + t_cfg["mean"])
        k = t_cfg["shift"]
        t = (k * t / (1 + (k - 1) * t)).clamp(1e-5, 1 - 1e-5).to(device)
        eps = torch.randn(x0.shape, generator=g).to(device)
        tt = t[:, None, None, None]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            v = model((1 - tt) * x0 + tt * eps, t, val_ids[s:s + 64].to(device), val_mask[s:s + 64].to(device))
        total += torch.sum((v.float() - (eps - x0)) ** 2).item() / x0[0].numel()
        n += len(x0)
    return total / n


def _try_step(model, bs, res, max_len, vocab, device, loss_fn=None):
    """One forward+backward at batch size bs on random data. loss_fn(x0, ids, mask) -> loss runs the
    real objective (it may do extra no-grad passes); default: one plain forward."""
    x = torch.randn(bs, 3, res, res, device=device)
    ids = torch.randint(1, vocab, (bs, max_len), device=device)
    t = torch.rand(bs, device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = loss_fn(x, ids, ids != 0) if loss_fn else model(x, t, ids, ids != 0).float().pow(2).mean()
    loss.backward()
    torch.cuda.synchronize()


def fit_batch_size(model, bs, res, max_len, vocab, device, log, max_frac=0.85, loss_fn=None):
    """Largest batch size, halving from `bs`, whose forward+backward fits on the
    GPU with headroom (peak <= max_frac of memory) for optimizer state and the
    data pipeline. Avoids an out-of-memory crash on the first real step."""
    total = torch.cuda.get_device_properties(device).total_memory
    while bs > 1:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            _try_step(model, bs, res, max_len, vocab, device, loss_fn)
            peak = torch.cuda.max_memory_allocated(device)
            ok = peak <= max_frac * total
            log(f"batch {bs}: forward+backward peak {peak / 1e9:.1f} / {total / 1e9:.1f} GB{'' if ok else ' (too close to the limit)'}")
        except torch.cuda.OutOfMemoryError:
            ok = False
            log(f"batch {bs}: out of memory")
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        if ok:
            return bs
        bs //= 2
    return 1


def save_grid(images, path, cols=4):
    from PIL import Image
    n, h, w, _ = images.shape
    rows = math.ceil(n / cols)
    grid = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for i, im in enumerate(images):
        grid[(i // cols) * h:(i // cols + 1) * h, (i % cols) * w:(i % cols + 1) * w] = im
    Image.fromarray(grid).save(path)


def init_from(model, spec, log):
    """Warm start from another run's checkpoint: spec = {"path": .../ckpt_last.pt or ema_<k>.pt,
    "ema": "0.9999" (default: slowest EMA in the file; "model" = raw weights)}. New modules (the
    shortcut d / w embeddings) keep their zero-initialised outputs, so the warm-started model
    computes exactly the source model's function at the start."""
    ck = torch.load(spec["path"], map_location="cpu", weights_only=False)
    which = spec.get("ema") or max(ck["ema"], key=float)
    state = ck["model"] if which == "model" else ck["ema"][str(which)]
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed = ("unet.d_mlp.", "unet.w_mlp.")
    bad = [k for k in missing if not k.startswith(allowed)]
    if bad or unexpected:
        raise SystemExit(f"init_from {spec['path']}: missing {bad[:5]} unexpected {list(unexpected)[:5]}")
    log(f"initialised from {spec['path']} ({which}, step {ck.get('step')}); new: {sorted({k.split('.')[1] for k in missing})}")


def train(cfg, log=None, max_steps=None):
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "samples").mkdir(exist_ok=True)
    log = log or Log(out)
    tc = cfg["train"]
    torch.manual_seed(tc["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    tok_src = Path(cfg["packed_dir"]) / "tokenizer.json"
    if not (out / "tokenizer.json").exists():
        shutil.copy2(tok_src, out / "tokenizer.json")
    (out / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    tok = TextTokenizer(out / "tokenizer.json", cfg["text"]["max_len"])

    weights = action_weights(read_meta(Path(cfg["packed_dir"]) / "train_meta.jsonl"), cfg["data"]["action_alpha"])
    # whole training set on the GPU, loaded before the batch-size check so its memory is counted
    batches = DeviceBatches(cfg["packed_dir"], "train", cfg["data"]["caption_type_probs"], weights,
                            tc["batch_size"], device, cfg["data"]["hflip"], tc["seed"])
    log(f"training images on {device}: {tuple(batches.images.shape)}")
    val = PackedDataset(cfg["packed_dir"], "val", {"short": 1.0}, hflip=False)
    n_val = min(tc.get("val_images", 512), len(val))
    val_x = torch.stack([val[i][0] for i in range(n_val)])
    val_ids, val_mask = tok([val.meta[i]["captions"]["short"][0] for i in range(n_val)])

    method = cfg.get("method", "flow")
    if method not in ("flow", "ism"):
        raise SystemExit(f"unknown method {method!r}")
    model = build_model(cfg, tok.vocab_size).to(device)
    pb = param_breakdown(model)
    log(f"method {method} | params: text {pb['text_encoder'] / 1e6:.2f}M + unet {pb['unet'] / 1e6:.2f}M = {pb['total'] / 1e6:.2f}M")
    if pb["total"] >= 50_000_000:
        raise SystemExit("model has >= 50M parameters")
    ckpt_path = out / "ckpt_last.pt"
    if cfg.get("init_from") and not ckpt_path.exists():
        init_from(model, cfg["init_from"], log)
    emas = {d: copy.deepcopy(model).eval().requires_grad_(False) for d in tc["ema_decays"]}
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], betas=tuple(tc["betas"]),
                            weight_decay=tc["weight_decay"], fused=device.type == "cuda")
    null_ids, null_mask = tok([""])
    ic = cfg.get("ism", {})
    levels = cfg["unet"].get("step_levels", 7)
    guidance_start = int(ic.get("guidance_start", 0))
    if method == "ism":
        target_decay = float(ic["target_ema"])
        if target_decay not in emas:
            raise SystemExit(f"ism.target_ema {target_decay} must be one of train.ema_decays {tc['ema_decays']}")
        guid_decay = float(ic.get("guid_ema", 0.9999))
        if guid_decay not in emas:
            raise SystemExit(f"ism.guid_ema {guid_decay} must be one of train.ema_decays {tc['ema_decays']}")
        guid_model = emas[guid_decay]
        log(f"iSM: sc_frac {ic['sc_frac']} | w in [0, {ic['w_max']}] step {ic['w_step']} guided_frac "
            f"{ic.get('guided_frac', 0.5)} | guidance from step {guidance_start} (gap from EMA {guid_decay}) | "
            f"t_interval {ic['t_interval']} | target EMA {target_decay} | wavelet {ic.get('wavelet')} | "
            f"OT pool {ic.get('ot_pool', 0)} | levels {levels}")

    def compute_loss(f, f_target, x0, ids, mask, eps=None, has_text=None, guidance_on=True):
        if method == "flow":
            return flow_loss(f, x0, ids, mask, tc["t"]), {}
        eps = torch.randn_like(x0) if eps is None else eps
        has_text = mask.sum(1) > 2 if has_text is None else has_text  # more than [BOS][EOS]
        return ism_loss(f, f_target, x0, eps, ids, mask, null_ids.to(device), null_mask.to(device), has_text,
                        ic, tc["t"], levels, guid_model=guid_model if method == "ism" else None,
                        guidance_on=guidance_on)

    if device.type == "cuda":
        probe = None
        if method == "ism":
            probe = lambda x, i, m: compute_loss(model, emas[target_decay], x, i, m)[0]  # noqa: E731
        bs = fit_batch_size(model, tc["batch_size"], cfg["res"], cfg["text"]["max_len"], tok.vocab_size, device, log,
                            loss_fn=probe)
        if bs != tc["batch_size"]:
            log(f"batch size {tc['batch_size']} does not fit; using {bs}")
            tc["batch_size"] = bs
            (out / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    batches.batch_size = tc["batch_size"]
    data = OTBatches(batches, ic.get("ot_pool", 0)) if method == "ism" else None
    step = 0
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        for d, e in emas.items():
            e.load_state_dict(ck["ema"][str(d)])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        # map_location=device moved this to the GPU too; the CPU generator needs a CPU ByteTensor
        torch.set_rng_state(ck["rng_cpu"].cpu())
        log(f"resumed from step {step}")

    target = emas[target_decay] if method == "ism" else None
    fwd, fwd_target = model, target
    if tc.get("compile") and device.type == "cuda":
        try:
            fwd = torch.compile(model)
            fwd_target = torch.compile(target) if target is not None else None
        except Exception as e:  # noqa: BLE001
            log(f"torch.compile unavailable ({e}); running eager")
            fwd, fwd_target = model, target
    params = [p for p in model.parameters()]
    ema_params = {d: [p for p in e.parameters()] for d, e in emas.items()}
    prompts_file = REPO / cfg.get("prompts_file", "prompts/ta_style_prompts.txt")
    grid_prompts = [p.strip() for p in prompts_file.read_text(encoding="utf-8").splitlines()
                    if p.strip() and not p.startswith("#")][:16]
    (out / "samples" / "prompts.txt").write_text("\n".join(grid_prompts), encoding="utf-8")

    def checkpoint():
        save_atomic({"step": step, "model": model.state_dict(), "opt": opt.state_dict(),
                     "ema": {str(d): e.state_dict() for d, e in emas.items()},
                     "rng_cpu": torch.get_rng_state(), "vocab_size": tok.vocab_size}, ckpt_path)

    t_start, t_log, loss_acc, n_acc = time.time(), time.time(), 0.0, 0
    part_acc = {}
    end = tc["total_steps"] if max_steps is None else min(tc["total_steps"], step + max_steps)
    model.train()
    while step < end:
        if data is not None:
            x0, caps, eps = next(data)
        else:
            (x0, caps), eps = next(batches), None
        caps = ["" if np.random.random() < tc["p_uncond"] else c for c in caps]
        has_text = torch.tensor([bool(c) for c in caps], device=device)
        ids, mask = tok(caps)
        x0, ids, mask = x0.to(device, non_blocking=True), ids.to(device), mask.to(device)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, tc)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            try:
                loss, parts = compute_loss(fwd, fwd_target, x0, ids, mask, eps, has_text, guidance_on=step >= guidance_start)
            except Exception as e:  # noqa: BLE001 - torch.compile errors surface on the first call
                if fwd is model:
                    raise
                log(f"compiled model failed ({type(e).__name__}: {str(e)[:200]}); continuing eager")
                fwd, fwd_target = model, target
                loss, parts = compute_loss(fwd, fwd_target, x0, ids, mask, eps, has_text, guidance_on=step >= guidance_start)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(params, tc["grad_clip"])
        opt.step()
        for d in emas:
            ema_update(ema_params[d], params, d)
        step += 1
        loss_acc += loss.item()
        n_acc += 1
        for k, v in parts.items():
            if math.isfinite(v):
                a = part_acc.setdefault(k, [0.0, 0])
                a[0], a[1] = a[0] + v, a[1] + 1
        if not math.isfinite(loss.item()):
            raise RuntimeError(f"non-finite loss at step {step}")

        if step % tc["log_every"] == 0:
            now = time.time()
            dt, t_log = now - t_log, now  # reset before writing: log I/O counts toward the next interval
            rec = {"step": step, "loss": loss_acc / n_acc, "lr": lr_at(step, tc), "grad_norm": float(gnorm),
                   "img_per_s": n_acc * tc["batch_size"] / dt, "hours": (time.time() - t_start) / 3600}
            rec.update({f"loss_{k}": v / n for k, (v, n) in part_acc.items() if n})
            with open(out / "metrics.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            extra = " ".join(f"{k} {rec[f'loss_{k}']:.4f}" for k in ("fm", "guid", "sc") if f"loss_{k}" in rec)
            log(f"step {step} loss {rec['loss']:.4f} {extra + ' ' if extra else ''}gnorm {rec['grad_norm']:.2f} "
                f"{rec['img_per_s']:.0f} img/s")
            loss_acc, n_acc, part_acc = 0.0, 0, {}
        if step % tc["val_every"] == 0 or step == end:
            ema = ema_for(emas, step)
            vl = {"raw": val_loss(model.eval(), val_x, val_ids, val_mask, tc["t"], device),
                  "ema": val_loss(ema, val_x, val_ids, val_mask, tc["t"], device)}
            model.train()
            with open(out / "metrics.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step, "val_loss": vl}) + "\n")
            log(f"step {step} val loss raw {vl['raw']:.4f} ema {vl['ema']:.4f}")
        if step % tc["sample_every"] == 0 or step == end:
            ema = ema_for(emas, step)
            ids_p, mask_p = tok(grid_prompts)
            sc = cfg["sample"]
            if sc.get("family", "flow") == "shortcut":
                for n in sc.get("grid_steps", [sc["steps"]]):  # same noise for every step count
                    g = torch.Generator(device=device).manual_seed(0)
                    imgs = sample_shortcut(ema, ids_p.to(device), mask_p.to(device), steps=n, omega=sc["omega"],
                                           levels=levels, shift=sc["shift"], size=cfg["res"], generator=g)
                    save_grid(to_uint8(imgs), out / "samples" / f"step_{step:07d}_n{n}.png")
            else:
                g = torch.Generator(device=device).manual_seed(0)
                imgs = sample(ema, ids_p.to(device), mask_p.to(device), null_ids.to(device), null_mask.to(device),
                              steps=sc["steps"], cfg=sc["cfg"], shift=sc["shift"], size=cfg["res"],
                              method=sc["method"], generator=g)
                save_grid(to_uint8(imgs), out / "samples" / f"step_{step:07d}.png")
        if step % tc["ckpt_every"] == 0 or step == end:
            checkpoint()
        if step % tc["keep_every"] == 0:
            save_atomic({"step": step, "ema": {str(d): e.state_dict() for d, e in emas.items()},
                         "vocab_size": tok.vocab_size}, out / f"ema_{step:07d}.pt")
        if (time.time() - t_start) / 3600 > tc["max_hours"]:
            checkpoint()
            log(f"time limit {tc['max_hours']} h reached at step {step}; checkpoint saved, resubmit to continue")
            return step
    checkpoint()
    log(f"finished at step {step}")
    return step


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", action="store_true", help="300 steps, small batch, out_dir suffixed _smoke")
    args = ap.parse_args(argv)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.smoke:
        cfg = smoke_overrides(cfg)
    train(cfg)


if __name__ == "__main__":
    main()
