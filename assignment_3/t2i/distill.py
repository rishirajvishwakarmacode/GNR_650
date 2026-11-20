"""Distill two teacher ODE steps into one student step.

Run after the base model has converged:

    python -m t2i.distill --teacher-run <base out_dir> --out-dir <distilled out_dir>

The student starts from the teacher EMA weights. For each training example it
matches the average velocity of two deterministic teacher Euler transitions.
One stage therefore halves the configured sampling steps while retaining the
same architecture, tokenizer, classifier-free guidance, and export format.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from .data import DeviceBatches, action_weights, read_meta
from .flow import loss_weights, make_noisy, schedule
from .model import build_model, param_breakdown
from .tokenizer import TextTokenizer
from .train import Log, ema_update, lr_at, save_atomic


@torch.no_grad()
def two_step_target(teacher, xt, ids, mask, t0, tm, t1):
    """Average velocity whose one Euler step reaches the two-step teacher target."""
    tokens, pooled = teacher.encode_text(ids, mask)
    text = (tokens, pooled, mask)
    shape = (-1,) + (1,) * (xt.ndim - 1)
    with torch.autocast(xt.device.type, dtype=torch.bfloat16, enabled=xt.device.type == "cuda"):
        v0 = teacher(xt, t0, text=text).float()
        x_mid = xt + (tm - t0).reshape(shape) * v0
        vm = teacher(x_mid, tm, text=text).float()
    x_end = x_mid + (t1 - tm).reshape(shape) * vm
    return (x_end - xt) / (t1 - t0).reshape(shape)


def distill(teacher_run, out_dir, overrides=None, log=None, max_steps=None):
    teacher_run, out = Path(teacher_run), Path(out_dir)
    cfg = json.loads((teacher_run / "config.json").read_text(encoding="utf-8"))
    dc = {**cfg.get("distill", {}), **(overrides or {})}
    required = ("teacher_steps", "student_steps", "total_steps", "lr")
    missing = [key for key in required if key not in dc]
    if missing:
        raise ValueError(f"missing distill settings: {', '.join(missing)}")
    if dc["teacher_steps"] != 2 * dc["student_steps"]:
        raise ValueError("teacher_steps must equal 2 * student_steps for one progressive stage")

    out.mkdir(parents=True, exist_ok=True)
    log = log or Log(out)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(dc.get("seed", cfg["train"]["seed"]))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    shutil.copy2(teacher_run / "tokenizer.json", out / "tokenizer.json")
    tok = TextTokenizer(out / "tokenizer.json", cfg["text"]["max_len"])
    teacher_ckpt = torch.load(
        teacher_run / dc.get("teacher_checkpoint", "ckpt_last.pt"),
        map_location=device, weights_only=False,
    )
    decay = str(dc.get("teacher_ema", max(teacher_ckpt["ema"], key=float)))
    teacher = build_model(cfg, tok.vocab_size).to(device).eval().requires_grad_(False)
    teacher.load_state_dict(teacher_ckpt["ema"][decay])
    student = copy.deepcopy(teacher).train().requires_grad_(True)
    ema_decay = float(dc.get("ema_decay", 0.9999))
    ema = copy.deepcopy(student).eval().requires_grad_(False)

    pb = param_breakdown(student)
    if pb["total"] >= 50_000_000:
        raise SystemExit("student has >= 50M parameters")
    log(f"teacher step {teacher_ckpt['step']} EMA {decay}; student params {pb['total'] / 1e6:.2f}M")

    weights = action_weights(
        read_meta(Path(cfg["packed_dir"]) / "train_meta.jsonl"),
        cfg["data"]["action_alpha"],
    )
    batches = DeviceBatches(
        cfg["packed_dir"], "train", cfg["data"]["caption_type_probs"], weights,
        dc.get("batch_size", cfg["train"]["batch_size"]), device,
        cfg["data"]["hflip"], dc.get("seed", cfg["train"]["seed"]),
    )
    opt = torch.optim.AdamW(
        student.parameters(), lr=dc["lr"],
        betas=tuple(dc.get("betas", cfg["train"]["betas"])),
        weight_decay=dc.get("weight_decay", cfg["train"]["weight_decay"]),
        fused=device.type == "cuda",
    )

    distilled_cfg = copy.deepcopy(cfg)
    distilled_cfg["out_dir"] = str(out)
    distilled_cfg["sample"]["steps"] = dc["student_steps"]
    distilled_cfg["distillation"] = {
        **dc, "teacher_run": str(teacher_run),
        "teacher_checkpoint": dc.get("teacher_checkpoint", "ckpt_last.pt"), "teacher_ema": decay,
    }
    next_stage = copy.deepcopy(dc)
    next_stage["teacher_steps"] = dc["student_steps"]
    next_stage["student_steps"] = max(1, dc["student_steps"] // 2)
    distilled_cfg["distill"] = next_stage
    (out / "config.json").write_text(json.dumps(distilled_cfg, indent=1), encoding="utf-8")

    step = 0
    ckpt_path = out / "ckpt_last.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        student.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"][str(ema_decay)])
        opt.load_state_dict(ckpt["opt"])
        step = ckpt["step"]
        torch.set_rng_state(ckpt["rng_cpu"].cpu())
        log(f"resumed distillation from step {step}")

    params = list(student.parameters())
    ema_params = list(ema.parameters())
    tc = cfg["train"]
    distill_t_cfg = {**tc["t"], **dc.get("t", {})}
    grid = schedule(dc["teacher_steps"], cfg["sample"]["shift"], device)
    start = time.time()
    loss_acc, n_acc = 0.0, 0
    end = dc["total_steps"] if max_steps is None else min(dc["total_steps"], step + max_steps)

    def checkpoint():
        save_atomic({
            "step": step, "model": student.state_dict(), "opt": opt.state_dict(),
            "ema": {str(ema_decay): ema.state_dict()}, "rng_cpu": torch.get_rng_state(),
            "vocab_size": tok.vocab_size, "distilled_from": str(teacher_run),
        }, ckpt_path)

    while step < end:
        x0, captions = next(batches)
        captions = ["" if np.random.random() < tc["p_uncond"] else caption for caption in captions]
        ids, mask = tok(captions)
        x0, ids, mask = x0.to(device), ids.to(device), mask.to(device)
        interval = torch.randint(dc["student_steps"], (len(x0),), device=device)
        t0, tm, t1 = grid[2 * interval], grid[2 * interval + 1], grid[2 * interval + 2]
        eps = torch.randn_like(x0)
        xt, _ = make_noisy(x0, eps, t0, tc["t"].get("path", "linear"))
        target = two_step_target(teacher, xt, ids, mask, t0, tm, t1)

        for group in opt.param_groups:
            group["lr"] = lr_at(step, {**dc, "warmup_steps": dc.get("warmup_steps", 500)})
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            prediction = student(xt, t0, ids, mask)
        per_example = (prediction.float() - target).square().flatten(1).mean(1)
        objective_weights = loss_weights(
            t0, path=tc["t"].get("path", "linear"),
            weighting=distill_t_cfg.get("weighting", "none"),
            min_snr_gamma=distill_t_cfg.get("min_snr_gamma", 5.0),
            sigmoid_k=distill_t_cfg.get("sigmoid_k", 2.0),
            edm_sigma_data=distill_t_cfg.get("edm_sigma_data", 0.5),
            normalize=distill_t_cfg.get("normalize_weights", False),
        )
        loss = (objective_weights * per_example).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, dc.get("grad_clip", tc["grad_clip"]))
        opt.step()
        ema_update(ema_params, params, ema_decay)
        step += 1
        loss_acc += loss.item()
        n_acc += 1
        if not math.isfinite(loss.item()):
            raise RuntimeError(f"non-finite distillation loss at step {step}")

        if step % dc.get("log_every", tc["log_every"]) == 0:
            log(f"distill step {step} loss {loss_acc / n_acc:.4f} grad {float(grad_norm):.2f}")
            loss_acc, n_acc = 0.0, 0
        if step % dc.get("ckpt_every", tc["ckpt_every"]) == 0:
            checkpoint()
        if (time.time() - start) / 3600 > dc.get("max_hours", tc["max_hours"]):
            checkpoint()
            log(f"distillation time limit reached at step {step}; checkpoint saved")
            return step

    checkpoint()
    log(f"finished distillation at step {step}")
    return step


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher-run", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--teacher-steps", type=int, default=None)
    parser.add_argument("--student-steps", type=int, default=None)
    parser.add_argument("--total-steps", type=int, default=None)
    args = parser.parse_args(argv)
    overrides = {
        key: value for key, value in (
            ("teacher_steps", args.teacher_steps),
            ("student_steps", args.student_steps),
            ("total_steps", args.total_steps),
        ) if value is not None
    }
    distill(args.teacher_run, args.out_dir, overrides)


if __name__ == "__main__":
    main()
