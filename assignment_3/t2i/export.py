"""Export a training run to the submission checkpoint directory.

    python -m t2i.export --run-dir <out_dir> --out checkpoints/final [--ema 0.9999] [--from ema_0100000.pt]

Writes config.json (model + sampling settings), tokenizer.json and model.pt
(EMA weights in bf16, ~2 bytes/parameter).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "t2i"

from .model import build_model, param_breakdown


def export(run_dir, out, ema=None, ckpt_name="ckpt_last.pt", sample_overrides=None):
    run_dir, out = Path(run_dir), Path(out)
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    ck = torch.load(run_dir / ckpt_name, map_location="cpu", weights_only=False)
    decay = str(ema) if ema is not None else max(ck["ema"], key=float)
    state = ck["ema"][decay]
    model = build_model(cfg, ck["vocab_size"])
    model.load_state_dict(state)  # validates shapes before anything is written
    out.mkdir(parents=True, exist_ok=True)
    keep = {k: cfg[k] for k in ("res", "text", "unet", "sample")}
    keep["sample"] = {**keep["sample"], **(sample_overrides or {})}
    keep["source"] = {"run_dir": str(run_dir), "checkpoint": ckpt_name, "step": ck["step"], "ema": decay,
                      "params": param_breakdown(model)}
    torch.save({k: v.to(torch.bfloat16) for k, v in state.items()}, out / "model.pt")
    shutil.copy2(run_dir / "tokenizer.json", out / "tokenizer.json")
    (out / "config.json").write_text(json.dumps(keep, indent=1), encoding="utf-8")
    return keep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ema", type=float, default=None, help="EMA decay to export (default: slowest)")
    ap.add_argument("--from", dest="ckpt", default="ckpt_last.pt", help="checkpoint file in run-dir")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--cfg", type=float, default=None)
    ap.add_argument("--method", choices=("euler", "midpoint", "heun", "rk4"), default=None)
    ap.add_argument("--time-schedule", choices=("linear", "edm"), default=None)
    args = ap.parse_args(argv)
    ov = {k: v for k, v in (
        ("steps", args.steps), ("cfg", args.cfg), ("method", args.method),
        ("time_schedule", args.time_schedule),
    ) if v is not None}
    print(json.dumps(export(args.run_dir, args.out, args.ema, args.ckpt, ov)["source"], indent=1))


if __name__ == "__main__":
    main()
