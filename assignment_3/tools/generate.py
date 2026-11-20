"""Generate images from a text prompt on the command line, report latency and file locations.

Default model: the min-SNR RF run at 200k steps (prajna_checkpoints/ema_0200000.pt, EMA 0.9999),
sampled with its own settings (28 Euler steps, CFG 4 = 56 NFE). The first call exports the
checkpoint once to a cache dir (bf16 EMA weights, the same files test.py loads); later calls
reuse it.

Examples (from assignment_3/):
  python tools/generate.py "a golden retriever puppy playing in the snow"
  python tools/generate.py "a husky on a beach" "a pug wearing a hat" --n 4 --seed 7
  python tools/generate.py "a corgi" --steps 8 --cfg 1                       # fewer steps / no CFG
  python tools/generate.py "a corgi" --model /janaki/common/rishiraj/gnr650_assignment3/runs/ism128_scratch_v2 \\
      --ckpt ckpt_last.pt --steps 4 --omega 3.5                              # iSM, 4 steps

Latency: one untimed warm-up generation first (CUDA init, kernel selection), then every image is
generated and timed on its own (batch 1). The model is loaded once and timed separately.
Images go to outputs/cli/<time>_<prompt>_s<seed>.png.
"""

from __future__ import annotations

import argparse
import re
import shutil
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

ROOT = Path("/janaki/common/rishiraj/gnr650_assignment3")
DEFAULT_MODEL = ROOT / "eval" / "wrapped" / "prajna_minsnr"  # run-dir layout over prajna_checkpoints/
DEFAULT_CKPT = "ema_0200000.pt"
DEFAULT_EMA = 0.9999
EXPORT_CACHE = ROOT / "eval" / "exported"
DEFAULT_OUT = REPO / "outputs" / "cli"


def slug(text, n=40):
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s[:n].rstrip("_") or "prompt"


def resolve_checkpoint(model, ckpt, ema):
    """-> exported checkpoint dir (model.pt + config.json + tokenizer.json). A run dir is exported
    once into EXPORT_CACHE and reused; the export is written to a temp dir and renamed, so an
    interrupted export never leaves a half-written cache."""
    model = Path(model)
    if (model / "model.pt").exists():
        return model
    if not (model / ckpt).exists():
        raise SystemExit(f"{model}: neither an exported checkpoint (model.pt) nor a run dir with {ckpt}")
    tag = f"{model.name}_{Path(ckpt).stem}_ema{ema if ema is not None else 'slowest'}"
    cache = EXPORT_CACHE / tag
    src = (model / ckpt).resolve()
    if (cache / "model.pt").exists() and (cache / "model.pt").stat().st_mtime >= src.stat().st_mtime:
        return cache
    from t2i.export import export
    print(f"[generate] exporting {model / ckpt} (EMA {ema}) -> {cache}  (once)", flush=True)
    tmp = cache.with_name(cache.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    export(model, tmp, ema, ckpt)
    shutil.rmtree(cache, ignore_errors=True)
    tmp.rename(cache)
    return cache


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", nargs="+", help="one or more prompts (quote each one)")
    ap.add_argument("--n", type=int, default=1, help="images per prompt (seeds seed, seed+1, ...)")
    ap.add_argument("--seed", type=int, default=None, help="default: random (printed, so it can be reused)")
    ap.add_argument("--model", default=str(DEFAULT_MODEL), help="exported checkpoint dir or training run dir")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT, help="checkpoint file inside a run dir")
    ap.add_argument("--ema", type=float, default=DEFAULT_EMA, help="EMA decay (run dir only)")
    ap.add_argument("--steps", type=int, default=None, help="sampler steps (default: the checkpoint's)")
    ap.add_argument("--cfg", type=float, default=None, help="RF models: CFG scale (1 = off)")
    ap.add_argument("--omega", type=float, default=None, help="iSM models: guidance scale, trained range 0-3.5")
    ap.add_argument("--method", default=None, choices=["euler", "heun"], help="RF models: ODE solver")
    ap.add_argument("--shift", type=float, default=None, help="time-schedule shift")
    ap.add_argument("--warmup", type=int, default=1, help="untimed warm-up generations before timing")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    args = ap.parse_args(argv)

    import random

    import torch
    from PIL import Image

    from t2i.evalutil import check_setting, nfe_per_image
    from t2i.inference import Generator

    if args.n < 1:
        raise SystemExit("--n must be >= 1")
    seed = args.seed if args.seed is not None else random.randrange(1_000_000)
    overrides = {k: v for k, v in (("steps", args.steps), ("cfg", args.cfg), ("omega", args.omega),
                                   ("method", args.method), ("shift", args.shift)) if v is not None}

    t0 = time.perf_counter()
    ckpt_dir = resolve_checkpoint(args.model, args.ckpt, args.ema)
    gen = Generator(ckpt_dir, device=args.device)
    sync = torch.cuda.synchronize if gen.device.type == "cuda" else (lambda: None)
    sync()
    load_s = time.perf_counter() - t0

    try:
        check_setting(overrides, gen.cfg["sample"])
    except ValueError as e:
        raise SystemExit(f"{e}\n(--cfg/--method are for RF models, --omega for iSM models)")
    sc = {**gen.cfg["sample"], **overrides}
    if sc.get("family") == "shortcut" and float(sc["omega"]) > 3.5:
        print(f"[generate] WARNING: omega {sc['omega']} is outside the trained range 0-3.5", flush=True)
    src = gen.cfg.get("source", {})
    dev_name = torch.cuda.get_device_name(gen.device) if gen.device.type == "cuda" else "cpu"
    shown = {k: v for k, v in sc.items() if k != "family"}
    print(f"model    {Path(src.get('run_dir', ckpt_dir)).name} | {src.get('checkpoint', 'model.pt')} | "
          f"step {src.get('step', '?')} | EMA {src.get('ema', '?')} | {sum(p.numel() for p in gen.model.parameters()) / 1e6:.2f}M params")
    print(f"sampler  {sc.get('family', 'flow')} {shown} | NFE/image {nfe_per_image(sc)}")
    print(f"device   {dev_name} | model load {load_s:.2f} s")

    for _ in range(max(args.warmup, 0)):
        gen([args.prompt[0]], [seed], **overrides)
    sync()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    lat, saved = [], []
    for prompt in args.prompt:
        print(f"\nprompt   \"{prompt}\"")
        for i in range(args.n):
            s = seed + i
            sync()
            t = time.perf_counter()
            img = gen([prompt], [s], **overrides)[0]  # returns host arrays, so the GPU work is done
            sync()
            dt = time.perf_counter() - t
            lat.append(dt)
            path = out / f"{stamp}_{slug(prompt)}_s{s}.png"
            Image.fromarray(img).save(path)
            saved.append(path)
            print(f"  seed {s:<8d} {dt * 1000:8.1f} ms   -> {path}")

    print(f"\nlatency  {len(lat)} image(s), batch 1: median {statistics.median(lat) * 1000:.1f} ms | "
          f"min {min(lat) * 1000:.1f} ms | max {max(lat) * 1000:.1f} ms | total {sum(lat):.2f} s "
          f"(excl. model load and {args.warmup} warm-up)")
    print(f"saved    {len(saved)} file(s) in {out}")
    print(f"reuse    --seed {seed}")


if __name__ == "__main__":
    main()
