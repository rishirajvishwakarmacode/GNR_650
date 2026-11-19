"""Batch-1 generation latency of one model under several sampler settings, e.g. the
baseline at 28 Euler steps with CFG against iSM at 1, 2 and 4 steps.

    python tools/latency_compare.py --model <run dir | exported checkpoint> --name unet128_v1 \
        --setting steps=28,cfg=4 --setting steps=4,cfg=1 --out <latency.jsonl>
    python tools/latency_compare.py --config configs/t2i_unet128.json --setting steps=28,cfg=4   # random weights

Timed the way the grader experiences one image: tokenise -> text encoder -> all sampler
steps -> uint8 on the host. Batch size 1, after warm-up, CUDA synchronised. Speed does not
depend on the weights, so --config (random weights) works before training ends.
Per setting it also reports the per-image time in a batch of 16 and peak VRAM.

Only anandi (L40S) and mangala (RTX PRO 6000) are available, and both are much faster than
the grader's RTX 5060 (8 GB). Report the margin under 1 s and the NFE count, not just the
absolute time.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

PROMPTS = ["a dog sitting on a bench", "a dog trying to catch a ball while in air", "a dog running down the street"]


def time_setting(gen, setting, n, warmup):
    import torch
    cuda = gen.device.type == "cuda"
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    for i in range(warmup):
        gen([PROMPTS[i % 3]], [i], **setting)
    sync()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(n):
        sync()
        t0 = time.perf_counter()
        gen([PROMPTS[i % 3]], [1000 + i], **setting)
        sync()
        times.append(time.perf_counter() - t0)
    sync()
    t0 = time.perf_counter()
    gen([PROMPTS[i % 3] for i in range(16)], list(range(16)), **setting)
    sync()
    batch16 = (time.perf_counter() - t0) / 16
    s = sorted(times)
    return {"batch1_s": {"median": round(statistics.median(times), 4), "p90": round(s[int(0.9 * (len(s) - 1))], 4),
                         "max": round(s[-1], 4), "n": n},
            "batch16_s_per_image": round(batch16, 4),
            "peak_vram_GB": round(torch.cuda.max_memory_allocated() / 1e9, 3) if cuda else None}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--model", help="training run dir (ckpt_last.pt) or exported checkpoint dir (model.pt)")
    g.add_argument("--config", help="training config: random weights of that architecture")
    ap.add_argument("--name", default=None)
    ap.add_argument("--ema", type=float, default=None, help="run dir only: EMA decay (default: the slowest)")
    ap.add_argument("--ckpt", default="ckpt_last.pt", help="run dir only: checkpoint file name")
    ap.add_argument("--setting", action="append", default=[],
                    help="sampler overrides, e.g. steps=28,cfg=4 (repeatable; default: the checkpoint's own)")
    ap.add_argument("--n", type=int, default=30, help="timed batch-1 calls per setting")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--out", default=None, help="append one JSON row per setting to this file")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    import torch
    from t2i.evalutil import check_setting, nfe_per_image, open_generator, parse_setting, setting_tag
    from t2i.inference import Generator

    settings = [parse_setting(s) for s in args.setting] or [{}]
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        t0 = time.perf_counter()
        if args.config:
            from benchmark_latency import random_checkpoint
            ckdir = Path(tmp) / "random"
            ckdir.mkdir()
            gen, source = Generator(random_checkpoint(args.config, ckdir), device=args.device), {"config": args.config}
            name = args.name or Path(args.config).stem + "_random"
        else:
            gen, source = open_generator(args.model, device=args.device, ema=args.ema, ckpt=args.ckpt,
                                         workdir=Path(tmp) / "export")
            name = args.name or Path(args.model).resolve().name
        load_s = time.perf_counter() - t0  # includes the export step for a run dir
        device = torch.cuda.get_device_name(0) if gen.device.type == "cuda" else "cpu"
        print(f"[latency] {name} | {device} | params {gen.params()['total'] / 1e6:.2f}M | load {load_s:.1f}s", flush=True)
        for setting in settings:
            check_setting(setting, gen.cfg["sample"])
            sc = {**gen.cfg["sample"], **setting}
            row = {"name": name, "setting": setting_tag(setting), "sampler": sc, "nfe": nfe_per_image(sc),
                   **time_setting(gen, setting, args.n, args.warmup),
                   "device": device, "torch": torch.__version__,
                   "params_M": {k: round(v / 1e6, 2) for k, v in gen.params().items()},
                   "load_s": round(load_s, 2), "source": source}
            rows.append(row)
            print(json.dumps(row), flush=True)
            if args.out:
                Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                with open(args.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")

    print(f"\n{'model':<22}{'setting':<22}{'NFE':>5}{'b1 median s':>13}{'b1 p90 s':>10}{'b16 s/img':>11}{'VRAM GB':>9}")
    for r in rows:
        print(f"{r['name']:<22}{r['setting']:<22}{r['nfe']:>5}{r['batch1_s']['median']:13.4f}"
              f"{r['batch1_s']['p90']:10.4f}{r['batch16_s_per_image']:11.4f}{str(r['peak_vram_GB']):>9}")
    return rows


if __name__ == "__main__":
    main()
