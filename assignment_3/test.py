"""Generate one image per prompt.

    python test.py --test-prompts <absolute path to csv> --output-dir <directory>

The CSV has a header `id,prompt`; the image for id K is saved as
<output-dir>/image_K.png. Prompts may contain commas (quoted or not).
Model: from-scratch text encoder + pixel U-Net (see t2i/), checkpoint in
checkpoints/final/ (fetched by setup.bash if not in the repo).
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))


def read_prompts(path):
    """-> list of (id, prompt). Tolerates a BOM, blank lines, quoting, a missing
    header, and unquoted commas inside the prompt (everything after the first
    comma is the prompt)."""
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    out, seen = [], set()
    for k, rec in enumerate(csv.reader(text.splitlines())):
        if not rec or not "".join(rec).strip():
            continue
        pid = rec[0].strip()
        prompt = ",".join(rec[1:]).strip().strip('"').strip()
        if k == 0 and pid.lower() == "id":
            continue
        if not pid:
            continue
        if pid in seen:
            print(f"warning: duplicate id {pid}; the later prompt overwrites image_{pid}.png", flush=True)
        seen.add(pid)
        out.append((pid, prompt))
    return out


def seed_for(pid):
    return int(pid) if pid.isdigit() else zlib.crc32(pid.encode())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-prompts", required=True, help="absolute path to the prompts CSV")
    ap.add_argument("--output-dir", required=True, help="directory for image_<id>.png")
    ap.add_argument("--checkpoint-dir", default=str(REPO / "checkpoints" / "final"))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--steps", type=int, default=None, help="override sampler steps")
    ap.add_argument("--cfg", type=float, default=None, help="override guidance scale")
    ap.add_argument("--method", choices=("euler", "midpoint", "heun", "rk4"), default=None,
                    help="override ODE solver")
    ap.add_argument("--time-schedule", choices=("linear", "edm"), default=None)
    args = ap.parse_args(argv)

    import torch
    from PIL import Image
    from t2i.inference import Generator

    ckpt = Path(args.checkpoint_dir)
    if not (ckpt / "model.pt").exists():
        sys.exit(f"checkpoint not found at {ckpt}/model.pt; run `bash setup.bash` first")
    prompts = read_prompts(args.test_prompts)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not prompts:
        print("no prompts in the CSV; nothing to do")
        return 0

    t0 = time.time()
    gen = Generator(ckpt)
    overrides = {k: v for k, v in
                 (("steps", args.steps), ("cfg", args.cfg), ("method", args.method),
                  ("time_schedule", args.time_schedule)) if v is not None}
    print(f"device {gen.device} | params {gen.params()['total'] / 1e6:.2f}M | {len(prompts)} prompts | "
          f"model load {time.time() - t0:.1f}s | {gen.weights_info}", flush=True)

    t_gen = time.time()
    for s in range(0, len(prompts), args.batch_size):
        chunk = prompts[s:s + args.batch_size]
        images = gen([p for _, p in chunk], [seed_for(i) for i, _ in chunk], **overrides)
        for (pid, _), img in zip(chunk, images):
            Image.fromarray(img).save(out_dir / f"image_{pid}.png")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    dt = time.time() - t_gen
    print(f"generated {len(prompts)} images in {dt:.1f}s ({dt / len(prompts):.3f} s/image) -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
