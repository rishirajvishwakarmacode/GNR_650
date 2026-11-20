"""Generate one image per prompt.

    python test.py --test-prompts <absolute path to csv> --output-dir <directory>

The CSV has a header `id,prompt`; the image for id K is saved as
<output-dir>/image_K.png. Prompts may contain commas (quoted or not).
Model: from-scratch text encoder + pixel U-Net (see t2i/). On the first run every
file of the Hugging Face repo HF_REPO_ID (model.pt, config.json, tokenizer.json,
metrics.json, ...) is downloaded into checkpoints/; later runs reuse it.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

HF_REPO_ID = "RishirajVishwakarma/GNR_650_assignment3"   # <-- set this to your Hugging Face model repo
HF_REVISION = "main"
REQUIRED_FILES = ("model.pt", "config.json", "tokenizer.json")   # what Generator needs


def _auth(token):
    return {"Authorization": f"Bearer {token}"} if token else {}


def _repo_files(repo_id, revision, token):
    """List every file in the HF model repo (public Hub API, no huggingface_hub needed)."""
    import json
    import urllib.request
    url = f"https://huggingface.co/api/models/{repo_id}/revision/{revision}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=_auth(token)), timeout=60) as r:
        info = json.load(r)
    return [s["rfilename"] for s in info.get("siblings", [])]


def _download_file(repo_id, filename, revision, dest_dir, token):
    """Plain HTTPS download of one repo file to dest_dir/filename (sub-folders kept)."""
    import urllib.request
    dest = dest_dir / filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{repo_id}/resolve/{revision}/{filename}"
    tmp = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers=_auth(token)), timeout=60) as r, \
            open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)  # never leaves a half-written file behind


def ensure_checkpoint(ckpt_dir, repo_id, revision, force=False):
    """Download every file of the HF repo into ckpt_dir (created if needed). Skipped when the
    required files are already there, unless force=True. Uses huggingface_hub.snapshot_download
    when installed, else the Hub's HTTP API. 5 attempts with back-off."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if not force and all((ckpt_dir / f).exists() for f in REQUIRED_FILES):
        print(f"checkpoint found in {ckpt_dir}; skipping download (--force-download to refresh)", flush=True)
        return
    if "<" in repo_id:
        sys.exit("set HF_REPO_ID in test.py (or pass --hf-repo) to the Hugging Face repo with the checkpoint")
    token = os.environ.get("HF_TOKEN")  # only needed for a private repo
    print(f"downloading all files of huggingface.co/{repo_id} ({revision}) -> {ckpt_dir}", flush=True)
    for attempt in range(1, 6):
        try:
            try:
                from huggingface_hub import snapshot_download
                snapshot_download(repo_id=repo_id, revision=revision, local_dir=str(ckpt_dir),
                                  token=token, force_download=force)
            except ImportError:
                for name in _repo_files(repo_id, revision, token):
                    if force or not (ckpt_dir / name).exists():
                        print(f"  {name}", flush=True)
                        _download_file(repo_id, name, revision, ckpt_dir, token)
            break
        except Exception as e:  # network hiccup, rate limit, ...
            print(f"  attempt {attempt} failed: {e}", flush=True)
            time.sleep(5 * attempt)
    else:
        sys.exit(f"could not download the checkpoint from {repo_id}")
    print("checkpoint files: " + ", ".join(sorted(p.name for p in ckpt_dir.iterdir() if p.is_file())), flush=True)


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
    ap.add_argument("--checkpoint-dir", default=str(REPO / "checkpoints"))
    ap.add_argument("--hf-repo", default=HF_REPO_ID, help="Hugging Face repo with the checkpoint files")
    ap.add_argument("--hf-revision", default=HF_REVISION, help="branch, tag or commit of the HF repo")
    ap.add_argument("--no-download", action="store_true", help="use checkpoint-dir as is (offline)")
    ap.add_argument("--force-download", action="store_true", help="re-download even if the files exist")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--steps", type=int, default=None, help="override sampler steps")
    ap.add_argument("--cfg", type=float, default=None, help="override guidance scale")
    ap.add_argument("--method", choices=("euler", "midpoint", "heun", "rk4"), default=None,
                    help="override ODE solver")
    ap.add_argument("--time-schedule", choices=("linear", "edm"), default=None)
    args = ap.parse_args(argv)

    ckpt = Path(args.checkpoint_dir)
    if not args.no_download:
        ensure_checkpoint(ckpt, args.hf_repo, args.hf_revision, force=args.force_download)
    for name in REQUIRED_FILES:
        if not (ckpt / name).exists():
            sys.exit(f"checkpoint file missing: {ckpt / name}")

    import torch
    from PIL import Image
    from t2i.inference import Generator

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
