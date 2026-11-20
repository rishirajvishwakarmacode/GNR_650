"""FID, Inception Score and CLIP score of one model under one or more sampler settings.

    python tools/evaluate.py --model <run dir | exported checkpoint> --name unet128_v1 --ema 0.9999 \
        --setting steps=28,cfg=4 --setting steps=4,cfg=1 --out-dir <dir>

Protocol (identical for every model and setting, so rows are comparable):
  * Prompts: one caption from each of N val images, picked from a fixed seeded subset
    (default 5000 of 6129). The caption type is --caption-type, default "short", which is
    the style of the test prompts.
  * FID reference: those same N val images at the training resolution, so prompts and
    reference come from one distribution. The reference statistics are cached in --out-dir.
  * Image i is always generated with seed (seed * 1000003 + i), so models see the same
    prompts and the same noise.
  * Each --setting overrides the checkpoint's sample config, e.g. steps=4,cfg=1 (baseline at
    4 NFE) or steps=4 (iSM). NFE per image is reported (CFG doubles it), so equal-compute
    comparisons can be read straight off the table.

Metric details are in t2i/metrics.py (pure-torch re-implementations, because the env has no
torchvision / scipy / torchmetrics). Use these numbers to compare our own models. FID on 5k images
at 128 px is not comparable to published 50k-image FIDs.

Outputs in --out-dir:
  results.jsonl                    one row per (model, setting), appended
  reference.json                   IS / CLIP score of the real val images (+ train-vs-val FID with --floor)
  grid_<name>_<setting>.png        the first 64 generated images
  ref_val_n<N>_seed<S>_<type>.npz  cached reference statistics
  images/<name>_<setting>/         every image as PNG (--save-images)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from t2i.data import CAPTION_TYPES, read_meta  # noqa: E402

DATA_ROOT = Path("/janaki/common/rishiraj/gnr650_assignment3")
DEFAULT_PACKED = DATA_ROOT / "data" / "packed" / "dogs_v1_128"
DEFAULT_INCEPTION = DATA_ROOT / "eval_weights" / "pt_inception-2015-12-05-6726825d.pth"
DEFAULT_CLIP = DATA_ROOT / "hf_home" / "hub" / "models--openai--clip-vit-large-patch14"


def eval_caption(captions, kind, rng):
    """One caption of type `kind`; falls back to the other types in CAPTION_TYPES order."""
    for t in (kind,) + tuple(x for x in CAPTION_TYPES if x != kind):
        v = captions.get(t)
        if isinstance(v, list):
            v = [s for s in v if s]
        if v:
            return rng.choice(v) if isinstance(v, list) else v
    return ""


def eval_subset(packed_dir, n, seed, kind):
    """-> (val indices (n,), prompts list). The subset and captions depend only on (n, seed, kind)."""
    meta = read_meta(Path(packed_dir) / "val_meta.jsonl")
    idx = np.random.default_rng(seed).permutation(len(meta))[:min(n, len(meta))]
    rng = random.Random(seed)
    return idx, [eval_caption(meta[i]["captions"], kind, rng) for i in idx]


def save_grid(images, path, cols=8):
    from PIL import Image
    if not len(images):
        return
    h, w = images[0].shape[:2]
    rows = (len(images) + cols - 1) // cols
    grid = np.full((rows * h, cols * w, 3), 255, np.uint8)
    for k, im in enumerate(images):
        r, c = divmod(k, cols)
        grid[r * h:(r + 1) * h, c * w:(c + 1) * w] = im
    Image.fromarray(grid).save(path)


class Accumulator:
    """Collects Inception features / logits and CLIP scores batch by batch."""

    def __init__(self, inception, clip):
        self.inception, self.clip = inception, clip
        self.feats, self.logits, self.clips = [], [], []

    def add(self, images, prompts=None):
        f, l = self.inception(images)
        self.feats.append(f)
        self.logits.append(l)
        if self.clip is not None and prompts is not None:
            self.clips.append(self.clip.score(images, prompts))

    def summary(self):
        import torch
        from t2i.metrics import gaussian_stats, inception_score
        mu, sigma = gaussian_stats(torch.cat(self.feats))
        is_mean, is_std = inception_score(torch.cat(self.logits))
        clip = float(torch.cat(self.clips).mean()) if self.clips else None
        return {"mu": mu, "sigma": sigma, "is_mean": is_mean, "is_std": is_std, "clip_score": clip,
                "n": int(sum(len(f) for f in self.feats))}


def reference_stats(images, idx, prompts, inception, clip, bs, cache, log):
    """Statistics of the real val subset, cached as npz (keyed by the exact index list)."""
    import torch
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        clip_ok = clip is None or not np.isnan(z["clip_score"])
        if np.array_equal(z["idx"], idx) and clip_ok:
            log(f"[eval] reference statistics from cache {cache}")
            clip_score = None if np.isnan(z["clip_score"]) else float(z["clip_score"])
            return {"mu": torch.from_numpy(z["mu"]), "sigma": torch.from_numpy(z["sigma"]),
                    "is_mean": float(z["is_mean"]), "is_std": float(z["is_std"]), "clip_score": clip_score,
                    "n": len(idx)}
    t0 = time.time()
    acc = Accumulator(inception, clip)
    for s in range(0, len(idx), bs):
        acc.add(np.stack([images[i] for i in idx[s:s + bs]]), prompts[s:s + bs])
    ref = acc.summary()
    np.savez(cache, idx=idx, mu=ref["mu"].numpy(), sigma=ref["sigma"].numpy(), is_mean=ref["is_mean"],
             is_std=ref["is_std"], clip_score=np.nan if ref["clip_score"] is None else ref["clip_score"])
    log(f"[eval] reference statistics of {len(idx)} val images in {time.time() - t0:.0f}s -> {cache}")
    return ref


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="training run dir (ckpt_last.pt) or exported checkpoint dir (model.pt)")
    ap.add_argument("--name", default=None, help="label in the results (default: the folder name)")
    ap.add_argument("--ema", type=float, default=None, help="run dir only: EMA decay (default: the slowest)")
    ap.add_argument("--ckpt", default="ckpt_last.pt", help="run dir only: checkpoint file name")
    ap.add_argument("--setting", action="append", default=[],
                    help="sampler overrides, e.g. steps=4,cfg=1 (repeatable; default: the checkpoint's own)")
    ap.add_argument("--n", type=int, default=5000, help="number of val prompts / reference images")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--caption-type", default="short", choices=CAPTION_TYPES)
    ap.add_argument("--packed-dir", default=None, help="default: the run's packed_dir, else " + str(DEFAULT_PACKED))
    ap.add_argument("--inception-weights", default=str(DEFAULT_INCEPTION))
    ap.add_argument("--clip-dir", default=str(DEFAULT_CLIP), help="HF CLIP snapshot or cache dir; 'none' skips CLIP")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--floor", action="store_true", help="also FID of N train images vs the val reference")
    ap.add_argument("--save-images", action="store_true", help="also write every generated image as PNG")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    import torch
    from t2i.evalutil import check_setting, nfe_per_image, open_generator, parse_setting, setting_tag
    from t2i.metrics import CLIPScorer, InceptionFeatures, frechet_distance

    def log(m):
        print(m, flush=True)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model_dir = Path(args.model)
    name = args.name or model_dir.resolve().name
    settings = [parse_setting(s) for s in args.setting] or [{}]
    packed = args.packed_dir
    if packed is None and (model_dir / "config.json").exists():
        packed = json.loads((model_dir / "config.json").read_text(encoding="utf-8")).get("packed_dir")
    packed = Path(packed or DEFAULT_PACKED)

    inception = InceptionFeatures(args.inception_weights, device)  # fails early with download instructions
    clip = None if args.clip_dir.lower() == "none" else CLIPScorer(args.clip_dir, device)
    idx, prompts = eval_subset(packed, args.n, args.seed, args.caption_type)
    n = len(idx)
    if n < 2048:
        log(f"[eval] warning: n={n} < 2048 feature dims; the covariance is rank-deficient and FID is biased up")
    seeds = [args.seed * 1_000_003 + i for i in range(n)]
    val_images = np.load(packed / "val_images.npy", mmap_mode="r")
    cache = out / f"ref_val_n{n}_seed{args.seed}_{args.caption_type}.npz"
    ref = reference_stats(val_images, idx, prompts, inception, clip, args.batch_size, cache, log)

    reference = {"n": n, "seed": args.seed, "caption_type": args.caption_type, "packed_dir": str(packed),
                 "real_val_is": [ref["is_mean"], ref["is_std"]], "real_val_clip_score": ref["clip_score"]}
    ref_file = out / "reference.json"
    if ref_file.exists():  # keep e.g. the --floor result of an earlier invocation with the same protocol
        old = json.loads(ref_file.read_text(encoding="utf-8"))
        if all(old.get(k) == reference[k] for k in ("n", "seed", "caption_type", "packed_dir")):
            reference = {**old, **reference}
    if args.floor:
        train_images = np.load(packed / "train_images.npy", mmap_mode="r")
        tidx = np.random.default_rng(args.seed + 1).permutation(len(train_images))[:n]
        acc = Accumulator(inception, None)
        for s in range(0, n, args.batch_size):
            acc.add(np.stack([train_images[i] for i in np.sort(tidx[s:s + args.batch_size])]))
        tr = acc.summary()
        reference["fid_train_vs_val"] = frechet_distance(tr["mu"], tr["sigma"], ref["mu"], ref["sigma"])
        reference["real_train_is"] = [tr["is_mean"], tr["is_std"]]
        log(f"[eval] floor: FID(train {n} vs val {n}) = {reference['fid_train_vs_val']:.2f}")
    ref_file.write_text(json.dumps(reference, indent=1), encoding="utf-8")
    log(f"[eval] real val: IS {ref['is_mean']:.2f} ± {ref['is_std']:.2f} | CLIP {ref['clip_score']}")

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        gen, source = open_generator(model_dir, device=device, ema=args.ema, ckpt=args.ckpt,
                                     workdir=Path(tmp) / "export")
        log(f"[eval] model {name}: {source} | params {gen.params()['total'] / 1e6:.2f}M | device {device}")
        for setting in settings:
            check_setting(setting, gen.cfg["sample"])
            sc = {**gen.cfg["sample"], **setting}
            tag, nfe = setting_tag(setting), nfe_per_image(sc)
            log(f"[eval] {name} [{tag}] sampler {sc} | NFE/image {nfe} | {n} images")
            img_dir = out / "images" / f"{name}_{tag}" if args.save_images else None
            if img_dir:
                img_dir.mkdir(parents=True, exist_ok=True)
            acc, preview, gen_time, t0 = Accumulator(inception, clip), [], 0.0, time.time()
            for s in range(0, n, args.batch_size):
                p = prompts[s:s + args.batch_size]
                tg = time.perf_counter()
                imgs = np.stack(gen(p, seeds[s:s + args.batch_size], **setting))  # returns on the host: synced
                gen_time += time.perf_counter() - tg
                acc.add(imgs, p)
                preview.extend(imgs[:max(0, 64 - len(preview))])
                if img_dir:
                    from PIL import Image
                    for j, im in enumerate(imgs):
                        Image.fromarray(im).save(img_dir / f"{s + j:05d}.png")
            save_grid(preview, out / f"grid_{name}_{tag}.png")
            st = acc.summary()
            row = {"name": name, "setting": tag, "sampler": sc, "nfe": nfe, "n": n,
                   "fid": round(frechet_distance(st["mu"], st["sigma"], ref["mu"], ref["sigma"]), 4),
                   "is_mean": round(st["is_mean"], 4), "is_std": round(st["is_std"], 4),
                   "clip_score": None if st["clip_score"] is None else round(st["clip_score"], 4),
                   "gen_s_per_image_batched": round(gen_time / n, 5), "batch_size": args.batch_size,
                   "seed": args.seed, "caption_type": args.caption_type, "model": str(model_dir),
                   "source": source, "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                   "wall_s": round(time.time() - t0, 1)}
            rows.append(row)
            with open(out / "results.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            log(f"[eval] {name} [{tag}] FID {row['fid']:.2f} | IS {row['is_mean']:.2f} ± {row['is_std']:.2f} | "
                f"CLIP {row['clip_score']} | {row['wall_s']}s")

    log(f"\n{'model':<22}{'setting':<22}{'NFE':>5}{'FID':>9}{'IS':>8}{'CLIP':>8}")
    for r in rows:
        clip_txt = f"{r['clip_score']:8.2f}" if r["clip_score"] is not None else f"{'-':>8}"
        log(f"{r['name']:<22}{r['setting']:<22}{r['nfe']:>5}{r['fid']:9.2f}{r['is_mean']:8.2f}{clip_txt}")
    return rows


if __name__ == "__main__":
    main()
