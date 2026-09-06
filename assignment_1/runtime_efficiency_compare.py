import os
os.environ.setdefault("CUPY_TF32", "1")

import argparse
import json
import sys
import time
from pathlib import Path

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.join(_here, "src"))

import numpy as np

try:
    import cupy as cp
    _HAS_CUPY = True
except ImportError:
    cp = None
    _HAS_CUPY = False

from utility.checkpoint import load_checkpoint
from utility.config import flatten_training_config
from utility.dataloader import ImageFolderDataset, DataLoader
from utility.optimizer import Adam, collect_modules


BASELINE_CHECKPOINT = Path(_here) / "checkpoints" / "base_training" / "run_02" / "best.npz"
BASELINE_CONFIG    = Path(_here) / "checkpoints" / "base_training" / "run_02" / "config.json"

FUSED_CHECKPOINT   = Path(_here) / "checkpoints" / "base_training" / "run_08_fused_run" / "best.npz"
FUSED_CONFIG       = Path(_here) / "checkpoints" / "base_training" / "run_08_fused_run" / "config.json"

BATCH_SIZE = 1
SUBSET_FRACTION = 0.1
WARMUP = 10
RUNS_PER_COMPONENT = 100
SUBSET_SEED = 0


def _sync():
    if _HAS_CUPY:
        cp.cuda.Stream.null.synchronize()


def _time_fn(fn, warmup, runs):
    for _ in range(warmup):
        _ = fn()
    _sync()
    samples = []
    for _ in range(runs):
        _sync()
        start = time.perf_counter()
        _ = fn()
        _sync()
        samples.append((time.perf_counter() - start) * 1000.0)
    return np.array(samples)


def _stats(samples):
    return {
        "p50_ms": float(np.percentile(samples, 50)),
        "p95_ms": float(np.percentile(samples, 95)),
        "mean_ms": float(samples.mean()),
    }


def _load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return flatten_training_config(json.load(f))


def _build_model(flat, num_classes, fused):
    if fused:
        from src.vit_fused import ViTFused
        cls = ViTFused
    else:
        from src.vit import ViT
        cls = ViT
    return cls(
        img_size=flat["image_size"],
        patch_size=flat["patch_size"],
        embed_dim=flat["embed_dim"],
        num_layers=flat["num_layers"],
        num_heads=flat["num_heads"],
        mlp_ratio=flat["mlp_ratio"],
        num_classes=num_classes,
        seed=flat.get("seed", 0),
    )


def _profile_model(label, model, loader):
    print(f"\n[{label}] warming up ({WARMUP} batches)")
    warmed = 0
    for imgs, _ in loader:
        _ = model.forward(imgs)
        warmed += 1
        if warmed >= WARMUP:
            break
    _sync()

    print(f"[{label}] measuring full forward across {len(loader)} batches")
    per_batch_ms = []
    representative = None
    for imgs, _ in loader:
        _sync()
        start = time.perf_counter()
        _ = model.forward(imgs)
        _sync()
        per_batch_ms.append((time.perf_counter() - start) * 1000.0)
        representative = imgs

    results = {"full_forward": _stats(np.array(per_batch_ms))}

    print(f"[{label}] per-component timing (fixed batch)")
    tokens = model.tokeniser.forward(representative)

    results["tokeniser"] = _stats(_time_fn(
        lambda: model.tokeniser.forward(representative), WARMUP, RUNS_PER_COMPONENT,
    ))

    for i, block in enumerate(model.encoder.blocks):
        results[f"encoder_block[{i}]"] = _stats(_time_fn(
            lambda b=block, xi=tokens: b.forward(xi), WARMUP, RUNS_PER_COMPONENT,
        ))

    example_block = model.encoder.blocks[0]
    ln1_out = example_block.ln1.forward(tokens)
    attn_out = example_block.attn.forward(ln1_out)
    ln2_out = example_block.ln2.forward(attn_out + tokens)

    results["block[0].ln1"] = _stats(_time_fn(
        lambda: example_block.ln1.forward(tokens), WARMUP, RUNS_PER_COMPONENT,
    ))
    results["block[0].attn"] = _stats(_time_fn(
        lambda: example_block.attn.forward(ln1_out), WARMUP, RUNS_PER_COMPONENT,
    ))
    results["block[0].mlp"] = _stats(_time_fn(
        lambda: example_block.mlp.forward(ln2_out), WARMUP, RUNS_PER_COMPONENT,
    ))
    results["classification_head"] = _stats(_time_fn(
        lambda: model.head.forward(tokens), WARMUP, RUNS_PER_COMPONENT,
    ))
    return results


def _load_and_profile(label, config_path, ckpt_path, loader, num_classes, fused):
    print(f"\n{'=' * 76}")
    print(f"[{label}] config     = {config_path}")
    print(f"[{label}] checkpoint = {ckpt_path}")
    flat = _load_config(config_path)
    print(
        f"[{label}] arch: embed={flat['embed_dim']} layers={flat['num_layers']} "
        f"heads={flat['num_heads']} mlp_ratio={flat['mlp_ratio']} "
        f"img={flat['image_size']} patch={flat['patch_size']}"
    )
    model = _build_model(flat, num_classes, fused=fused)
    optimizer = Adam(collect_modules(model), lr=0.0)
    load_checkpoint(str(ckpt_path), model, optimizer)
    return _profile_model(label, model, loader)


def _print_comparison(baseline, fused, batch_size):
    print()
    print("=" * 92)
    print(f"{'Component':<26s}  {'Baseline (ms)':>16s}  {'Fused (ms)':>14s}  {'Diff (ms)':>12s}  {'Speedup':>10s}")
    print("-" * 92)

    ordered_keys = list(baseline.keys())
    for key in ordered_keys:
        b = baseline[key]["mean_ms"]
        f = fused[key]["mean_ms"]
        diff = b - f
        speedup = b / f if f > 0 else float("inf")
        print(
            f"{key:<26s}  {b:>16.4f}  {f:>14.4f}  "
            f"{diff:>+12.4f}  {speedup:>9.2f}x"
        )
    print("=" * 92)

    baseline_full = baseline["full_forward"]["mean_ms"]
    fused_full = fused["full_forward"]["mean_ms"]
    tb = batch_size * 1000.0 / baseline_full if baseline_full > 0 else float("inf")
    tf = batch_size * 1000.0 / fused_full if fused_full > 0 else float("inf")
    print(f"Baseline throughput: {tb:8.2f} samples/sec")
    print(f"Fused throughput:    {tf:8.2f} samples/sec")
    print(f"Throughput gain:     {tf / tb:8.2f}x")
    print("=" * 92)


def parse_args():
    parser = argparse.ArgumentParser(description="Side-by-side runtime comparison: baseline ViT vs fused ViT.")
    parser.add_argument("--data-path", required=True, help="Path to dataset (ImageFolder layout)")
    parser.add_argument("--report", default=None, help="Optional JSON output path for the combined comparison")
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"[runtime-compare] backend={'CuPy' if _HAS_CUPY else 'NumPy CPU'} TF32={os.environ.get('CUPY_TF32', '<unset>')}")
    print(
        f"[runtime-compare] batch_size={BATCH_SIZE} subset_fraction={SUBSET_FRACTION} "
        f"warmup={WARMUP} runs_per_component={RUNS_PER_COMPONENT}"
    )

    baseline_flat = _load_config(BASELINE_CONFIG)
    ds = ImageFolderDataset(args.data_path, image_size=baseline_flat["image_size"])
    subset_idx = ds.sample_subset(fraction=SUBSET_FRACTION, mode="uniform", seed=SUBSET_SEED)
    loader = DataLoader(ds, indices=subset_idx, batch_size=BATCH_SIZE, shuffle=False, augment=False)
    print(f"[runtime-compare] dataset={len(ds)} subset={len(subset_idx)} batches={len(loader)}")

    baseline_results = _load_and_profile(
        "baseline", BASELINE_CONFIG, BASELINE_CHECKPOINT, loader, ds.num_classes, fused=False
    )
    fused_results = _load_and_profile(
        "fused", FUSED_CONFIG, FUSED_CHECKPOINT, loader, ds.num_classes, fused=True
    )

    _print_comparison(baseline_results, fused_results, BATCH_SIZE)

    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "batch_size": BATCH_SIZE,
                    "subset_fraction": SUBSET_FRACTION,
                    "warmup": WARMUP,
                    "runs_per_component": RUNS_PER_COMPONENT,
                    "baseline_config": str(BASELINE_CONFIG.resolve()),
                    "baseline_checkpoint": str(BASELINE_CHECKPOINT.resolve()),
                    "fused_config": str(FUSED_CONFIG.resolve()),
                    "fused_checkpoint": str(FUSED_CHECKPOINT.resolve()),
                    "baseline": baseline_results,
                    "fused": fused_results,
                },
                f,
                indent=2,
            )
        print(f"\n[runtime-compare] saved report to {args.report}")


if __name__ == "__main__":
    main()
