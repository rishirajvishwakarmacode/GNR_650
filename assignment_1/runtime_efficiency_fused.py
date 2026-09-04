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

from src.vit_fused import ViTFused
from utility.config import flatten_training_config
from utility.dataloader import ImageFolderDataset, DataLoader


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return flatten_training_config(json.load(f))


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


def _summary(name, samples, batch_size):
    p50 = float(np.percentile(samples, 50))
    p95 = float(np.percentile(samples, 95))
    mean = float(samples.mean())
    throughput = batch_size * 1000.0 / mean if mean > 0 else float("inf")
    print(
        f"{name:34s}  p50={p50:8.3f}ms  p95={p95:8.3f}ms  "
        f"mean={mean:8.3f}ms  throughput={throughput:9.2f} samples/s"
    )
    return {"p50_ms": p50, "p95_ms": p95, "mean_ms": mean, "throughput_sps": throughput}


def parse_args():
    parser = argparse.ArgumentParser(description="Profile FUSED ViT inference runtime per component.")
    parser.add_argument("--data-path", required=True, help="Path to dataset (ImageFolder layout)")
    parser.add_argument("--config", default=str(Path(_here) / "test_config.json"))
    parser.add_argument("--fraction", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs-per-component", type=int, default=100)
    parser.add_argument("--report", default=None, help="Optional path to save JSON summary")
    return parser.parse_args()


def main():
    args = parse_args()
    flat = load_config(args.config)

    print(f"[runtime-fused] backend={'CuPy' if _HAS_CUPY else 'NumPy CPU'} TF32={os.environ.get('CUPY_TF32', '<unset>')}")
    print(
        f"[runtime-fused] embed={flat['embed_dim']} layers={flat['num_layers']} "
        f"heads={flat['num_heads']} mlp_ratio={flat['mlp_ratio']} "
        f"img={flat['image_size']} patch={flat['patch_size']}"
    )

    ds = ImageFolderDataset(args.data_path, image_size=flat["image_size"])
    subset_idx = ds.sample_subset(fraction=args.fraction, mode="uniform", seed=0)
    loader = DataLoader(ds, indices=subset_idx, batch_size=args.batch_size, shuffle=False, augment=False)
    print(
        f"[runtime-fused] dataset={len(ds)} subset={len(subset_idx)} "
        f"(fraction={args.fraction}) batch_size={args.batch_size} batches={len(loader)}"
    )
    print()

    model = ViTFused(
        img_size=flat["image_size"],
        patch_size=flat["patch_size"],
        embed_dim=flat["embed_dim"],
        num_layers=flat["num_layers"],
        num_heads=flat["num_heads"],
        mlp_ratio=flat["mlp_ratio"],
        num_classes=ds.num_classes,
    )

    results = {}

    print(f"[runtime-fused] warming up ({args.warmup} batches)")
    warmed = 0
    for images, _ in loader:
        _ = model.forward(images)
        warmed += 1
        if warmed >= args.warmup:
            break
    _sync()

    print(f"[runtime-fused] measuring full forward across {len(loader)} batches of real data")
    per_batch_ms = []
    representative_images = None
    for images, _ in loader:
        _sync()
        start = time.perf_counter()
        _ = model.forward(images)
        _sync()
        per_batch_ms.append((time.perf_counter() - start) * 1000.0)
        representative_images = images

    results["full_forward"] = _summary("full forward (real batches)", np.array(per_batch_ms), args.batch_size)
    print()

    print("[runtime-fused] per-component timing (fixed batch)")
    images = representative_images
    tokens_after_tokeniser = model.tokeniser.forward(images)

    samples = _time_fn(lambda: model.tokeniser.forward(images), args.warmup, args.runs_per_component)
    results["tokeniser"] = _summary("tokeniser", samples, args.batch_size)

    for i, block in enumerate(model.encoder.blocks):
        samples = _time_fn(
            lambda b=block, xi=tokens_after_tokeniser: b.forward(xi),
            args.warmup, args.runs_per_component,
        )
        results[f"encoder_block[{i}]"] = _summary(f"encoder block[{i}]", samples, args.batch_size)

    example_block = model.encoder.blocks[0]
    ln1_out = example_block.ln1.forward(tokens_after_tokeniser)
    attn_out = example_block.attn.forward(ln1_out)
    ln2_out = example_block.ln2.forward(attn_out + tokens_after_tokeniser)

    samples = _time_fn(lambda: example_block.ln1.forward(tokens_after_tokeniser), args.warmup, args.runs_per_component)
    results["block[0].ln1"] = _summary("block[0] ln1", samples, args.batch_size)

    samples = _time_fn(lambda: example_block.attn.forward(ln1_out), args.warmup, args.runs_per_component)
    results["block[0].attn"] = _summary("block[0] attention", samples, args.batch_size)

    samples = _time_fn(lambda: example_block.mlp.forward(ln2_out), args.warmup, args.runs_per_component)
    results["block[0].mlp"] = _summary("block[0] mlp", samples, args.batch_size)

    samples = _time_fn(lambda: model.head.forward(tokens_after_tokeniser), args.warmup, args.runs_per_component)
    results["classification_head"] = _summary("classification head", samples, args.batch_size)

    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(
                {"config": flat, "batch_size": args.batch_size, "fraction": args.fraction, "results": results},
                f, indent=2,
            )
        print(f"\n[runtime-fused] summary saved to {args.report}")


if __name__ == "__main__":
    main()
