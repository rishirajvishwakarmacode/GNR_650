"""
Per-channel normalisation statistics for the unlabelled dataset.

Computed from the data itself (no external/ImageNet stats, which the assignment
prohibits). Results are cached to JSON so the ~thousands-of-images pass runs once.
"""

import json
import random
from pathlib import Path

import torch
from PIL import Image

VALID_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")


def _list_images(root):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {root}")
    files = [p for p in sorted(root.rglob("*"))
             if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS]
    if not files:
        raise RuntimeError(f"No images with {VALID_EXTENSIONS} found under {root}")
    return files


def compute_mean_std(root, image_size=128, max_samples=4000, seed=0):
    """
    Estimate per-channel mean/std over a random subsample.

    Images are resized to ``image_size`` (so the estimate matches training-time
    pixel statistics) and scaled to [0, 1]. Returns ``(mean, std)`` as plain
    Python lists of length 3.
    """
    files = _list_images(root)
    rng = random.Random(seed)
    if len(files) > max_samples:
        files = rng.sample(files, max_samples)

    channel_sum = torch.zeros(3, dtype=torch.float64)
    channel_sq = torch.zeros(3, dtype=torch.float64)
    pixel_count = 0

    for path in files:
        with Image.open(path) as img:
            img = img.convert("RGB").resize(
                (image_size, image_size), Image.Resampling.BILINEAR)
            t = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8)
            t = t.view(image_size, image_size, 3).double().div(255.0)
        channel_sum += t.sum(dim=(0, 1))
        channel_sq += (t ** 2).sum(dim=(0, 1))
        pixel_count += image_size * image_size

    mean = channel_sum / pixel_count
    var = (channel_sq / pixel_count) - mean ** 2
    std = var.clamp_min(1e-8).sqrt()
    return mean.float().tolist(), std.float().tolist()


def load_or_compute_stats(root, image_size=128,
                          cache_path="data/norm_stats.json",
                          max_samples=4000, seed=0, recompute=False):
    """
    Return cached ``(mean, std)`` for a given ``image_size`` or compute+cache them.

    The cache is a JSON dict keyed by image size. If the dataset is unreachable,
    fall back to ``mean=std=0.5`` with a warning so downstream code still runs.
    """
    cache_path = Path(cache_path)
    key = str(image_size)

    cache = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text())
        except (json.JSONDecodeError, OSError):
            cache = {}

    if not recompute and key in cache:
        entry = cache[key]
        return entry["mean"], entry["std"]

    try:
        mean, std = compute_mean_std(root, image_size, max_samples, seed)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"[stats] WARNING: could not compute stats ({exc}); "
              f"falling back to mean=std=0.5")
        return [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]

    cache[key] = {"mean": mean, "std": std,
                  "max_samples": max_samples, "seed": seed}
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, indent=2))
    except OSError:
        pass  # caching is best-effort
    return mean, std


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compute dataset mean/std.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--max-samples", type=int, default=4000)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()

    mean, std = load_or_compute_stats(
        args.data_root, args.image_size,
        max_samples=args.max_samples, recompute=args.recompute)
    print(f"image_size={args.image_size}")
    print(f"mean={mean}")
    print(f"std ={std}")
