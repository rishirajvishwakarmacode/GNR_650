"""
Sanity + visual check for the SimCLR two-view dataloader.

Builds the loader against a real dataset root, pulls one batch, prints shapes /
dtype / value ranges, confirms the two views differ, and saves a grid image of
augmented view-pairs so the augmentation strength can be eyeballed.

    python scripts/check_simclr_loader.py \
        --data-root "/path/to/dataset/unlabelled_data" \
        --image-size 128 --batch-size 64

No hard-coded dataset path: ``--data-root`` is required.
"""

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.simclr_dataset import build_simclr_dataloader  # noqa: E402
from data.stats import load_or_compute_stats  # noqa: E402


def denormalize(x, mean, std):
    """Undo normalisation back to [0,1] for visualisation."""
    mean_t = torch.tensor(mean).view(3, 1, 1)
    std_t = torch.tensor(std).view(3, 1, 1)
    return (x * std_t + mean_t).clamp(0.0, 1.0)


def tensor_to_pil(x):
    arr = (x * 255.0).round().byte().permute(1, 2, 0).numpy()
    return Image.fromarray(arr, mode="RGB")


def save_pair_grid(v1, v2, mean, std, out_path, n_pairs=8):
    """Save a grid: each row is one image's (view1, view2) pair."""
    n_pairs = min(n_pairs, v1.shape[0])
    size = v1.shape[-1]
    pad = 4
    grid = Image.new("RGB",
                     (2 * size + 3 * pad, n_pairs * (size + pad) + pad),
                     "white")
    for i in range(n_pairs):
        a = tensor_to_pil(denormalize(v1[i], mean, std))
        b = tensor_to_pil(denormalize(v2[i], mean, std))
        y = pad + i * (size + pad)
        grid.paste(a, (pad, y))
        grid.paste(b, (2 * pad + size, y))
    grid.save(out_path, quality=90)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--image-size", type=int, default=128,
                        choices=[128, 160])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--out", default="simclr_pairs.jpg")
    args = parser.parse_args()

    mean, std = load_or_compute_stats(args.data_root, image_size=args.image_size)
    print(f"image_size={args.image_size} | mean={mean} | std={std}")

    loader = build_simclr_dataloader(
        args.data_root, image_size=args.image_size,
        batch_size=args.batch_size, num_workers=args.num_workers,
        mean=mean, std=std)
    print(f"dataset size: {len(loader.dataset)} | batches: {len(loader)}")

    v1, v2 = next(iter(loader))
    assert v1.shape == v2.shape == (args.batch_size, 3,
                                    args.image_size, args.image_size)
    assert v1.dtype == torch.float32
    assert torch.isfinite(v1).all() and torch.isfinite(v2).all()
    assert not torch.allclose(v1, v2), "two views should differ"

    print(f"view1: {tuple(v1.shape)} {v1.dtype} | view2: {tuple(v2.shape)}")
    print(f"normalised range: [{v1.min():.3f}, {v1.max():.3f}]")
    print(f"views differ: True | mean|v1-v2|={ (v1 - v2).abs().mean():.4f}")

    save_pair_grid(v1, v2, mean, std, args.out)
    print(f"saved augmented view-pairs grid -> {args.out}")


if __name__ == "__main__":
    main()
