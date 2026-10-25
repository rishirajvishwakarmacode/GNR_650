"""
SimCLR dataset and dataloader over the unlabelled image folder.

The dataset is the flat ``unlabelled_data`` directory (~25k PNGs, no class
subfolders). Each item yields two independently-augmented views of one image for
the contrastive objective. The dataset root is always passed in -- never
hard-coded -- so the same code runs on the dev machine and the GPU box.
"""

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from data.transforms import SimCLRTransform, TwoViewTransform
from data.stats import load_or_compute_stats
from utility.workers import cap_workers

VALID_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")


class UnlabelledImageDataset(Dataset):
    """
    Indexes every image under ``root`` (recursively) and returns augmented views.

    The file index is built once at construction (cheap); images are decoded
    lazily in ``__getitem__``. With a ``TwoViewTransform`` the item is a tuple
    ``(view1, view2)``; with any other transform it is a single tensor; with no
    transform it is the raw PIL image.
    """

    def __init__(self, root, transform=None, extensions=VALID_EXTENSIONS):
        self.root = Path(root)
        self.transform = transform
        self.extensions = tuple(e.lower() for e in extensions)

        if not self.root.is_dir():
            raise FileNotFoundError(f"Dataset root not found: {self.root}")

        self.samples = [
            p for p in sorted(self.root.rglob("*"))
            if p.is_file() and p.suffix.lower() in self.extensions
        ]
        if not self.samples:
            raise RuntimeError(
                f"No images with {self.extensions} found under {self.root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path = self.samples[index]
        with Image.open(path) as img:
            img = img.convert("RGB")
            if self.transform is None:
                return img.copy()
            return self.transform(img)


def build_simclr_dataloader(root, image_size=128, batch_size=256,
                            num_workers=8, mean=None, std=None,
                            crop_scale=(0.2, 1.0), jitter_strength=1.0,
                            shuffle=True, drop_last=True, pin_memory=True,
                            persistent_workers=True, prefetch_factor=4,
                            stats_cache="data/norm_stats.json"):
    """
    Build a DataLoader yielding ``(view1, view2)`` batches, each
    ``[batch_size, 3, image_size, image_size]``.

    ``drop_last=True`` by default because the contrastive loss expects
    fixed-size batches. If ``mean``/``std`` are None they are loaded from the
    JSON cache or computed from the dataset.
    """
    if mean is None or std is None:
        mean, std = load_or_compute_stats(
            root, image_size=image_size, cache_path=stats_cache)

    base = SimCLRTransform(
        image_size=image_size, mean=mean, std=std,
        crop_scale=crop_scale, jitter_strength=jitter_strength)
    transform = TwoViewTransform(base)

    dataset = UnlabelledImageDataset(root, transform=transform)
    num_workers = cap_workers(num_workers)

    loader_kwargs = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = persistent_workers
        loader_kwargs["prefetch_factor"] = prefetch_factor

    return DataLoader(dataset, **loader_kwargs)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Smoke-test the SimCLR loader.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    loader = build_simclr_dataloader(
        args.data_root, image_size=args.image_size,
        batch_size=args.batch_size, num_workers=args.num_workers)
    print(f"dataset size: {len(loader.dataset)} | batches: {len(loader)}")
    v1, v2 = next(iter(loader))
    print(f"view1: {tuple(v1.shape)} {v1.dtype} | "
          f"view2: {tuple(v2.shape)} {v2.dtype}")
    print(f"value range: [{v1.min():.3f}, {v1.max():.3f}]")
    print(f"views differ: {not torch.allclose(v1, v2)}")
