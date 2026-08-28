"""
dataloader.py

Numpy-only dataset loading for the GNR650 ViT assignment.
No torch/tf/jax anywhere - just numpy + PIL for decoding images.

Expects an ImageFolder style layout:

    root/
        class_a/
            img001.png
            img002.png
        class_b/
            img001.png
            ...

Example:

    from dataloader import ImageFolderDataset, DataLoader

    train_ds = ImageFolderDataset("data/train", image_size=32)
    val_ds = ImageFolderDataset("data/val", image_size=32, class_to_idx=train_ds.class_to_idx)

    # data scaling experiment (core component 3)
    subset_idx = train_ds.sample_subset(fraction=0.25, mode="uniform")
    train_loader = DataLoader(train_ds, indices=subset_idx, batch_size=64, shuffle=True, augment=True)

    for images, labels in train_loader:
        # images: (B, C, H, W) float32, labels: (B,) int64
        pass
"""

import os
import random
from typing import List, Tuple, Dict, Optional

import numpy as np
from PIL import Image

VALID_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")


class ImageFolderDataset:
    """
    Indexes an ImageFolder-style dir of PNGs. Doesn't actually load any
    images until you call get_item, so building the index is cheap even
    for a big dataset.
    """

    def __init__(self, root, image_size=224, extensions=VALID_EXTENSIONS,
                 class_to_idx=None, mean=None, std=None):
        self.root = root
        self.image_size = image_size
        self.extensions = extensions

        self.samples = []  # list of (filepath, label)
        self.class_to_idx = {}

        self._build_index(class_to_idx)

        # normalization stats - compute these on TRAIN ONLY and pass them
        # into the val/test datasets, otherwise you leak stats across splits
        self.mean = mean
        self.std = std

    def _build_index(self, class_to_idx):
        if not os.path.isdir(self.root):
            raise FileNotFoundError(f"Dataset root not found: {self.root}")

        class_names = sorted(
            d for d in os.listdir(self.root)
            if os.path.isdir(os.path.join(self.root, d))
        )
        if not class_names:
            raise RuntimeError(f"No class subdirectories found under {self.root}")

        if class_to_idx is not None:
            # reuse the mapping from train so label indices line up across splits
            self.class_to_idx = class_to_idx
            missing = set(class_names) - set(self.class_to_idx)
            if missing:
                raise RuntimeError(
                    f"Classes present in {self.root} but not in the provided "
                    f"class_to_idx mapping: {missing}"
                )
        else:
            self.class_to_idx = {name: i for i, name in enumerate(class_names)}

        for cname in class_names:
            cdir = os.path.join(self.root, cname)
            label = self.class_to_idx[cname]
            for fname in sorted(os.listdir(cdir)):
                if fname.lower().endswith(self.extensions):
                    self.samples.append((os.path.join(cdir, fname), label))

        if not self.samples:
            raise RuntimeError(f"No images with extensions {self.extensions} found under {self.root}")

    def __len__(self):
        return len(self.samples)

    @property
    def num_classes(self):
        return len(self.class_to_idx)

    def _load_image(self, path):
        # decode + resize, returns float32 (C, H, W) in [0, 1]
        with Image.open(path) as img:
            img = img.convert("RGB")
            img = img.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
            arr = np.asarray(img, dtype=np.float32) / 255.0  # (H, W, C)
        return arr

    def get_item(self, idx):
        path, label = self.samples[idx]
        img = self._load_image(path)
        if self.mean is not None and self.std is not None:
            img = (img - self.mean) / self.std
        return img, label

    def compute_mean_std(self, max_samples=2000, seed=0, indices=None):
        """
        Estimate per-channel mean/std from a subsample of this dataset.
        Only call this on the training split - then pass the result into
        the val/test dataset constructors so nothing leaks.
        """
        rng = random.Random(seed)
        if indices is None:
            candidates = list(range(len(self.samples)))
        else:
            candidates = list(indices)
        if len(candidates) > max_samples:
            idxs = rng.sample(candidates, max_samples)
        else:
            idxs = candidates

        sum_ = np.zeros(3, dtype=np.float64)
        sum_sq = np.zeros(3, dtype=np.float64)
        count = 0
        for i in idxs:
            path, _ = self.samples[i]
            img = self._load_image(path)  # unnormalized (C, H, W)
            sum_ += img.sum(axis=(0, 1))
            sum_sq += (img ** 2).sum(axis=(0, 1))
            count += img.shape[0] * img.shape[1]

        mean = (sum_ / count).astype(np.float32)
        var = (sum_sq / count) - mean.astype(np.float64) ** 2
        std = np.sqrt(np.clip(var, 1e-8, None)).astype(np.float32)

        self.mean, self.std = mean, std
        return mean, std

    def sample_subset(self, fraction, mode="uniform", seed=42):
        """
        Returns indices covering `fraction` of the dataset. This is for the
        data-scaling experiments (core component 3).

        - mode="uniform": stratified, same fraction pulled from every class
        - mode="random": plain iid sampling over the whole pool, ignores
          class boundaries. This is the "non-uniform" comparison the
          assignment wants - can skew class balance pretty badly at small
          fractions, that's kind of the point.
        """
        if not (0.0 < fraction <= 1.0):
            raise ValueError("fraction must be in (0, 1]")

        rng = random.Random(seed)

        if mode == "uniform":
            by_class = {}
            for idx, (_, label) in enumerate(self.samples):
                by_class.setdefault(label, []).append(idx)
            selected = []
            for label, idxs in by_class.items():
                k = max(1, round(len(idxs) * fraction))
                selected.extend(rng.sample(idxs, k))
            rng.shuffle(selected)
            return selected

        elif mode == "random":
            n = len(self.samples)
            k = max(1, round(n * fraction))
            return rng.sample(range(n), k)

        else:
            raise ValueError(f"Unknown mode '{mode}', expected 'uniform' or 'random'")


def train_val_test_split(dataset, train_frac=0.8, val_frac=0.1, test_frac=0.1,
                         stratified=True, seed=42, indices=None):
    total = train_frac + val_frac + test_frac
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Fractions must sum to 1.0, got {total}")
    if not (0.0 < train_frac < 1.0 and 0.0 <= val_frac < 1.0 and 0.0 <= test_frac < 1.0):
        raise ValueError("Each fraction must be in [0, 1) and train_frac must be > 0")

    rng = random.Random(seed)
    candidates = list(indices) if indices is not None else list(range(len(dataset)))

    if stratified:
        by_class = {}
        for idx in candidates:
            _, label = dataset.samples[idx]
            by_class.setdefault(label, []).append(idx)

        train_idx, val_idx, test_idx = [], [], []
        for label in sorted(by_class.keys()):
            idxs = list(by_class[label])
            rng.shuffle(idxs)
            n = len(idxs)
            n_train = int(n * train_frac)
            n_val = int(n * val_frac)
            train_idx.extend(idxs[:n_train])
            val_idx.extend(idxs[n_train:n_train + n_val])
            test_idx.extend(idxs[n_train + n_val:])
    else:
        idxs = candidates
        rng.shuffle(idxs)
        n = len(idxs)
        n_train = int(n * train_frac)
        n_val = int(n * val_frac)
        train_idx = idxs[:n_train]
        val_idx = idxs[n_train:n_train + n_val]
        test_idx = idxs[n_train + n_val:]

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    return train_idx, val_idx, test_idx


class DataLoader:
    """Minimal batching / shuffling / augmentation iterator. Numpy only, no fancy stuff."""

    def __init__(self, dataset, indices=None, batch_size=64, shuffle=True,
                 augment=False, drop_last=False, seed=0):
        self.dataset = dataset
        self.indices = list(indices) if indices is not None else list(range(len(dataset)))
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.augment = augment
        self.drop_last = drop_last
        self._rng = random.Random(seed)
        self._np_rng = np.random.default_rng(seed)

    def __len__(self):
        n = len(self.indices)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def _augment_image(self, img):
        # img: (C, H, W). random hflip + pad/crop, all numpy, no cv2/torchvision
        h, w, _ = img.shape

        if self._np_rng.random() < 0.5:
            img = img[:, ::-1, :]  # flip

        # pad-and-crop for a cheap translation aug
        pad = max(1, h // 8)
        padded = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
        top = self._np_rng.integers(0, 2 * pad + 1)
        left = self._np_rng.integers(0, 2 * pad + 1)
        img = padded[top:top + h, left:left + w, :]

        return np.ascontiguousarray(img)

    def __iter__(self):
        idxs = list(self.indices)
        if self.shuffle:
            self._rng.shuffle(idxs)

        n_batches = len(self)
        for b in range(n_batches):
            batch_idx = idxs[b * self.batch_size:(b + 1) * self.batch_size]
            if not batch_idx:
                continue

            imgs = np.empty((len(batch_idx), self.dataset.image_size, self.dataset.image_size, 3), dtype=np.float32)
            labels = np.empty((len(batch_idx),), dtype=np.int64)

            for i, idx in enumerate(batch_idx):
                img, label = self.dataset.get_item(idx)
                if self.augment:
                    img = self._augment_image(img)
                imgs[i] = img
                labels[i] = label

            yield imgs, labels


# quick sanity check, run this directly against a real dataset dir to make
# sure everything works end to end
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Sanity-check the dataloader against a real dataset root.")
    parser.add_argument("--data-path", type=str, required=True, help="path to an ImageFolder-style dataset root")
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    ds = ImageFolderDataset(args.data_path, image_size=args.image_size)
    print(f"Found {len(ds)} images across {ds.num_classes} classes: {ds.class_to_idx}")

    mean, std = ds.compute_mean_std()
    print(f"mean={mean}, std={std}")
    ds.mean, ds.std = mean, std

    subset = ds.sample_subset(fraction=0.25, mode="uniform")
    print(f"25% uniform subset size: {len(subset)}")

    loader = DataLoader(ds, indices=subset, batch_size=args.batch_size, shuffle=True, augment=True)
    for imgs, labels in loader:
        print(f"batch: images {imgs.shape} ({imgs.dtype}), labels {labels.shape} ({labels.dtype})")
        break
