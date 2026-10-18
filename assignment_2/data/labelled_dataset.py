import random
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from data.transforms import (
    normalize,
    random_horizontal_flip,
    random_resized_crop,
    to_tensor,
)

VALID_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")


def _parse_label(folder_name):
    token = folder_name.split("_")[-1]
    try:
        return int(token)
    except ValueError:
        return None


def _resize_shorter_center_crop(img, size):
    width, height = img.size
    scale = size / min(width, height)
    new_w = max(size, int(round(width * scale)))
    new_h = max(size, int(round(height * scale)))
    img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
    left = (new_w - size) // 2
    top = (new_h - size) // 2
    return img.crop((left, top, left + size, top + size))


class EvalTransform:
    def __init__(self, image_size, mean, std):
        self.image_size = image_size
        self.mean = mean
        self.std = std

    def __call__(self, img):
        if img.mode != "RGB":
            img = img.convert("RGB")
        img = _resize_shorter_center_crop(img, self.image_size)
        return normalize(to_tensor(img), self.mean, self.std)


class SupervisedTrainTransform:
    def __init__(self, image_size, mean, std, crop_scale=(0.5, 1.0)):
        self.image_size = image_size
        self.mean = mean
        self.std = std
        self.crop_scale = crop_scale

    def __call__(self, img):
        if img.mode != "RGB":
            img = img.convert("RGB")
        img = random_resized_crop(img, self.image_size, scale=self.crop_scale)
        img = random_horizontal_flip(img, p=0.5)
        return normalize(to_tensor(img), self.mean, self.std)


class LabelledImageDataset(Dataset):
    def __init__(self, root, transform=None, extensions=VALID_EXTENSIONS):
        self.root = Path(root)
        self.transform = transform
        self.extensions = tuple(e.lower() for e in extensions)

        if not self.root.is_dir():
            raise FileNotFoundError(f"Dataset root not found: {self.root}")

        class_dirs = sorted(p for p in self.root.iterdir() if p.is_dir())
        if not class_dirs:
            raise RuntimeError(f"No class subdirectories under {self.root}")

        parsed = {d.name: _parse_label(d.name) for d in class_dirs}
        if any(v is None for v in parsed.values()):
            parsed = {d.name: i for i, d in enumerate(class_dirs)}

        self.class_to_idx = parsed
        self.idx_to_class = {v: k for k, v in parsed.items()}

        self.samples = []
        for d in class_dirs:
            label = self.class_to_idx[d.name]
            for p in sorted(d.rglob("*")):
                if p.is_file() and p.suffix.lower() in self.extensions:
                    self.samples.append((p, label))

        if not self.samples:
            raise RuntimeError(f"No images under {self.root}")

        self.targets = [label for _, label in self.samples]
        self.num_classes = max(self.targets) + 1

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as img:
            img = img.convert("RGB")
            if self.transform is not None:
                return self.transform(img), label
            return img.copy(), label


def stratified_split(targets, val_frac=0.2, seed=0):
    rng = random.Random(seed)
    by_class = {}
    for idx, label in enumerate(targets):
        by_class.setdefault(label, []).append(idx)

    train_idx, val_idx = [], []
    for label in sorted(by_class):
        idxs = list(by_class[label])
        rng.shuffle(idxs)
        n_val = max(1, int(round(len(idxs) * val_frac)))
        val_idx.extend(idxs[:n_val])
        train_idx.extend(idxs[n_val:])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx
