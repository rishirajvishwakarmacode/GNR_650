"""Training data: pack the curated dataset into uint8 arrays, then serve
(image, caption) pairs with caption-type sampling, horizontal flips, and
optional oversampling of rare action buckets.

Packed layout (out_dir):
    {split}_images.npy   uint8 (N, R, R, 3), memory-mapped at train time
    {split}_meta.jsonl   one row per image, same order: id, source, action, captions
"""

from __future__ import annotations

import json
import random
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from PIL import Image

CAPTION_TYPES = ("short", "medium", "long", "template", "human")


def _action_bucket(action):
    import re
    words = set(re.findall(r"[a-z]+", (action or "").lower()))
    for name, keys in (("catching", ("catch", "catching", "fetch")), ("jumping", ("jump", "jumping", "leap", "leaping")),
                       ("running", ("run", "running", "sprint", "chasing", "chase")), ("swimming", ("swim", "swimming", "wading")),
                       ("playing", ("play", "playing", "tug")), ("walking", ("walk", "walking", "trotting")),
                       ("eating", ("eat", "eating", "chewing", "drinking")), ("sleeping", ("sleep", "sleeping", "napping")),
                       ("lying", ("lying", "laying", "resting", "lies")), ("sitting", ("sit", "sitting", "sits")),
                       ("standing", ("stand", "standing", "stands"))):
        if words & set(keys):
            return name
    return "other"


def _load_resized(args):
    path, res = args
    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.size != (res, res):
            im = im.resize((res, res), Image.LANCZOS)
        return np.asarray(im, dtype=np.uint8)


def pack(dataset_dir, out_dir, res=128, workers=8, log=print):
    """Curated dataset (metadata.jsonl + 256 px PNGs) -> packed arrays at `res`."""
    dataset_dir, out_dir = Path(dataset_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in (dataset_dir / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for split in ("train", "val"):
        part = sorted((r for r in rows if r["split"] == split), key=lambda r: r["id"])
        tmp = out_dir / f"{split}_images.npy.tmp"
        arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(part), res, res, 3))
        args = [(dataset_dir / r["file"], res) for r in part]
        with Pool(workers) as pool:
            for i, img in enumerate(pool.imap(_load_resized, args, chunksize=64)):
                arr[i] = img
                if (i + 1) % 10000 == 0:
                    log(f"[pack] {split}: {i + 1}/{len(part)}")
        arr.flush()
        del arr
        tmp.replace(out_dir / f"{split}_images.npy")
        with open(out_dir / f"{split}_meta.jsonl", "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps({"id": r["id"], "source": r["source"], "breed": r.get("breed"),
                                    "action": _action_bucket(r.get("fields", {}).get("action")),
                                    "captions": r["captions"]}, ensure_ascii=False) + "\n")
        log(f"[pack] {split}: {len(part)} images -> {out_dir}")
    return out_dir


def read_meta(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def all_caption_texts(meta):
    for r in meta:
        c = r["captions"]
        for t in CAPTION_TYPES:
            v = c.get(t)
            if isinstance(v, str) and v:
                yield v
            elif isinstance(v, list):
                yield from (s for s in v if s)


def pick_caption(captions, type_probs, rng):
    """Sample a caption type by type_probs among the types this image has, then
    a caption of that type. Short COCO-style captions dominate (test prompts are short)."""
    avail = [(t, p) for t, p in type_probs.items() if captions.get(t)]
    if not avail:
        return ""
    r, acc = rng.random() * sum(p for _, p in avail), 0.0
    for t, p in avail:
        acc += p
        if r <= acc:
            break
    v = captions[t]
    return rng.choice(v) if isinstance(v, list) else v


def action_weights(meta, alpha):
    """Per-image sampling weight count(bucket)^-alpha (alpha=0: uniform,
    alpha=1: every action bucket equally often). Normalised to mean 1."""
    counts = Counter(r["action"] for r in meta)
    w = np.array([counts[r["action"]] ** -alpha for r in meta], dtype=np.float64)
    return w / w.mean()


class PackedDataset(torch.utils.data.Dataset):
    def __init__(self, packed_dir, split, type_probs, hflip=True, seed=0):
        self.images_path = Path(packed_dir) / f"{split}_images.npy"
        self.meta = read_meta(Path(packed_dir) / f"{split}_meta.jsonl")
        self.images = None  # opened lazily, once per worker process
        n = np.load(self.images_path, mmap_mode="r").shape[0]
        if n != len(self.meta):
            raise ValueError(f"{self.images_path}: {n} images but {len(self.meta)} meta rows")
        self.type_probs, self.hflip, self.seed = type_probs, hflip, seed

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, i):
        if self.images is None:
            self.images = np.load(self.images_path, mmap_mode="r")
        rng = random.Random()  # workers get distinct torch seeds; seed python RNG from torch
        rng.seed(torch.randint(0, 2**62, (1,)).item())
        x = torch.from_numpy(np.array(self.images[i])).permute(2, 0, 1).float().div_(127.5).sub_(1.0)
        if self.hflip and rng.random() < 0.5:
            x = x.flip(-1)
        return x, pick_caption(self.meta[i]["captions"], self.type_probs, rng)


class DeviceBatches:
    """Endless training batches drawn from a copy of the whole packed split held
    on `device` (70k x 128 x 128 x 3 uint8 = 3.5 GB on the GPU).

    Replaces a DataLoader: no worker processes, and no reads from the network
    filesystem during training (memory-mapped random reads from /janaki left the
    GPU idle most of the time in the smoke run). Indices are drawn with
    replacement by `weights` (rare-action oversampling); flips and scaling to
    [-1, 1] happen on the device; captions are picked on the CPU."""

    def __init__(self, packed_dir, split, type_probs, weights, batch_size, device, hflip=True, seed=0):
        self.meta = read_meta(Path(packed_dir) / f"{split}_meta.jsonl")
        images = np.load(Path(packed_dir) / f"{split}_images.npy")  # one sequential read into RAM
        if images.shape[0] != len(self.meta):
            raise ValueError(f"{split}: {images.shape[0]} images but {len(self.meta)} meta rows")
        self.images = torch.from_numpy(images).to(device)  # (N, H, W, 3) uint8
        self.weights = torch.as_tensor(weights, dtype=torch.float32, device=device)
        self.type_probs, self.batch_size, self.device, self.hflip = type_probs, batch_size, device, hflip
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.rng = random.Random(seed)

    def __iter__(self):
        return self

    def __next__(self):
        idx = torch.multinomial(self.weights, self.batch_size, replacement=True, generator=self.gen)
        x = self.images[idx].permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)
        if self.hflip:
            flip = torch.rand(self.batch_size, device=self.device, generator=self.gen) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)
        caps = [pick_caption(self.meta[i]["captions"], self.type_probs, self.rng) for i in idx.tolist()]
        return x, caps
