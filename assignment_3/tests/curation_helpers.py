"""Shared fixtures for the curation tests: synthetic images, a fake source tree
laid out like the real downloads, and fake GPU models."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CONFIG_PATH = REPO_ROOT / "configs" / "curation_dogs.json"


def rand_image(w=320, h=256, seed=0):
    """Blocky random colour image: distinct pHash per seed, survives resizing."""
    rng = np.random.default_rng(seed)
    blocks = rng.integers(0, 256, size=(h // 32 + 1, w // 32 + 1, 3), dtype=np.uint8)
    arr = np.kron(blocks, np.ones((32, 32, 1), dtype=np.uint8))[:h, :w]
    noise = rng.integers(-20, 20, size=arr.shape)
    return Image.fromarray(np.clip(arr.astype(int) + noise, 0, 255).astype(np.uint8), "RGB")


def make_config(data_root, workers=1):
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    cfg = copy.deepcopy(cfg)
    cfg["data_root"] = str(data_root)
    cfg["hf_home"] = None
    cfg["num_workers"] = workers
    cfg["detect"]["batch_size"] = 4
    cfg["score"]["batch_size"] = 4
    cfg["caption"]["chunk_size"] = 4
    cfg["caption_score"]["batch_size"] = 8
    return cfg


def build_fake_sources(data_root):
    """Small tree mimicking every source's real layout, with known bad files.
    Returns a dict of expectations."""
    root = Path(data_root) / "raw"
    seed = 100
    # Stanford (official tar layout)
    for breed in ("n02085620-Chihuahua", "n02099601-golden_retriever"):
        d = root / "stanford_dogs" / "official" / "Images" / breed
        d.mkdir(parents=True)
        for i in range(3):
            seed += 1
            rand_image(seed=seed).save(d / f"{breed.split('-')[0]}_{i}.jpg", quality=95)
    # Tsinghua
    d = root / "tsinghua_dogs" / "extracted" / "low-resolution" / "1043-n000001-Shiba_Dog"
    d.mkdir(parents=True)
    for i in range(4):
        seed += 1
        rand_image(seed=seed).save(d / f"n10000{i}.jpeg", quality=95)
    (d / "broken.jpg").write_bytes(b"not a jpeg at all")              # corrupt -> error
    rand_image(100, 80, seed=999).save(d / "tiny.jpg")                 # too small
    Image.new("RGB", (320, 256), (120, 120, 120)).save(d / "grey.jpg") # grayscale
    # Oxford pets: lowercase = dog, Capitalised = cat
    d = root / "oxford_pets" / "extracted" / "images"
    d.mkdir(parents=True)
    for i in range(3):
        seed += 1
        rand_image(seed=seed).save(d / f"beagle_{i}.jpg", quality=95)
    rand_image(seed=777).save(d / "Abyssinian_1.jpg")                  # cat breed: excluded
    # exact duplicate of beagle_0 under another name
    (d / "beagle_99.jpg").write_bytes((d / "beagle_0.jpg").read_bytes())
    # near duplicate: beagle_1 re-encoded at low JPEG quality (md5 differs)
    Image.open(d / "beagle_1.jpg").save(d / "beagle_98.jpg", quality=60)
    # COCO: index + images
    coco = root / "coco"
    (coco / "images" / "train2017").mkdir(parents=True)
    index = []
    for i in range(2):
        seed += 1
        name = f"00000000{i}.jpg"
        rand_image(400, 300, seed=seed).save(coco / "images" / "train2017" / name, quality=95)
        index.append({"split": "train2017", "image_id": i, "file_name": name, "url": "http://x",
                      "license": "Attribution License",
                      "captions": ["A dog sitting on a bench.", "A brown dog on a park bench"]})
    (coco / "dog_index.json").write_text(json.dumps(index), encoding="utf-8")
    # Open Images: index + shrunk images (one listed in the index but never downloaded)
    oi = root / "open_images"
    (oi / "images" / "train").mkdir(parents=True)
    oi_index = []
    for i in range(3):
        seed += 1
        iid = f"00000000000000{i:02d}"
        if i < 2:
            rand_image(400, 300, seed=seed).save(oi / "images" / "train" / f"{iid}.jpg", quality=95)
        oi_index.append({"split": "train", "image_id": iid, "license": "https://creativecommons.org/licenses/by/2.0/",
                         "author": "someone", "landing_url": "https://www.flickr.com/x"})
    (oi / "dog_index.json").write_text(json.dumps(oi_index), encoding="utf-8")
    return {"n_candidates": 6 + 7 + 5 + 2 + 2, "n_exact_dup": 1, "n_near_dup": 1, "n_bad": 3}


# --------------------------------------------------
# Fake models
# --------------------------------------------------
class FakeDetector:
    """One confident dog in the middle half of every image."""

    def __init__(self):
        self.calls = 0

    def __call__(self, px, sizes, score_thr, iou_thr):
        self.calls += 1
        return [[{"label": "dog", "score": 0.8, "box": [w * 0.25, h * 0.25, w * 0.75, h * 0.75]},
                 {"label": "person", "score": 0.2, "box": [0, 0, 10, 10]}] for w, h in sizes]


def _vec(seed, dim):
    v = np.random.default_rng(seed).normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


class FakeScorer:
    def __init__(self):
        import torch
        self.torch = torch

    def score_images(self, px):
        t = self.torch
        pooled = t.nn.functional.adaptive_avg_pool2d(px.float(), 4).flatten(1)
        emb = t.nn.functional.normalize(t.cat([pooled, t.zeros(len(px), 768 - pooled.shape[1])], 1), dim=-1)
        aes = 5.0 + px.float().mean(dim=(1, 2, 3))
        return emb, t.full((len(px),), 0.9), ["photo"] * len(px), t.zeros(len(px)), aes

    def embed_text(self, texts):
        seeds = [int(hashlib.md5(s.encode()).hexdigest()[:8], 16) for s in texts]
        return self.torch.from_numpy(np.stack([_vec(s, 768) for s in seeds]))


class FakeSscd:
    """Identical crops -> identical embeddings, different crops -> ~orthogonal."""

    def __init__(self):
        import torch
        self.torch = torch

    def __call__(self, px):
        t = self.torch
        pooled = t.nn.functional.adaptive_avg_pool2d(px.float(), 8).flatten(1)
        pooled = pooled - pooled.mean(dim=1, keepdim=True)
        pad = t.zeros(len(px), 512 - pooled.shape[1])
        return t.nn.functional.normalize(t.cat([pooled, pad], 1), dim=-1)


GOOD_JSON = json.dumps({
    "num_dogs": 1, "dog_description": "a brown dog", "action": "sitting", "setting": "on a bench",
    "objects": ["bench"], "short_captions": ["a brown dog sitting on a bench", "a dog on a bench",
                                             "a dog resting on a wooden bench"],
    "medium_caption": "a brown dog with short fur sitting calmly on a wooden park bench",
    "long_caption": "a brown dog sits on a wooden bench in a park. trees are behind it."})


class FakeCaptioner:
    """Valid JSON, wrapped in chatter. Optionally: garbage on the first try for
    every k-th item (exercises the retry), or crash after n generate() calls."""

    def __init__(self, garbage_every=0, crash_after=None, always_garbage=False):
        self.garbage_every, self.crash_after, self.always_garbage = garbage_every, crash_after, always_garbage
        self.calls, self.items_seen = 0, 0

    def generate(self, items, temperature=0.0):
        self.calls += 1
        if self.crash_after is not None and self.calls > self.crash_after:
            raise RuntimeError("simulated node failure")
        out = []
        for _ in items:
            self.items_seen += 1
            bad = self.always_garbage or (temperature == 0.0 and self.garbage_every
                                          and self.items_seen % self.garbage_every == 0)
            out.append("I cannot describe this." if bad else "Sure! ```json\n" + GOOD_JSON + "\n```")
        return out


def fake_factories(captioner=None):
    return {"detector": lambda ctx: FakeDetector(), "scorer": lambda ctx: FakeScorer(),
            "sscd": lambda ctx: FakeSscd(), "text_scorer": lambda ctx: FakeScorer(),
            "captioner": lambda ctx: captioner or FakeCaptioner()}


def run_all(module_globals):
    """Plain runner: python tests/test_x.py runs every test_* function."""
    import traceback
    tests = [(n, f) for n, f in module_globals.items() if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return failed
