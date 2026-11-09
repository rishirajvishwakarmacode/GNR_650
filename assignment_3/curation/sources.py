"""Source datasets: how to fetch each one and how to enumerate its images.

Every source yields candidate records:
    {id, source, path (relative to data_root), breed, license, human_captions, extra}

Breed labels come from the dataset annotations (reliable). Bounding boxes are
NOT taken from the datasets: one detector (OWLv2) is run on every source so the
crop rule is identical across sources.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

from .common import IMAGE_EXTS, image_id
from .download import DownloadError, http_download, download_many, safe_extract

STANFORD_OFFICIAL = "http://vision.stanford.edu/aditya86/ImageNetDogs/images.tar"
STANFORD_HF_REPO = "Voxel51/StanfordDogs"  # mirror, used when the official server is down
TSINGHUA_LOWRES = "https://cloud.tsinghua.edu.cn/f/80013ef29c5f42728fc8/?dl=1"
OXFORD_PETS = "https://thor.robots.ox.ac.uk/datasets/pets/images.tar.gz"
COCO_ANNOTATIONS = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_DOG_CATEGORY = 18

LICENSES = {
    "stanford_dogs": "ImageNet terms (non-commercial research/education)",
    "tsinghua_dogs": "academic use, cite Zou et al. 2020",
    "oxford_pets": "CC BY-SA 4.0 (image copyright remains with owners)",
}


def _images_under(root):
    return sorted(p for p in Path(root).rglob("*")
                  if p.suffix.lower() in IMAGE_EXTS and p.is_file()
                  and not p.name.startswith("._"))


def _record(source, data_root, path, breed=None, license=None, captions=None, extra=None):
    rel = Path(path).relative_to(data_root).as_posix()
    return {
        "id": image_id(source, rel),
        "source": source,
        "path": rel,
        "breed": breed,
        "license": license or LICENSES.get(source),
        "human_captions": captions or [],
        "extra": extra or {},
    }


# --------------------------------------------------
# Stanford Dogs (20,580 images, 120 breeds)
# --------------------------------------------------
def fetch_stanford(data_root, cfg, log):
    raw = Path(data_root) / "raw" / "stanford_dogs"
    if cfg.get("use_official", False):  # the Stanford server has returned 503 since 2026-11
        try:
            tar = http_download(STANFORD_OFFICIAL, raw / "images.tar", retries=2, log=log)
            safe_extract(tar, raw / "official", log=log)
            return
        except DownloadError as e:
            log(f"[stanford_dogs] official server failed ({e}); using HF mirror {STANFORD_HF_REPO}")
    from huggingface_hub import get_token, snapshot_download
    log(f"[stanford_dogs] HF mirror {STANFORD_HF_REPO}: "
        + ("using your HF token" if get_token() else "no HF token (anonymous, stricter rate limit)"))
    for attempt in range(1, 11):  # snapshot_download skips finished files, so retrying resumes
        try:
            snapshot_download(repo_id=STANFORD_HF_REPO, repo_type="dataset",
                              local_dir=str(raw / "hf"), max_workers=cfg.get("hf_workers", 8),
                              allow_patterns=["samples.json", "data/*"])
            return
        except Exception as e:  # noqa: BLE001 - rate limits / transient network
            log(f"[stanford_dogs] HF attempt {attempt}/10 failed: {e}; retrying in 60 s")
            time.sleep(60)
    raise DownloadError("Stanford Dogs: HF mirror download failed 10 times")


def enumerate_stanford(data_root, cfg):
    raw = Path(data_root) / "raw" / "stanford_dogs"
    official = raw / "official"
    if official.exists():
        # Images/n02085620-Chihuahua/n02085620_10074.jpg
        for p in _images_under(official):
            breed = p.parent.name.split("-", 1)[-1].replace("_", " ")
            yield _record("stanford_dogs", data_root, p, breed=breed.lower())
        return
    samples = raw / "hf" / "samples.json"
    if not samples.exists():
        return
    for s in json.loads(samples.read_text(encoding="utf-8"))["samples"]:
        p = raw / "hf" / s["filepath"]
        if p.exists():
            label = (s.get("ground_truth") or {}).get("label")
            yield _record("stanford_dogs", data_root, p,
                          breed=label.replace("_", " ").lower() if label else None)


# --------------------------------------------------
# Tsinghua Dogs (70,428 images, 130 breeds; low-res pack, median short side ~330 px)
# --------------------------------------------------
def fetch_tsinghua(data_root, cfg, log):
    raw = Path(data_root) / "raw" / "tsinghua_dogs"
    z = http_download(TSINGHUA_LOWRES, raw / "low-resolution.zip", log=log)
    safe_extract(z, raw / "extracted", log=log)


def enumerate_tsinghua(data_root, cfg):
    root = Path(data_root) / "raw" / "tsinghua_dogs" / "extracted"
    if not root.exists():
        return
    # .../1043-n000001-Shiba_Dog/n100001.jpeg
    for p in _images_under(root):
        breed = p.parent.name.split("-", 2)[-1].replace("_", " ").lower()
        yield _record("tsinghua_dogs", data_root, p, breed=breed)


# --------------------------------------------------
# Oxford-IIIT Pet (dog breeds only: file names starting lowercase are dogs)
# --------------------------------------------------
def fetch_oxford(data_root, cfg, log):
    raw = Path(data_root) / "raw" / "oxford_pets"
    t = http_download(OXFORD_PETS, raw / "images.tar.gz", log=log)
    safe_extract(t, raw / "extracted", log=log)


def enumerate_oxford(data_root, cfg):
    root = Path(data_root) / "raw" / "oxford_pets" / "extracted"
    if not root.exists():
        return
    for p in _images_under(root):
        if not p.name[0].islower():  # cat breeds are capitalised
            continue
        breed = p.stem.rsplit("_", 1)[0].replace("_", " ").lower()
        yield _record("oxford_pets", data_root, p, breed=breed)


# --------------------------------------------------
# COCO 2017 images containing a dog (with 5 human captions each)
# --------------------------------------------------
def fetch_coco(data_root, cfg, log):
    raw = Path(data_root) / "raw" / "coco"
    z = http_download(COCO_ANNOTATIONS, raw / "annotations_trainval2017.zip", log=log)
    safe_extract(z, raw, log=log)
    index_path = raw / "dog_index.json"
    if not index_path.exists():
        index = build_coco_dog_index(raw / "annotations", cfg.get("splits", ["train2017", "val2017"]))
        index_path.write_text(json.dumps(index), encoding="utf-8")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    items = [(e["url"], raw / "images" / e["split"] / e["file_name"]) for e in index]
    log(f"[coco] {len(items)} dog images to fetch")
    failures = download_many(items, workers=cfg.get("download_workers", 16), log=log)
    if failures:
        log(f"[coco] {len(failures)} images failed (skipped), e.g. {failures[:2]}")


def build_coco_dog_index(ann_dir, splits):
    """Scan COCO instance + caption JSON for images with a dog. Peak RAM ~4 GB
    while instances_train2017.json is loaded."""
    index = []
    for split in splits:
        inst = json.loads((Path(ann_dir) / f"instances_{split}.json").read_text(encoding="utf-8"))
        dog_ids = {a["image_id"] for a in inst["annotations"] if a["category_id"] == COCO_DOG_CATEGORY}
        lic = {l["id"]: l["name"] for l in inst.get("licenses", [])}
        images = {im["id"]: im for im in inst["images"] if im["id"] in dog_ids}
        del inst
        caps = json.loads((Path(ann_dir) / f"captions_{split}.json").read_text(encoding="utf-8"))
        by_img = {}
        for a in caps["annotations"]:
            if a["image_id"] in images:
                by_img.setdefault(a["image_id"], []).append(a["caption"].strip())
        for iid, im in sorted(images.items()):
            index.append({"split": split, "image_id": iid, "file_name": im["file_name"],
                          "url": im["coco_url"], "license": lic.get(im.get("license"), "unknown"),
                          "captions": by_img.get(iid, [])})
    return index


def enumerate_coco(data_root, cfg):
    raw = Path(data_root) / "raw" / "coco"
    index_path = raw / "dog_index.json"
    if not index_path.exists():
        return
    for e in json.loads(index_path.read_text(encoding="utf-8")):
        p = raw / "images" / e["split"] / e["file_name"]
        if p.exists():
            yield _record("coco", data_root, p, breed=None,
                          license=f"COCO image: {e['license']}; captions CC BY 4.0",
                          captions=e["captions"], extra={"coco_image_id": e["image_id"]})


# --------------------------------------------------
# Open Images V7: real-world photos with a (non-depiction) Dog box. Adds the
# action/scene variety the breed datasets lack. Images are CC BY 2.0.
# --------------------------------------------------
OI_DOG = "/m/0bt9lr"
OI_BASE = "https://storage.googleapis.com/openimages"
OI_FILES = {  # split -> (bbox annotations, image metadata with licence/author/rotation)
    "train": (f"{OI_BASE}/v6/oidv6-train-annotations-bbox.csv",
              f"{OI_BASE}/2018_04/train/train-images-boxable-with-rotation.csv"),
    "validation": (f"{OI_BASE}/v5/validation-annotations-bbox.csv",
                   f"{OI_BASE}/2018_04/validation/validation-images-with-rotation.csv"),
    "test": (f"{OI_BASE}/v5/test-annotations-bbox.csv",
             f"{OI_BASE}/2018_04/test/test-images-with-rotation.csv"),
}
OI_IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg"


def fetch_open_images(data_root, cfg, log):
    raw = Path(data_root) / "raw" / "open_images"
    splits = cfg.get("splits", ["train", "validation", "test"])
    for split in splits:
        for url in OI_FILES[split]:
            http_download(url, raw / "annotations" / url.rsplit("/", 1)[1], log=log)
    index_path = raw / "dog_index.json"
    if not index_path.exists():
        index = []
        for split in splits:
            bbox_url, meta_url = OI_FILES[split]
            part = build_open_images_index(raw / "annotations" / bbox_url.rsplit("/", 1)[1],
                                           raw / "annotations" / meta_url.rsplit("/", 1)[1], split)
            log(f"[open_images] {split}: {len(part)} dog images")
            index += part
        if cfg.get("max_images"):
            index = random.Random(0).sample(index, min(cfg["max_images"], len(index)))
        index_path.write_text(json.dumps(index), encoding="utf-8")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    items = [(OI_IMAGE_URL.format(split=e["split"], image_id=e["image_id"]),
              raw / "images" / e["split"] / f"{e['image_id']}.jpg") for e in index]
    log(f"[open_images] {len(items)} dog images to fetch (shrunk to <= {cfg.get('max_side', 1024)} px)")
    failures = download_many(items, workers=cfg.get("download_workers", 32), log=log,
                             post=lambda src, dst: shrink_image(src, dst, cfg.get("max_side", 1024)))
    if failures:
        log(f"[open_images] {len(failures)} images failed (skipped), e.g. {failures[:2]}")


def build_open_images_index(bbox_csv, meta_csv, split):
    """Stream the (2.3 GB for train) annotation CSV: images with at least one Dog
    box that is not a depiction (drawing/toy/statue). Then drop images whose
    metadata says they need rotating to be upright."""
    import csv
    ids = set()
    with open(bbox_csv, newline="", encoding="utf-8") as f:
        rd = csv.reader(f)
        h = next(rd)
        i_id, i_lab, i_dep = h.index("ImageID"), h.index("LabelName"), h.index("IsDepiction")
        for row in rd:
            if row[i_lab] == OI_DOG and row[i_dep] != "1":
                ids.add(row[i_id])
    index = []
    with open(meta_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["ImageID"] not in ids:
                continue
            if row.get("Rotation", "") not in ("", "0", "0.0"):
                continue
            index.append({"split": split, "image_id": row["ImageID"], "license": row.get("License", ""),
                          "author": row.get("Author", ""), "landing_url": row.get("OriginalLandingURL", "")})
    return index


def shrink_image(src, dst, max_side):
    """Downloaded full-size photo -> JPEG with longest side <= max_side, EXIF
    orientation applied. Written to a temp name first so a crash never leaves a
    truncated file that would look finished."""
    from PIL import Image
    from .common import load_rgb
    img = load_rgb(src)
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.LANCZOS)
    tmp = Path(dst).with_name(Path(dst).name + ".tmp")
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    img.save(tmp, format="JPEG", quality=95)
    tmp.replace(dst)


def enumerate_open_images(data_root, cfg):
    raw = Path(data_root) / "raw" / "open_images"
    index_path = raw / "dog_index.json"
    if not index_path.exists():
        return
    for e in json.loads(index_path.read_text(encoding="utf-8")):
        p = raw / "images" / e["split"] / f"{e['image_id']}.jpg"
        if p.exists():
            yield _record("open_images", data_root, p, breed=None,
                          license=f"CC BY 2.0 ({e['license']}); author: {e['author']}",
                          extra={"oi_image_id": e["image_id"], "landing_url": e["landing_url"]})


SOURCES = {
    "stanford_dogs": (fetch_stanford, enumerate_stanford),
    "tsinghua_dogs": (fetch_tsinghua, enumerate_tsinghua),
    "oxford_pets": (fetch_oxford, enumerate_oxford),
    "coco": (fetch_coco, enumerate_coco),
    "open_images": (fetch_open_images, enumerate_open_images),
}


def enumerate_all(data_root, sources_cfg, limit=None, seed=0):
    """All enabled sources. With limit, a deterministic random subset per source."""
    out = []
    for name, (_, enum_fn) in SOURCES.items():
        scfg = sources_cfg.get(name, {})
        if not scfg.get("enabled", False):
            continue
        rows = list(enum_fn(data_root, scfg))
        if limit is not None and len(rows) > limit:
            rows = random.Random(f"{seed}-{name}").sample(rows, limit)
        out.extend(rows)
    return out
