"""Shared helpers: logging, JSONL manifests, image loading, worker counts."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from PIL import Image, ImageOps

# Refuse decompression bombs (~11k x 11k); real dataset photos are far smaller.
Image.MAX_IMAGE_PIXELS = 120_000_000

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class Logger:
    """Timestamped logger writing to stdout and an append-only log file.
    The file is opened per line, so nothing is lost if the job is killed and
    no handle is held open between messages."""

    def __init__(self, log_path=None):
        self.log_path = Path(log_path) if log_path else None
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def info(self, message):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        print(line, flush=True)
        if self.log_path is not None:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")

    def warn(self, message):
        self.info(f"WARNING: {message}")

    def close(self):
        pass


# --------------------------------------------------
# JSONL manifests
# --------------------------------------------------
def read_jsonl(path):
    """Read a JSONL file. A truncated *last* line (job killed mid-write) is
    dropped; a corrupt line anywhere else raises, since that is real damage."""
    path = Path(path)
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()
    rows = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                break
            raise ValueError(f"{path}: corrupt JSON on line {i + 1}")
    return rows


def write_jsonl_atomic(path, rows):
    """Write rows to <path>.tmp then rename, so readers never see half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class JsonlAppender:
    """Append-only JSONL writer for resumable stages. Each row is flushed so a
    killed job loses at most the row being written."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _repair_truncated_tail(self.path)
        self._f = open(self.path, "a", encoding="utf-8")

    def write(self, row):
        self._f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._f.flush()

    def close(self):
        self._f.flush()
        os.fsync(self._f.fileno())
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _repair_truncated_tail(path):
    """Cut a partial final line so new rows do not get glued onto it."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with open(path, "rb+") as f:
        data = f.read()
        if data.endswith(b"\n"):
            return
        cut = data.rfind(b"\n") + 1
        f.seek(cut)
        f.truncate()


def done_ids(path, key="id"):
    return {row[key] for row in read_jsonl(path)}


def config_hash(obj):
    return hashlib.sha1(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:12]


# --------------------------------------------------
# Images
# --------------------------------------------------
def load_rgb(path):
    """Open an image as RGB with EXIF orientation applied.

    Every stage loads through this function so that boxes computed in one stage
    line up with pixels read in another. Transparent images are composited on
    white. Raises on unreadable files."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im)
        return im.convert("RGB")


def image_id(source, relpath):
    """Stable id from source name + path inside the source."""
    digest = hashlib.sha1(str(relpath).replace("\\", "/").encode()).hexdigest()[:12]
    return f"{source}_{digest}"


def file_md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def num_workers(requested=0):
    """0 means auto: SLURM allocation if present, else all CPUs."""
    if requested and requested > 0:
        return requested
    slurm = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm and slurm.isdigit():
        return int(slurm)
    return os.cpu_count() or 1
