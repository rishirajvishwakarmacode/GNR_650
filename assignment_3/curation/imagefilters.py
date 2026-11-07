"""CPU image checks used by the ingest and crop stages."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .common import file_md5, load_rgb


def is_grayscale(img, tol=3.0):
    """True if the RGB channels are (almost) identical: B/W photos stored as RGB."""
    small = np.asarray(img.resize((64, 64), Image.BILINEAR), dtype=np.float32)
    rg = np.abs(small[..., 0] - small[..., 1]).mean()
    gb = np.abs(small[..., 1] - small[..., 2]).mean()
    return max(rg, gb) < tol


def laplacian_variance(img):
    """Sharpness score: variance of the 4-neighbour Laplacian of the grey image.
    Low values mean blur. Only comparable between images of the same size."""
    g = np.asarray(img.convert("L"), dtype=np.float32)
    lap = (g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1] - 4.0 * g[1:-1, 1:-1])
    return float(lap.var())


def ingest_one(args):
    """Worker for the ingest stage. Never raises: returns the record with
    status 'ok' or a reject reason so one bad file cannot stop the pool."""
    rec, data_root, cfg = args
    import imagehash  # imported in the worker so the main process stays light

    out = dict(rec)
    path = Path(data_root) / rec["path"]
    try:
        img = load_rgb(path)
        w, h = img.size
        out.update(width=w, height=h)
        if min(w, h) < cfg["min_short_side"]:
            out["status"] = "too_small"
        elif max(w, h) / min(w, h) > cfg["max_aspect"]:
            out["status"] = "bad_aspect"
        elif is_grayscale(img, cfg.get("gray_tol", 3.0)):
            out["status"] = "grayscale"
        else:
            out["md5"] = file_md5(path)
            out["phash"] = str(imagehash.phash(img))
            out["status"] = "ok"
    except Exception as e:  # noqa: BLE001 - corrupt / truncated / bomb images
        out["status"] = f"error:{type(e).__name__}:{str(e)[:120]}"
    return out
