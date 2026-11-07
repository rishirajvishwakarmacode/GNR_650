"""Detection-based filtering and square cropping around the dog(s).

The crop keeps context (the bench, the street) because test prompts describe
settings: the square side is the dog box times a context factor, never smaller
than a fraction of the image's short side, never larger than the short side.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from .common import load_rgb
from .imagefilters import laplacian_variance


def box_area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersect(a, b):
    return [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]


def union_box(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def square_crop(w, h, box, context, min_side_frac):
    """Square crop [x0, y0, x1, y1] inside a w x h image around box."""
    bw, bh = box[2] - box[0], box[3] - box[1]
    short = min(w, h)
    side = max(bw, bh) * context
    side = min(max(side, short * min_side_frac), short)
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    x0 = min(max(cx - side / 2, 0.0), w - side)
    y0 = min(max(cy - side / 2, 0.0), h - side)
    x0, y0, side = int(round(x0)), int(round(y0)), int(round(side))
    side = min(side, w - x0, h - y0)
    return [x0, y0, x0 + side, y0 + side]


def analyze(dets, w, h, cfg):
    """Turn raw detections into a crop decision.

    Returns (summary, reject_reason or None). summary holds the crop box and
    the numbers used for the decision, so thresholds can be audited later."""
    dogs = sorted((d for d in dets if d["label"] == "dog" and d["score"] >= cfg["dog_threshold"]),
                  key=lambda d: -d["score"])
    if not dogs:
        return {"n_dogs": 0}, "no_dog"
    top = dogs[0]
    top_area = box_area(top["box"])
    # secondary dogs join the crop if they are confident and not tiny background dogs
    group = [d for d in dogs
             if d["score"] >= cfg["secondary_dog_rel_score"] * top["score"]
             and box_area(d["box"]) >= cfg["secondary_dog_rel_area"] * top_area]
    ubox = union_box([d["box"] for d in group])
    summary = {"n_dogs": len(group), "dog_score": round(top["score"], 4),
               "dog_area_frac": round(top_area / (w * h), 4)}
    if summary["dog_area_frac"] < cfg["min_dog_area_frac"]:
        return summary, "dog_too_small"
    cats = [d["score"] for d in dets if d["label"] == "cat"]
    if cats and max(cats) >= cfg["cat_threshold"] and max(cats) > top["score"]:
        return summary, "cat_not_dog"

    crop = square_crop(w, h, ubox, cfg["context"], cfg["min_side_frac"])
    side = crop[2] - crop[0]
    cut = 1.0 - box_area(intersect(ubox, crop)) / max(box_area(ubox), 1e-6)
    crop_area = side * side
    dog_in_crop = box_area(intersect(top["box"], crop)) / crop_area
    persons = [box_area(intersect(d["box"], crop)) / crop_area
               for d in dets if d["label"] == "person" and d["score"] >= cfg["person_threshold"]]
    person_frac = max(persons) if persons else 0.0
    summary.update(crop_box=crop, crop_side=side, crop_area_frac=round(crop_area / (w * h), 4),
                   cut_frac=round(cut, 4), person_frac=round(person_frac, 4))
    if side < cfg["min_crop_side"]:
        return summary, "crop_too_small"
    if cut > cfg["max_cut_frac"]:
        return summary, "dog_cut_off"
    if person_frac > cfg["max_person_frac"] and person_frac > dog_in_crop:
        return summary, "person_dominant"
    return summary, None


def crop_one(args):
    """Worker: decide, crop, resize, save. Never raises."""
    rec, data_root, out_dir, cfg = args
    out = dict(rec)
    try:
        summary, reason = analyze(rec["dets"], rec["width"], rec["height"], cfg)
        out.update(summary)
        out.pop("dets", None)
        if reason:
            out["status"] = reason
            return out
        img = load_rgb(Path(data_root) / rec["path"])
        if img.size != (rec["width"], rec["height"]):
            out["status"] = "size_changed"
            return out
        size = cfg["out_size"]
        crop = img.crop(tuple(summary["crop_box"])).resize((size, size), Image.LANCZOS)
        rel = f"crops/{rec['id']}.png"
        dest = Path(out_dir) / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        crop.save(dest)
        out.update(crop_path=rel, blur=round(laplacian_variance(crop), 2), status="ok")
    except Exception as e:  # noqa: BLE001
        out["status"] = f"error:{type(e).__name__}:{str(e)[:120]}"
    return out
