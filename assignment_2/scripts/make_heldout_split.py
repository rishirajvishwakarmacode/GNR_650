"""
Build a fixed held-out test set from the labelled data: N images per class (default 2 ->
100 images for 50 classes), chosen with a fixed seed, plus a separate training folder with
every OTHER labelled image, so a temporary Component 3 bundle fitted on that folder never
sees the held-out images.

    python scripts/make_heldout_split.py --data-root /path/to/dataset/labelled_data

Writes to --out-dir (default results/heldout):
    test.csv        id,file_path         (input for test.py; absolute paths)
    truth.csv       id,label             (labels from the class folders; verify / fix by hand)
    review.csv      id,file_path,label   (same rows, convenient for checking the labels)
    train.csv       id,file_path,label,dest_path   (the remaining, NON-held-out images;
                    absolute source paths and where each one is copied to)
    manifest.json   seed, source root, per-class counts, held-out file list
    train_data/     class_<n>/ folders: copies of every image listed in train.csv
                    (--link-mode symlink makes links instead of copies)

train_data is built FROM train.csv, so the CSV is the exact record of what the temporary
bundle trains on. The same copy can be redone by hand from the CSV:
    tail -n +2 results/heldout/train.csv | while IFS=, read -r id src label dst; do
        mkdir -p "$(dirname "$dst")" && cp "$src" "$dst"; done

Then fit a TEMPORARY bundle on train_data (never the real artifacts path):
    python component_3/fit_submission.py --data-root results/heldout/train_data \
        --output results/heldout/temp_bundle/ood_bundle.pt ...
    python test.py --test-csv results/heldout/test.csv --output-path results/heldout/pred \
        --bundle results/heldout/temp_bundle/ood_bundle.pt
    python scripts/eval_predictions.py --predictions results/heldout/pred/predictions.csv \
        --ground-truth results/heldout/truth.csv

The selection is deterministic for a given seed and data root. An existing out-dir is never
silently replaced; pass --force to rebuild it.
"""

import argparse
import csv
import json
import os
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.labelled_dataset import LabelledImageDataset

DEFAULT_SEED = 2026


def select_heldout(samples, per_class, seed):
    by_class = defaultdict(list)
    for path, label in samples:
        by_class[label].append(path)
    rng = random.Random(seed)
    heldout = []
    for label in sorted(by_class):
        paths = sorted(by_class[label])
        if len(paths) <= per_class:
            raise ValueError(f"class {label} has only {len(paths)} images; "
                             f"cannot hold out {per_class} and still train on it")
        heldout.extend((p, label) for p in sorted(rng.sample(paths, per_class)))
    return heldout


def link_or_copy(src, dst, mode):
    if mode == "symlink":
        try:
            os.symlink(src, dst)
            return "symlink"
        except OSError:
            pass
    shutil.copy2(src, dst)
    return "copy"


def main():
    parser = argparse.ArgumentParser(description="Fixed held-out split of the labelled data.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "heldout"))
    parser.add_argument("--per-class", type=int, default=2)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--link-mode", default="copy", choices=["copy", "symlink"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    data_root = Path(args.data_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        if not args.force:
            print(f"{out_dir} already exists; keeping the existing held-out split. "
                  f"Use --force to rebuild it.")
            sys.exit(1)
        shutil.rmtree(out_dir)

    dataset = LabelledImageDataset(str(data_root))
    samples = [(Path(p).resolve(), label) for p, label in dataset.samples]
    heldout = select_heldout(samples, args.per_class, args.seed)
    heldout_set = {p for p, _ in heldout}
    remaining = [(p, label) for p, label in samples if p not in heldout_set]
    assert len(remaining) + len(heldout) == len(samples)
    folder_of = {label: name for name, label in dataset.class_to_idx.items()}

    out_dir.mkdir(parents=True)
    rows = [(str(i), str(p), label) for i, (p, label) in enumerate(heldout)]
    with open(out_dir / "test.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "file_path"])
        w.writerows((i, p) for i, p, _ in rows)
    with open(out_dir / "truth.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "label"])
        w.writerows((i, label) for i, _, label in rows)
    with open(out_dir / "review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "file_path", "label"])
        w.writerows(rows)

    train_root = out_dir / "train_data"
    train_csv = out_dir / "train.csv"
    with open(train_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "file_path", "label", "dest_path"])
        for i, (path, label) in enumerate(remaining):
            w.writerow([i, str(path), label, str(train_root / folder_of[label] / path.name)])

    modes = set()
    with open(train_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            src, dst = Path(row["file_path"]), Path(row["dest_path"])
            dst.parent.mkdir(parents=True, exist_ok=True)
            modes.add(link_or_copy(src, dst, args.link_mode))

    check = LabelledImageDataset(str(train_root))
    train_paths = {Path(p).resolve() for p, _ in check.samples}
    assert len(check.samples) == len(remaining)
    assert check.num_classes == dataset.num_classes
    assert not (train_paths & heldout_set)

    per_class_train = defaultdict(int)
    for _, label in check.samples:
        per_class_train[label] += 1
    manifest = {
        "seed": args.seed,
        "per_class": args.per_class,
        "source_data_root": str(data_root),
        "num_classes": dataset.num_classes,
        "total_images": len(samples),
        "heldout_images": len(heldout),
        "train_images": len(remaining),
        "train_link_mode": sorted(modes),
        "min_train_images_per_class": min(per_class_train.values()),
        "heldout": [{"id": i, "file_path": p, "label": label} for i, p, label in rows],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"source: {data_root} | {len(samples)} images, {dataset.num_classes} classes")
    print(f"held out: {len(heldout)} ({args.per_class} per class, seed {args.seed})")
    print(f"train folder: {len(remaining)} images ({'/'.join(sorted(modes))}), "
          f"min {manifest['min_train_images_per_class']} per class -> {train_root}")
    print("checks: no overlap between held-out and train folder, all classes kept")
    print(f"wrote {out_dir / 'test.csv'}, truth.csv, review.csv, train.csv, manifest.json")


if __name__ == "__main__":
    main()
