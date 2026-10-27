"""
Pick a tiny, fixed test set (default 15 images, each from a different class) out of the
held-out split made by make_heldout_split.py, so every image is one no bundle fitted on
results/heldout/train_data has seen. Small enough to verify every label by eye.

    python scripts/make_mini_test.py

Writes to --out-dir (default results/heldout/mini15):
    test.csv     id,file_path              (input for test.py)
    truth.csv    id,label                  (folder labels: check each image, fix wrong ones,
                                            use 50 for an image that belongs to no class)
    review.csv   id,file_path,folder_label,image
    images/      copies named <id>_class<label>.<ext> for easy viewing / download

Then, per bundle:
    python test.py --test-csv $PWD/results/heldout/mini15/test.csv \
        --output-path $PWD/results/heldout/mini15/pred_B --bundle <bundle> --threshold=1e9
    python scripts/eval_predictions.py --ground-truth results/heldout/mini15/truth.csv \
        --predictions results/heldout/mini15/pred_*/predictions.csv
"""

import argparse
import csv
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SEED = 2026


def main():
    parser = argparse.ArgumentParser(description="Tiny hand-verifiable test set from the held-out split.")
    parser.add_argument("--heldout-dir", default=str(REPO_ROOT / "results" / "heldout"))
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    heldout = Path(args.heldout_dir)
    out_dir = Path(args.out_dir) if args.out_dir else heldout / f"mini{args.n}"
    review = heldout / "review.csv"
    test_csv, truth_csv = heldout / "test.csv", heldout / "truth.csv"
    if not review.exists() and not (test_csv.exists() and truth_csv.exists()):
        sys.exit(f"neither {review} nor {test_csv} + {truth_csv} found; "
                 f"run scripts/make_heldout_split.py first")
    if out_dir.exists() and any(out_dir.iterdir()):
        if not args.force:
            sys.exit(f"{out_dir} already exists; keeping it. Use --force to rebuild it.")
        shutil.rmtree(out_dir)

    if review.exists():
        with open(review, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    else:
        with open(truth_csv, newline="", encoding="utf-8-sig") as f:
            labels = {r["id"]: r["label"] for r in csv.DictReader(f)}
        with open(test_csv, newline="", encoding="utf-8-sig") as f:
            rows = [{"id": r["id"], "file_path": r["file_path"], "label": labels[r["id"]]}
                    for r in csv.DictReader(f) if r["id"] in labels]
        review = test_csv
    by_class = defaultdict(list)
    for r in rows:
        by_class[int(r["label"])].append(r)
    classes = sorted(by_class)
    if args.n > len(classes):
        sys.exit(f"asked for {args.n} images but the held-out set has only {len(classes)} classes")

    rng = random.Random(args.seed)
    picked = []
    for c in sorted(rng.sample(classes, args.n)):
        picked.append(rng.choice(sorted(by_class[c], key=lambda r: r["file_path"])))

    images = out_dir / "images"
    images.mkdir(parents=True)
    with open(out_dir / "test.csv", "w", newline="", encoding="utf-8") as ft, \
            open(out_dir / "truth.csv", "w", newline="", encoding="utf-8") as fy, \
            open(out_dir / "review.csv", "w", newline="", encoding="utf-8") as fr:
        wt, wy, wr = (csv.writer(f, lineterminator="\n") for f in (ft, fy, fr))
        wt.writerow(["id", "file_path"])
        wy.writerow(["id", "label"])
        wr.writerow(["id", "file_path", "folder_label", "image"])
        for r in picked:
            src = Path(r["file_path"])
            dst = images / f"{r['id']}_class{r['label']}{src.suffix}"
            shutil.copy2(src, dst)
            wt.writerow([r["id"], r["file_path"]])
            wy.writerow([r["id"], r["label"]])
            wr.writerow([r["id"], r["file_path"], r["label"], dst.name])

    print(f"{len(picked)} images, one per class, from {review} (seed {args.seed})")
    for r in picked:
        print(f"  id {r['id']:>3}  class {r['label']:>2}  {r['file_path']}")
    print(f"wrote {out_dir}/test.csv, truth.csv, review.csv, images/")
    print("next: look at images/, fix any wrong label in truth.csv (50 = no class)")


if __name__ == "__main__":
    main()
