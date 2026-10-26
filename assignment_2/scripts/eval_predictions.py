"""
Score a predictions.csv (from test.py) against a ground-truth CSV, split into the parts that
matter for Component 3: how well known classes are named, and how well unknowns are caught.

    python scripts/eval_predictions.py --predictions OUT_DIR/predictions.csv \
        --ground-truth truth.csv
    python scripts/eval_predictions.py --predictions a/predictions.csv b/predictions.csv \
        --ground-truth truth.csv          # compare several bundles side by side

Ground truth: a CSV with columns id,label (label = unknown_label, default 50, for unknowns).
Rows are matched on id. Caveat: if your "unknowns" were drawn from unlabelled_data, some
of them may actually belong to known classes, which understates both metrics.
"""

import argparse
import csv
import json
import sys
from pathlib import Path


def read_labels(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {row["id"].strip(): int(row["label"]) for row in csv.DictReader(f)}


def evaluate(pred, true, unknown_label):
    missing = [i for i in true if i not in pred]
    ids = [i for i in true if i in pred]
    known = [i for i in ids if true[i] != unknown_label]
    unknown = [i for i in ids if true[i] == unknown_label]

    def frac(subset, cond):
        return sum(cond(i) for i in subset) / len(subset) if subset else float("nan")

    return {
        "n": len(ids),
        "n_known": len(known),
        "n_unknown": len(unknown),
        "missing": len(missing),
        "overall_acc": frac(ids, lambda i: pred[i] == true[i]),
        "known_acc": frac(known, lambda i: pred[i] == true[i]),
        "known_false_reject": frac(known, lambda i: pred[i] == unknown_label),
        "known_wrong_class": frac(known, lambda i: pred[i] not in (true[i], unknown_label)),
        "unknown_recall": frac(unknown, lambda i: pred[i] == unknown_label),
        "predicted_unknown": frac(ids, lambda i: pred[i] == unknown_label),
    }


def main():
    parser = argparse.ArgumentParser(description="Known/unknown breakdown of predictions.csv.")
    parser.add_argument("--predictions", nargs="+", required=True)
    parser.add_argument("--ground-truth", required=True)
    parser.add_argument("--unknown-label", type=int, default=50)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    true = read_labels(args.ground_truth)
    if not true:
        print("ground truth is empty")
        sys.exit(1)

    rows = []
    for path in args.predictions:
        rows.append({"predictions": path, **evaluate(read_labels(path), true, args.unknown_label)})

    first = rows[0]
    print(f"ground truth: {first['n'] + first['missing']} rows | "
          f"knowns {first['n_known']} | unknowns {first['n_unknown']}")
    print(f"\n{'predictions':<40}{'overall':>9}{'known acc':>11}{'known->50':>11}"
          f"{'known wrong':>13}{'unk recall':>12}{'pred 50':>9}")
    for r in rows:
        name = r["predictions"] if len(r["predictions"]) <= 38 else "..." + r["predictions"][-35:]
        print(f"{name:<40}{100 * r['overall_acc']:>8.1f}%{100 * r['known_acc']:>10.1f}%"
              f"{100 * r['known_false_reject']:>10.1f}%{100 * r['known_wrong_class']:>12.1f}%"
              f"{100 * r['unknown_recall']:>11.1f}%{100 * r['predicted_unknown']:>8.1f}%"
              + (f"   ({r['missing']} ids missing)" if r["missing"] else ""))
    print("\nknown acc = knowns named correctly | known->50 = knowns wrongly rejected | "
          "unk recall = unknowns labelled 50")

    if args.output is not None:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rows, indent=2))
        print(f"written to {out}")


if __name__ == "__main__":
    main()
