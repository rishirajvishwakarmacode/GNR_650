"""
Run the Component 3 label-noise audit on a labelled folder and write the per-image CSV.
No bundle is fitted; use this to see how intermixed the folders are and to check the audit
against hand-verified labels before relying on --clean-labels.

    python scripts/noise_audit.py \
        --encoder-checkpoint checkpoints/<run>/ckpt_ep300.pt \
        --data-root /path/to/dataset/labelled_data \
        --out results/noise_audit/audit.csv \
        --review results/heldout/review.csv --truth results/heldout/truth.csv

--review (id,file_path,label: the folder labels) and --truth (id,label: your corrected labels;
50 = belongs to no class) must come from make_heldout_split.py, and --data-root must be the
FULL labelled folder so the held-out images are audited too. The check reports, on those
images, how many wrong folder labels the audit flagged (recall), how many flags were really
wrong labels (precision), and how many relabels picked the right class.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from component_3.fit_submission import embed, probe_cfg, probe_epoch_curve, select_probe_epochs
from component_3.noise import (
    ACTIONS,
    CLEAN,
    OUTLIER,
    RELABEL,
    add_audit_args,
    audit_kwargs,
    audit_labels,
    format_audit_summary,
    summarize_audit,
    write_audit_csv,
)
from component_3.probe import stratified_folds
from data.labelled_dataset import EvalTransform, LabelledImageDataset
from eval.linear_probe import FEATURE_LAYERS, build_feature_model


def read_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def check_against_truth(audit, file_paths, labels, review_path, truth_path, num_classes):
    truth = {r["id"]: int(r["label"]) for r in read_rows(truth_path)}
    index = {str(Path(p).resolve()): i for i, p in enumerate(file_paths)}
    stats = {"matched": 0, "missing": 0, "wrong_labels": 0, "flagged": 0, "caught": 0,
             "false_flags": 0, "relabels": 0, "relabels_correct": 0,
             "no_class": 0, "no_class_outlier": 0}
    rows = []
    for r in read_rows(review_path):
        i = index.get(str(Path(r["file_path"]).resolve()))
        if i is None or r["id"] not in truth:
            stats["missing"] += 1
            continue
        stats["matched"] += 1
        given, true = int(labels[i]), truth[r["id"]]
        action = int(audit["action"][i])
        wrong = true != given
        flagged = action != CLEAN
        stats["wrong_labels"] += wrong
        stats["flagged"] += flagged
        stats["caught"] += wrong and flagged
        stats["false_flags"] += flagged and not wrong
        if action == RELABEL:
            stats["relabels"] += 1
            stats["relabels_correct"] += int(audit["new_label"][i]) == true
        if true == num_classes:
            stats["no_class"] += 1
            stats["no_class_outlier"] += action == OUTLIER
        rows.append((r["id"], r["file_path"], given, true, ACTIONS[action],
                     int(audit["new_label"][i])))
    return stats, rows


def main():
    parser = argparse.ArgumentParser(description="Label-noise audit of a labelled folder.")
    parser.add_argument("--encoder-checkpoint", required=True)
    parser.add_argument("--feature-layer", default="proj1", choices=FEATURE_LAYERS)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", default=str(REPO_ROOT / "results" / "noise_audit" / "audit.csv"))
    parser.add_argument("--review", default=None)
    parser.add_argument("--truth", default=None)
    parser.add_argument("--detection-epochs", default="auto")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max-probe-epochs", type=int, default=100)
    parser.add_argument("--epoch-tolerance", type=float, default=0.0025)
    parser.add_argument("--probe-lr", type=float, default=1e-3)
    parser.add_argument("--probe-batch-size", type=int, default=256)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    add_audit_args(parser)
    args = parser.parse_args()
    if (args.review is None) != (args.truth is None):
        parser.error("--review and --truth go together")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    ckpt_path = Path(args.encoder_checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = REPO_ROOT / ckpt_path
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    encoder = build_feature_model(ckpt, args.feature_layer).to(device)
    labelled = LabelledImageDataset(
        args.data_root, transform=EvalTransform(ckpt["config"]["image_size"], ckpt["mean"],
                                                ckpt["std"]))
    num_classes = labelled.num_classes
    feats, labels = embed(encoder, labelled, device, args.batch_size, args.num_workers)
    print(f"{len(labels)} images, {num_classes} classes, features {args.feature_layer} "
          f"{tuple(feats.shape)} | {ckpt_path}")

    if args.detection_epochs == "auto":
        folds = stratified_folds(labels, args.folds, args.seed)
        curve = probe_epoch_curve(feats, labels, folds, num_classes, args, device, recipe=False)
        epochs = select_probe_epochs(curve, args.epoch_tolerance)
        print(f"detection probe epochs (auto, uncleaned labels): {epochs} "
              f"({100 * curve[epochs - 1]:.2f}% held-out)")
    else:
        epochs = int(args.detection_epochs)

    audit = audit_labels(feats, labels, num_classes, epochs, probe_cfg(args, device), args.seed,
                         **audit_kwargs(args))
    summary = summarize_audit(audit)
    print(format_audit_summary(summary))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    file_paths = [str(p) for p, _ in labelled.samples]
    write_audit_csv(out, audit, file_paths, labels)
    print(f"audit CSV (most suspicious first): {out}")

    per_class = []
    for c in range(num_classes):
        m = labels == c
        per_class.append({"class": c, "n": int(m.sum()),
                          "clean": int((audit["action"][m] == CLEAN).sum()),
                          "relabelled_away": int((audit["action"][m] == RELABEL).sum())})
    worst = sorted(per_class, key=lambda r: r["clean"] / max(r["n"], 1))[:10]
    print("most intermixed folders (lowest CLEAN share): " + ", ".join(
        f"class {r['class']} {r['clean']}/{r['n']}" for r in worst))

    result = {"summary": summary, "per_class": per_class, "csv": str(out)}
    if args.truth is not None:
        stats, rows = check_against_truth(audit, file_paths, labels, args.review, args.truth,
                                          num_classes)
        wrong, flagged = stats["wrong_labels"], stats["flagged"]
        print(f"\ncheck against hand-verified labels ({stats['matched']} matched, "
              f"{stats['missing']} not found):")
        print(f"  wrong folder labels: {wrong} | audit flagged {flagged}")
        print(f"  recall    (wrong labels flagged): {stats['caught']}/{wrong}"
              + (f" = {100 * stats['caught'] / wrong:.0f}%" if wrong else ""))
        print(f"  precision (flags that were wrong labels): {stats['caught']}/{flagged}"
              + (f" = {100 * stats['caught'] / flagged:.0f}%" if flagged else ""))
        print(f"  relabels to the correct class: {stats['relabels_correct']}/{stats['relabels']}")
        if stats["no_class"]:
            print(f"  no-class images (truth {num_classes}) marked OUTLIER: "
                  f"{stats['no_class_outlier']}/{stats['no_class']}")
        if stats["matched"] < 30:
            print("  (few images: treat these numbers as rough)")
        check_csv = out.with_name(out.stem + "_vs_truth.csv")
        with open(check_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["id", "file_path", "folder_label", "true_label", "action", "new_label"])
            w.writerows(rows)
        print(f"  per-image comparison: {check_csv}")
        result["truth_check"] = stats
    out.with_name(out.stem + "_summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
