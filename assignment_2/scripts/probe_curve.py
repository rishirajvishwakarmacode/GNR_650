"""
Probe learning-curve diagnostic: where does the linear probe start to overfit?

Extracts frozen-encoder features once, then trains the linear probe epoch by epoch and
records train/val loss and accuracy after EVERY epoch, averaged over seeds (each seed is
a different stratified split). Prints the curve and recommends a probe epoch count:
the earliest epoch whose mean val accuracy is within --tolerance of the peak.

    python scripts/probe_curve.py \
        --checkpoint checkpoints/simclr_c_128_384/encoder_final.pt \
        --data-root /path/to/dataset/labelled_data
    # mirror the submission probe (label smoothing) and compare weight decays:
    python scripts/probe_curve.py --checkpoint ... --data-root ... \
        --label-smoothing 0.1 --weight-decays 0 1e-2 --output results/probe_curve.json
    # proj1 features need head weights: use a ckpt_epNNN.pt (or an encoder_final with head_state)
    python scripts/probe_curve.py --checkpoint checkpoints/simclr_c_128_384/ckpt_ep100.pt         --feature-layer proj1 --data-root ...

Reading it: overfitting starts where val loss bottoms out / val accuracy peaks while
train accuracy keeps rising. "val @ last epoch" vs "peak" is what a fixed-epoch probe
(fit_submission.py) loses by training too long.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.labelled_dataset import EvalTransform, LabelledImageDataset, stratified_split
from eval.linear_probe import FEATURE_LAYERS, build_feature_model, extract_features

REPORT_EPOCHS = (1, 2, 3, 5, 8, 10, 15, 20, 25, 30, 40, 50, 60, 75, 100, 150, 200)


def standardize(train, *others):
    mu = train.mean(dim=0, keepdim=True)
    sigma = train.std(dim=0, keepdim=True).clamp_min(1e-6)
    return [(t - mu) / sigma for t in (train, *others)]


@torch.no_grad()
def evaluate(probe, feats, labels):
    logits = probe(feats)
    return F.cross_entropy(logits, labels).item(), (logits.argmax(1) == labels).float().mean().item()


def probe_curve(train_x, train_y, val_x, val_y, num_classes, epochs, lr, weight_decay,
                batch_size, label_smoothing, seed, device):
    torch.manual_seed(seed)
    train_x, val_x = standardize(train_x.to(device), val_x.to(device))
    train_y, val_y = train_y.to(device), val_y.to(device)
    probe = nn.Linear(train_x.shape[1], num_classes).to(device)
    optimizer = torch.optim.Adam(probe.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    n = train_x.shape[0]
    curve = []
    for _ in range(epochs):
        probe.train()
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            loss = criterion(probe(train_x[idx]), train_y[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        probe.eval()
        tr_loss, tr_acc = evaluate(probe, train_x, train_y)
        va_loss, va_acc = evaluate(probe, val_x, val_y)
        curve.append((tr_loss, tr_acc, va_loss, va_acc))
    return curve


def summarise(curves, tolerance):
    epochs = len(curves[0])
    mean = [[sum(c[e][k] for c in curves) / len(curves) for k in range(4)]
            for e in range(epochs)]
    val_acc = [m[3] for m in mean]
    peak_epoch = max(range(epochs), key=lambda e: val_acc[e]) + 1
    peak = val_acc[peak_epoch - 1]
    min_loss_epoch = min(range(epochs), key=lambda e: mean[e][2]) + 1
    recommended = next(e + 1 for e in range(epochs) if val_acc[e] >= peak - tolerance)
    return {
        "mean_curve": mean,
        "peak_epoch": peak_epoch,
        "peak_val_acc": peak,
        "min_val_loss_epoch": min_loss_epoch,
        "recommended_epochs": recommended,
        "val_acc_at_recommended": val_acc[recommended - 1],
        "val_acc_last": val_acc[-1],
        "train_acc_last": mean[-1][1],
        "per_seed_best_epoch": [max(range(epochs), key=lambda e: c[e][3]) + 1 for c in curves],
    }


def print_curve(summary, tag):
    mean = summary["mean_curve"]
    print(f"\n=== {tag} ===")
    print(f"{'epoch':>6}{'train_loss':>12}{'train_acc':>11}{'val_loss':>10}{'val_acc':>9}{'gap':>7}")
    shown = [e for e in REPORT_EPOCHS if e <= len(mean)]
    marks = {summary["peak_epoch"]: "  <- val acc peak",
             summary["min_val_loss_epoch"]: "  <- val loss min",
             summary["recommended_epochs"]: "  <- recommended"}
    for e in sorted(set(shown) | set(marks)):
        tl, ta, vl, va = mean[e - 1]
        note = "".join(sorted({m for k, m in marks.items() if k == e}))
        print(f"{e:>6}{tl:>12.3f}{100 * ta:>10.1f}%{vl:>10.3f}{100 * va:>8.1f}%"
              f"{100 * (ta - va):>6.1f}{note}")
    print(f"peak val acc {100 * summary['peak_val_acc']:.2f}% at epoch {summary['peak_epoch']} "
          f"(per-seed best epochs {summary['per_seed_best_epoch']})")
    if summary["min_val_loss_epoch"] >= len(mean):
        print(f"val loss still falling at epoch {len(mean)} -> no overfitting within this budget")
    else:
        print(f"val loss is lowest at epoch {summary['min_val_loss_epoch']} "
              f"-> after this the probe is fitting label noise / memorising")
    print(f"recommended probe epochs: {summary['recommended_epochs']} "
          f"(val {100 * summary['val_acc_at_recommended']:.2f}%)")
    print(f"fixed {len(mean)}-epoch probe ends at val {100 * summary['val_acc_last']:.2f}% / "
          f"train {100 * summary['train_acc_last']:.1f}% "
          f"-> loses {100 * (summary['peak_val_acc'] - summary['val_acc_last']):.2f}pp vs the peak")


def main():
    parser = argparse.ArgumentParser(description="Linear-probe learning-curve diagnostic.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--feature-layer", default="encoder", choices=FEATURE_LAYERS)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decays", type=float, nargs="+", default=[0.0])
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--tolerance", type=float, default=0.0025)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = ckpt["config"]
    encoder = build_feature_model(ckpt, args.feature_layer).to(device)
    dataset = LabelledImageDataset(
        args.data_root, transform=EvalTransform(config["image_size"], ckpt["mean"], ckpt["std"]))
    feats, labels = extract_features(encoder, dataset, list(range(len(dataset))), device,
                                     args.batch_size, args.num_workers)
    print(f"{config.get('experiment')} [{args.feature_layer}] | features {tuple(feats.shape)} | "
          f"{dataset.num_classes} classes | seeds {args.seeds} | lr {args.lr} | "
          f"label smoothing {args.label_smoothing}")

    results = {"checkpoint": args.checkpoint, "experiment": config.get("experiment"),
               "feature_layer": args.feature_layer,
               "lr": args.lr, "label_smoothing": args.label_smoothing,
               "epochs": args.epochs, "seeds": args.seeds, "by_weight_decay": {}}
    for wd in args.weight_decays:
        curves = []
        for seed in args.seeds:
            train_idx, val_idx = stratified_split(dataset.targets, val_frac=args.val_frac, seed=seed)
            curves.append(probe_curve(
                feats[train_idx], labels[train_idx], feats[val_idx], labels[val_idx],
                dataset.num_classes, args.epochs, args.lr, wd, args.batch_size,
                args.label_smoothing, seed, device))
        summary = summarise(curves, args.tolerance)
        print_curve(summary, f"weight decay {wd:g}")
        results["by_weight_decay"][str(wd)] = summary

    if len(args.weight_decays) > 1:
        print("\n=== weight decay comparison (mean over seeds) ===")
        for wd, s in results["by_weight_decay"].items():
            print(f"wd {float(wd):<8g} peak {100 * s['peak_val_acc']:.2f}% @ ep {s['peak_epoch']:<4} "
                  f"recommended ep {s['recommended_epochs']:<4} last-epoch {100 * s['val_acc_last']:.2f}%")

    if args.output is not None:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2))
        print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
