import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.labelled_dataset import EvalTransform, LabelledImageDataset, stratified_split
from eval.baseline_supervised import train_baseline
from eval.linear_probe import (
    build_encoder_from_config,
    extract_features,
    train_linear_classifier,
)
from models.model_stats import count_parameters


def run_ssl_probe(ssl_checkpoint, data_root, device, seed, epochs, lr,
                  batch_size, num_workers, val_frac):
    ckpt = torch.load(ssl_checkpoint, map_location=device)
    config = ckpt["config"]
    image_size = config["image_size"]
    mean, std = ckpt["mean"], ckpt["std"]

    encoder = build_encoder_from_config(config)
    encoder.load_state_dict(ckpt["encoder_state"])
    for p in encoder.parameters():
        p.requires_grad = False
    encoder.to(device)
    _, trainable = count_parameters(encoder)
    assert trainable == 0

    dataset = LabelledImageDataset(
        data_root, transform=EvalTransform(image_size, mean, std))
    train_idx, val_idx = stratified_split(
        dataset.targets, val_frac=val_frac, seed=seed)

    t0 = time.time()
    train_feats, train_labels = extract_features(
        encoder, dataset, train_idx, device, batch_size, num_workers)
    val_feats, val_labels = extract_features(
        encoder, dataset, val_idx, device, batch_size, num_workers)
    res = train_linear_classifier(
        train_feats, train_labels, val_feats, val_labels,
        num_classes=dataset.num_classes, epochs=epochs, lr=lr,
        batch_size=batch_size, device=device, seed=seed)

    return {
        "experiment": config.get("experiment"),
        "mode": "ssl_frozen_probe",
        "best_val_acc": res["best_val_acc"],
        "final_train_acc": res["final_train_acc"],
        "num_classes": dataset.num_classes,
        "image_size": image_size,
        "train_size": len(train_idx),
        "val_size": len(val_idx),
        "elapsed": time.time() - t0,
    }


def summarise(values):
    arr = np.asarray(values, dtype=np.float64)
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return {"mean": float(arr.mean()), "std": std,
            "min": float(arr.min()), "max": float(arr.max())}


def main():
    parser = argparse.ArgumentParser(
        description="Component 2 end-to-end comparison: SSL frozen probe vs "
                    "supervised-from-scratch baseline on noisy labels.")
    parser.add_argument("--ssl-checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--output-dir", default="results/component_2")

    parser.add_argument("--probe-epochs", type=int, default=100)
    parser.add_argument("--probe-lr", type=float, default=1e-3)
    parser.add_argument("--probe-batch-size", type=int, default=256)

    parser.add_argument("--baseline-epochs", type=int, default=150)
    parser.add_argument("--baseline-batch-size", type=int, default=128)
    parser.add_argument("--baseline-lr", type=float, default=0.1)
    parser.add_argument("--baseline-weight-decay", type=float, default=5e-4)
    parser.add_argument("--baseline-warmup-epochs", type=int, default=5)
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    ckpt = torch.load(args.ssl_checkpoint, map_location="cpu")
    image_size = ckpt["config"]["image_size"]
    encoder_name = ckpt["config"].get("encoder", "resnet18")
    stem = ckpt["config"].get("stem", "cifar")
    del ckpt

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    per_seed = []
    for seed in args.seeds:
        print(f"\n===== seed {seed} =====")
        print("[probe] frozen SSL encoder")
        probe = run_ssl_probe(
            args.ssl_checkpoint, args.data_root, device, seed,
            args.probe_epochs, args.probe_lr, args.probe_batch_size,
            args.num_workers, args.val_frac)
        print(f"  probe best_val {probe['best_val_acc']:.4f}")

        print("[baseline] supervised from scratch (random init)")
        baseline = train_baseline(
            data_root=args.data_root, encoder=encoder_name,
            image_size=image_size, epochs=args.baseline_epochs,
            batch_size=args.baseline_batch_size, lr=args.baseline_lr,
            weight_decay=args.baseline_weight_decay,
            warmup_epochs=args.baseline_warmup_epochs,
            val_frac=args.val_frac, num_workers=args.num_workers,
            device=device, seed=seed, verbose=False, stem=stem)
        print(f"  baseline best_val {baseline['best_val_acc']:.4f}")

        entry = {
            "seed": seed,
            "ssl_frozen_probe": probe,
            "supervised_scratch": baseline,
            "ssl_minus_baseline_pp": 100.0 * (
                probe["best_val_acc"] - baseline["best_val_acc"]),
        }
        per_seed.append(entry)
        (output_dir / f"compare_c2_seed{seed}.json").write_text(
            json.dumps(entry, indent=2))

    probe_vals = [e["ssl_frozen_probe"]["best_val_acc"] for e in per_seed]
    base_vals = [e["supervised_scratch"]["best_val_acc"] for e in per_seed]
    diffs = [100.0 * (p - b) for p, b in zip(probe_vals, base_vals)]

    summary = {
        "setup": {
            "ssl_checkpoint": args.ssl_checkpoint,
            "encoder": encoder_name,
            "stem": stem,
            "image_size": image_size,
            "seeds": args.seeds,
            "val_frac": args.val_frac,
            "shared": "same backbone, same linear head, same stratified split "
                      "(seed, val_frac), same image_size, same noisy labels",
            "probe_normalization": "SSL encoder's native mean/std (from checkpoint)",
            "baseline_normalization": "labelled-data mean/std (from-scratch setup)",
            "probe": {"epochs": args.probe_epochs, "lr": args.probe_lr,
                      "batch_size": args.probe_batch_size,
                      "feature_standardization": True},
            "baseline": {"epochs": args.baseline_epochs, "optimizer": "sgd_nesterov",
                         "lr": args.baseline_lr,
                         "weight_decay": args.baseline_weight_decay,
                         "warmup_epochs": args.baseline_warmup_epochs,
                         "batch_size": args.baseline_batch_size,
                         "init": "random (Kaiming He normal, fan_out)"},
        },
        "ssl_frozen_probe_val_acc": summarise(probe_vals),
        "supervised_scratch_val_acc": summarise(base_vals),
        "ssl_minus_baseline_pp": summarise(diffs),
        "per_seed": per_seed,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    sp = summary["ssl_frozen_probe_val_acc"]
    sb = summary["supervised_scratch_val_acc"]
    sd = summary["ssl_minus_baseline_pp"]
    sp_range = "{:.1f}-{:.1f}".format(sp["min"] * 100, sp["max"] * 100)
    sb_range = "{:.1f}-{:.1f}".format(sb["min"] * 100, sb["max"] * 100)
    print("\n================ Component 2 comparison ================")
    print(f"encoder {encoder_name} @ {image_size}px | {len(args.seeds)} seeds")
    print(f"{'method':<28}{'val_acc mean':>14}{'std':>9}{'range':>16}")
    print(f"{'SSL frozen linear probe':<28}"
          f"{sp['mean'] * 100:>13.2f}%{sp['std'] * 100:>8.2f}{sp_range:>16}")
    print(f"{'Supervised from scratch':<28}"
          f"{sb['mean'] * 100:>13.2f}%{sb['std'] * 100:>8.2f}{sb_range:>16}")
    print(f"\nSSL - baseline: {sd['mean']:+.2f}pp  (std {sd['std']:.2f}pp over seeds)")
    print(f"written to {output_dir}")


if __name__ == "__main__":
    main()
