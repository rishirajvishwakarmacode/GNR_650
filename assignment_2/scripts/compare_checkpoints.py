import argparse
import json
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.labelled_dataset import EvalTransform, LabelledImageDataset, stratified_split
from eval.linear_probe import (
    FEATURE_LAYERS,
    build_feature_model,
    extract_features,
    train_linear_classifier,
)
from models.model_stats import count_parameters


def probe_checkpoint(checkpoint_path, data_root, device, epochs, lr,
                     weight_decay, batch_size, val_frac, num_workers, seed,
                     feature_layer="encoder"):
    ckpt = torch.load(checkpoint_path, map_location=device)
    config = ckpt["config"]
    image_size = config["image_size"]
    mean, std = ckpt["mean"], ckpt["std"]

    encoder = build_feature_model(ckpt, feature_layer).to(device)
    assert count_parameters(encoder)[1] == 0

    dataset = LabelledImageDataset(
        data_root, transform=EvalTransform(image_size, mean, std))
    train_idx, val_idx = stratified_split(
        dataset.targets, val_frac=val_frac, seed=seed)

    t0 = time.time()
    train_feats, train_labels = extract_features(
        encoder, dataset, train_idx, device, batch_size, num_workers)
    val_feats, val_labels = extract_features(
        encoder, dataset, val_idx, device, batch_size, num_workers)

    result = train_linear_classifier(
        train_feats, train_labels, val_feats, val_labels,
        num_classes=dataset.num_classes, epochs=epochs, lr=lr,
        weight_decay=weight_decay, batch_size=batch_size, device=device,
        seed=seed)
    result["checkpoint"] = str(checkpoint_path)
    result["experiment"] = config.get("experiment")
    result["image_size"] = image_size
    result["epoch"] = ckpt.get("epoch")
    result["feature_layer"] = feature_layer
    result["num_classes"] = dataset.num_classes
    result["train_size"] = len(train_idx)
    result["val_size"] = len(val_idx)
    result["elapsed"] = time.time() - t0
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Probe and compare multiple SSL checkpoints.")
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--feature-layers", nargs="+", default=["encoder"],
                        choices=FEATURE_LAYERS)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    results = []
    for checkpoint_path in args.checkpoints:
        for layer in args.feature_layers:
            print(f"probing {checkpoint_path} [{layer}] ...", flush=True)
            results.append(probe_checkpoint(
                checkpoint_path, args.data_root, device, args.epochs, args.lr,
                args.weight_decay, args.batch_size, args.val_frac,
                args.num_workers, args.seed, feature_layer=layer))

    header = (f"{'experiment':<18}{'layer':>8}{'res':>6}{'epoch':>7}"
              f"{'val_acc':>10}{'train_acc':>11}{'checkpoint':>8}")
    print("\n" + header)
    print("-" * len(header))
    for r in results:
        epoch = r["epoch"] if r["epoch"] is not None else "-"
        print(f"{str(r['experiment']):<18}{r['feature_layer']:>8}"
              f"{r['image_size']:>6}{str(epoch):>7}"
              f"{r['best_val_acc']:>10.4f}{r['final_train_acc']:>11.4f}"
              f"  {Path(r['checkpoint']).name}")

    best = max(results, key=lambda r: r["best_val_acc"])
    print(f"\nbest: {best['experiment']} [{best['feature_layer']}] "
          f"(res {best['image_size']}, val_acc {best['best_val_acc']:.4f})")

    if args.output is not None:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
