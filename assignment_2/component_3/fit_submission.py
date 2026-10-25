"""
Fit the Component 3 submission bundle: final linear probe + unknown-class detector.

Steps:
  1. Extract frozen-encoder features for every labelled image.
  2. K-fold out-of-fold pass: for each fold, fit standardization + label-smoothing probe +
     class centroids on the other folds, then score the held-out knowns and the proxy
     unknowns (patch-shuffled labelled images, optionally unlabelled images) with all three
     scorers (msp, energy, ncm). No image is ever scored by a model that trained on it.
  3. Pick the scorer with the best known-vs-proxy AUROC and set its threshold at the
     `--quantile` of out-of-fold known scores (default 0.95 -> ~5% of knowns flagged).
  4. Refit standardization + probe + centroids on all labelled images.
  5. Save one self-contained bundle (encoder weights included) for test.py.

    python component_3/fit_submission.py \
        --encoder-checkpoint checkpoints/simclr_c_128_384/encoder_final.pt \
        --data-root /path/to/dataset/labelled_data \
        --unlabelled-root /path/to/dataset/unlabelled_data
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from component_3.ood import (
    SCORERS,
    calibrate_threshold,
    class_centroids,
    compute_scores,
    fit_standardizer,
    patch_shuffle,
    select_best_scorer,
    standardize,
)
from data.labelled_dataset import EvalTransform, LabelledImageDataset
from data.simclr_dataset import UnlabelledImageDataset
from eval.linear_probe import build_encoder_from_config
from utility.workers import cap_workers

DEFAULT_OUTPUT = REPO_ROOT / "component_3" / "artifacts" / "ood_bundle.pt"
BUNDLE_VERSION = 1


@torch.no_grad()
def embed(encoder, dataset, device, batch_size, num_workers, shuffle_patches=False,
          seed=0):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=cap_workers(num_workers),
                        pin_memory=(device.type == "cuda"))
    generator = torch.Generator().manual_seed(seed)
    feats, labels = [], []
    for batch in loader:
        if isinstance(batch, (list, tuple)):
            images, targets = batch
            labels.append(targets)
        else:
            images = batch
        if shuffle_patches:
            images = patch_shuffle(images, generator=generator)
        feats.append(encoder(images.to(device, non_blocking=True)).float().cpu())
    return torch.cat(feats), (torch.cat(labels) if labels else None)


def stratified_folds(labels, k, seed):
    generator = torch.Generator().manual_seed(seed)
    folds = torch.empty(len(labels), dtype=torch.long)
    for c in labels.unique():
        idx = (labels == c).nonzero().flatten()
        idx = idx[torch.randperm(len(idx), generator=generator)]
        folds[idx] = torch.arange(len(idx)) % k
    return folds


def train_probe(feats_std, labels, num_classes, epochs, lr, weight_decay,
                label_smoothing, batch_size, device, seed):
    torch.manual_seed(seed)
    probe = nn.Linear(feats_std.shape[1], num_classes).to(device)
    optimizer = torch.optim.Adam(probe.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    x = feats_std.to(device)
    y = labels.to(device)
    n = x.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            loss = criterion(probe(x[idx]), y[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return probe.eval().cpu()


def fit_head(feats, labels, num_classes, args, device, seed):
    mu, sigma = fit_standardizer(feats)
    feats_std = standardize(feats, mu, sigma)
    probe = train_probe(feats_std, labels, num_classes, args.probe_epochs, args.probe_lr,
                        args.weight_decay, args.label_smoothing, args.probe_batch_size,
                        device, seed)
    return {"mu": mu, "sigma": sigma, "probe": probe,
            "centroids": class_centroids(feats_std, labels, num_classes)}


@torch.no_grad()
def score_head(head, feats, energy_t):
    feats_std = standardize(feats, head["mu"], head["sigma"])
    logits = head["probe"](feats_std)
    return logits, compute_scores(feats_std, logits, head["centroids"], energy_t)


def make_bundle(encoder_config, encoder_state, image_size, mean, std, head, num_classes,
                scorer, thresholds, oof_known_scores, energy_t, quantile, extra=None):
    return {
        "bundle_version": BUNDLE_VERSION,
        "num_classes": num_classes,
        "unknown_label": num_classes,
        "encoder_config": encoder_config,
        "encoder_state": {k: v.detach().cpu() for k, v in encoder_state.items()},
        "image_size": image_size,
        "mean": list(mean),
        "std": list(std),
        "mu": head["mu"].cpu(),
        "sigma": head["sigma"].cpu(),
        "probe_state": {k: v.detach().cpu() for k, v in head["probe"].state_dict().items()},
        "centroids": head["centroids"].cpu(),
        "scorer": scorer,
        "thresholds": {k: float(v) for k, v in thresholds.items()},
        "oof_known_scores": {k: v.cpu() for k, v in oof_known_scores.items()},
        "energy_t": float(energy_t),
        "quantile": float(quantile),
        "extra": extra or {},
    }


def main():
    parser = argparse.ArgumentParser(description="Fit the Component 3 submission bundle.")
    parser.add_argument("--encoder-checkpoint",
                        default="checkpoints/simclr_c_128_384/encoder_final.pt")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--unlabelled-root", default=None)
    parser.add_argument("--num-unlabelled-proxy", type=int, default=2000)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--quantile", type=float, default=0.95)
    parser.add_argument("--scorer", default="auto", choices=["auto", *SCORERS])
    parser.add_argument("--energy-t", type=float, default=1.0)
    parser.add_argument("--probe-epochs", type=int, default=100)
    parser.add_argument("--probe-lr", type=float, default=1e-3)
    parser.add_argument("--probe-batch-size", type=int, default=256)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    t0 = time.time()

    ckpt_path = Path(args.encoder_checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = REPO_ROOT / ckpt_path
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = ckpt["config"]
    image_size = config["image_size"]
    mean, std = ckpt["mean"], ckpt["std"]
    encoder = build_encoder_from_config(config)
    encoder.load_state_dict(ckpt["encoder_state"])
    encoder.eval().to(device)
    for p in encoder.parameters():
        p.requires_grad = False
    print(f"encoder {config.get('experiment')} | {config.get('encoder')} "
          f"stem {config.get('stem', 'cifar')} | {image_size}px | {ckpt_path}")

    transform = EvalTransform(image_size, mean, std)
    labelled = LabelledImageDataset(args.data_root, transform=transform)
    num_classes = labelled.num_classes
    feats, labels = embed(encoder, labelled, device, args.batch_size, args.num_workers)
    print(f"labelled features {tuple(feats.shape)} | {num_classes} known classes")

    folds = stratified_folds(labels, args.folds, args.seed)
    proxies = {}
    proxy_folds = {}
    shuffled, _ = embed(encoder, labelled, device, args.batch_size, args.num_workers,
                        shuffle_patches=True, seed=args.seed)
    proxies["patch_shuffled"] = shuffled
    proxy_folds["patch_shuffled"] = folds
    if args.unlabelled_root is not None:
        unlabelled = UnlabelledImageDataset(args.unlabelled_root, transform=transform)
        generator = torch.Generator().manual_seed(args.seed)
        n_proxy = min(args.num_unlabelled_proxy, len(unlabelled))
        pick = torch.randperm(len(unlabelled), generator=generator)[:n_proxy].tolist()
        unl_feats, _ = embed(encoder, Subset(unlabelled, pick), device, args.batch_size,
                             args.num_workers)
        proxies["unlabelled"] = unl_feats
        proxy_folds["unlabelled"] = torch.arange(n_proxy) % args.folds
    print(f"proxy unknowns: " + ", ".join(f"{k}={len(v)}" for k, v in proxies.items()))

    n = len(labels)
    known_scores = {s: torch.empty(n) for s in SCORERS}
    oof_pred = torch.empty(n, dtype=torch.long)
    proxy_scores = {p: {s: [] for s in SCORERS} for p in proxies}
    for k in range(args.folds):
        train_mask = folds != k
        test_mask = folds == k
        head = fit_head(feats[train_mask], labels[train_mask], num_classes, args, device,
                        args.seed + k)
        logits, scores = score_head(head, feats[test_mask], args.energy_t)
        oof_pred[test_mask] = logits.argmax(dim=1)
        for s in SCORERS:
            known_scores[s][test_mask] = scores[s]
        for p, pf in proxies.items():
            _, pscores = score_head(head, pf[proxy_folds[p] == k], args.energy_t)
            for s in SCORERS:
                proxy_scores[p][s].append(pscores[s])
    proxy_scores = {p: {s: torch.cat(v) for s, v in d.items()} for p, d in proxy_scores.items()}
    oof_acc = (oof_pred == labels).float().mean().item()

    best, auroc_table = select_best_scorer(known_scores, proxy_scores)
    scorer = best if args.scorer == "auto" else args.scorer
    thresholds = {s: calibrate_threshold(known_scores[s], args.quantile) for s in SCORERS}

    print(f"\nout-of-fold known accuracy (noisy labels): {100 * oof_acc:.2f}%")
    print(f"\n{'scorer':<8}" + "".join(f"{'AUROC ' + p:>24}" for p in proxies)
          + f"{'threshold':>12}" + "".join(f"{'flagged ' + p:>26}" for p in proxies))
    for s in SCORERS:
        aurocs = "".join(f"{auroc_table[s][p]:>24.4f}" for p in proxies)
        flagged = "".join(
            f"{100 * (proxy_scores[p][s] > thresholds[s]).float().mean().item():>25.1f}%"
            for p in proxies)
        mark = "  <- selected" if s == scorer else ""
        print(f"{s:<8}{aurocs}{thresholds[s]:>12.4f}{flagged}{mark}")
    print(f"(knowns flagged as unknown by construction: {100 * (1 - args.quantile):.1f}%)")

    oof_with_unknown = oof_pred.clone()
    oof_with_unknown[known_scores[scorer] > thresholds[scorer]] = num_classes
    oof_acc_with_unknown = (oof_with_unknown == labels).float().mean().item()
    print(f"out-of-fold known accuracy after unknown rejection: "
          f"{100 * oof_acc_with_unknown:.2f}%")

    final_head = fit_head(feats, labels, num_classes, args, device, args.seed)
    report = {
        "encoder_checkpoint": str(ckpt_path),
        "encoder_experiment": config.get("experiment"),
        "num_labelled": n,
        "num_classes": num_classes,
        "folds": args.folds,
        "quantile": args.quantile,
        "selected_scorer": scorer,
        "auroc": auroc_table,
        "thresholds": thresholds,
        "oof_known_acc": oof_acc,
        "oof_known_acc_after_rejection": oof_acc_with_unknown,
        "probe": {"epochs": args.probe_epochs, "lr": args.probe_lr,
                  "weight_decay": args.weight_decay,
                  "label_smoothing": args.label_smoothing},
        "proxies": {p: len(v) for p, v in proxies.items()},
        "elapsed_s": time.time() - t0,
    }
    bundle = make_bundle(config, ckpt["encoder_state"], image_size, mean, std, final_head,
                         num_classes, scorer, thresholds, known_scores, args.energy_t,
                         args.quantile, extra=report)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, out_path)
    out_path.with_name(out_path.stem + "_report.json").write_text(json.dumps(report, indent=2))
    size_mb = out_path.stat().st_size / 1024 ** 2
    print(f"\nbundle written to {out_path} ({size_mb:.1f} MB) | scorer {scorer} | "
          f"threshold {thresholds[scorer]:.4f} | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
