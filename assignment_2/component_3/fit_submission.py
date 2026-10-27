"""
Fit the Component 3 submission bundle: final linear probe + unknown-class detector.

Steps:
  1. Extract frozen features for every labelled image: encoder output, or projection-head
     layer 1 ("proj1", default; needs head weights, e.g. a ckpt_epNNN.pt).
  2. Optional label-noise audit (--clean-labels; see component_3/noise.py). Labels come from
     folder names and the classes are intermixed, so every image is marked CLEAN, RELABEL,
     AMBIGUOUS or OUTLIER from its SSL-feature neighbours and out-of-fold probe predictions.
     The audit runs once on all images (report, CSV, CLEAN evaluation mask) and once on the
     training part of every fold (so out-of-fold numbers stay honest).
       classification probe : CLEAN + RELABEL, hard labels
       OOD probe            : everything except OUTLIER, soft targets
       threshold            : out-of-fold scores of CLEAN + RELABEL images only
       NCM centroids        : CLEAN only
  3. Phase A (probe epochs, --probe-epochs auto): in each of K folds, train the
     classification probe up to --max-probe-epochs and record held-out accuracy after every
     epoch (only on CLEAN held-out images when cleaning); pick the earliest epoch within
     --epoch-tolerance of the mean peak. A probe trained too long memorises the noisy labels.
  4. Phase B (out-of-fold scoring): in each fold, a classification probe (chosen epochs)
     predicts the class, and a separate OOD probe (--ood-probe-epochs, long) provides the
     confidence for msp/energy; ncm uses class centroids. Knowns and proxy unknowns
     (patch-shuffled labelled images, optionally unlabelled images) are scored; no image is
     scored by a model that trained on it. The threshold is the --quantile of out-of-fold
     known scores of the chosen scorer (default energy).
  5. Refit standardization, both probes and centroids on all labelled images.
  6. Save one self-contained bundle (encoder + head weights included) for test.py.

Classifier defences against the remaining noise (each a flag, measure one at a time):
  --cls-loss gce|sce, --trust-weighting, --cls-soft-alpha, --mixup-alpha, --probe-seeds.

    python component_3/fit_submission.py \
        --encoder-checkpoint checkpoints/simclr_c_128_384/ckpt_ep100.pt \
        --data-root /path/to/dataset/labelled_data \
        --unlabelled-root /path/to/dataset/unlabelled_data [--clean-labels]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from component_3.noise import (
    OUTLIER,
    add_audit_args,
    audit_kwargs,
    audit_labels,
    format_audit_summary,
    soft_targets,
    summarize_audit,
    write_audit_csv,
)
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
from component_3.probe import LOSSES, average_probes, stratified_folds, train_probe
from data.labelled_dataset import EvalTransform, LabelledImageDataset
from data.simclr_dataset import UnlabelledImageDataset
from eval.linear_probe import FEATURE_LAYERS, _head_state, build_feature_model
from utility.workers import cap_workers

DEFAULT_OUTPUT = REPO_ROOT / "component_3" / "artifacts" / "ood_bundle.pt"
BUNDLE_VERSION = 2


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


def select_probe_epochs(mean_curve, tolerance):
    peak = max(mean_curve)
    return next(e + 1 for e, acc in enumerate(mean_curve) if acc >= peak - tolerance)


def probe_cfg(args, device):
    return {"lr": args.probe_lr, "weight_decay": args.weight_decay,
            "label_smoothing": args.label_smoothing, "batch_size": args.probe_batch_size,
            "device": device}


def cls_training_set(feats_std, labels, num_classes, args, audit=None):
    kw = {"loss_type": args.cls_loss, "gce_q": args.gce_q, "mixup_alpha": args.mixup_alpha}
    if audit is None:
        return feats_std, labels, kw
    keep = audit["trusted"]
    if args.trust_weighting:
        kw["weights"] = audit["weights"][keep]
    if args.cls_soft_alpha < 1.0:
        kw["targets"] = soft_targets(audit, num_classes, args.cls_soft_alpha)[keep]
    return feats_std[keep], audit["new_label"][keep], kw


def train_cls_probe(feats_std, labels, num_classes, args, device, seed, epochs, audit=None):
    x, y, kw = cls_training_set(feats_std, labels, num_classes, args, audit)
    probes = [train_probe(x, y, num_classes, epochs, args.probe_lr, args.weight_decay,
                          args.label_smoothing, args.probe_batch_size, device,
                          seed + 10000 * s, **kw)[0]
              for s in range(args.probe_seeds)]
    return average_probes(probes)


def probe_epoch_curve(feats, labels, folds, num_classes, args, device, recipe=True,
                      fold_audits=None, eval_mask=None):
    curves = []
    for k in range(args.folds):
        tr, te = folds != k, folds == k
        if eval_mask is not None:
            te = te & eval_mask
        mu, sigma = fit_standardizer(feats[tr])
        x_tr, y_tr, kw = standardize(feats[tr], mu, sigma), labels[tr], {}
        if recipe:
            x_tr, y_tr, kw = cls_training_set(
                x_tr, y_tr, num_classes, args,
                fold_audits[k] if fold_audits is not None else None)
        _, history = train_probe(
            x_tr, y_tr, num_classes, args.max_probe_epochs, args.probe_lr, args.weight_decay,
            args.label_smoothing, args.probe_batch_size, device, args.seed + k,
            eval_x=standardize(feats[te], mu, sigma), eval_y=labels[te], **kw)
        curves.append(history)
    return [sum(c[e] for c in curves) / len(curves) for e in range(args.max_probe_epochs)]


def fit_head(feats, labels, num_classes, args, device, seed, probe_epochs, audit=None):
    mu, sigma = fit_standardizer(feats)
    feats_std = standardize(feats, mu, sigma)
    probe = train_cls_probe(feats_std, labels, num_classes, args, device, seed, probe_epochs,
                            audit)
    if args.ood_probe_epochs > 0:
        ood_x, ood_y, ood_kw = feats_std, labels, {}
        if audit is not None:
            keep = audit["action"] != OUTLIER
            ood_x, ood_y = feats_std[keep], audit["new_label"][keep]
            if args.ood_soft_alpha < 1.0:
                ood_kw["targets"] = soft_targets(audit, num_classes, args.ood_soft_alpha)[keep]
        ood_probe, _ = train_probe(ood_x, ood_y, num_classes, args.ood_probe_epochs,
                                   args.probe_lr, args.weight_decay, args.ood_label_smoothing,
                                   args.probe_batch_size, device, seed + 1000, **ood_kw)
    else:
        ood_probe = probe
    if audit is None:
        centroids = class_centroids(feats_std, labels, num_classes)
    else:
        clean = audit["clean"]
        centroids = class_centroids(feats_std[clean], labels[clean], num_classes)
        missing = centroids.norm(dim=1) == 0
        if missing.any():
            trusted = audit["trusted"]
            backup = class_centroids(feats_std[trusted], audit["new_label"][trusted], num_classes)
            centroids[missing] = backup[missing]
    return {"mu": mu, "sigma": sigma, "probe": probe, "ood_probe": ood_probe,
            "centroids": centroids}


@torch.no_grad()
def score_head(head, feats, energy_t):
    feats_std = standardize(feats, head["mu"], head["sigma"])
    logits = head["probe"](feats_std)
    ood_logits = head.get("ood_probe", head["probe"])(feats_std)
    return logits, compute_scores(feats_std, ood_logits, head["centroids"], energy_t)


def make_bundle(encoder_config, encoder_state, image_size, mean, std, head, num_classes,
                scorer, thresholds, oof_known_scores, energy_t, quantile, extra=None,
                feature_layer="encoder", head_state=None):
    ood_probe = head.get("ood_probe")
    separate_ood = ood_probe is not None and ood_probe is not head["probe"]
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
        "feature_layer": feature_layer,
        "head_state": ({k: v.detach().cpu() for k, v in head_state.items()}
                       if head_state is not None else None),
        "ood_probe_state": ({k: v.detach().cpu() for k, v in ood_probe.state_dict().items()}
                            if separate_ood else None),
        "extra": extra or {},
    }


def print_epoch_curve(title, curve, chosen):
    print(f"\n{title}")
    for e in (1, 5, 10, 15, 20, 30, 50, 75, 100, 150, 200):
        if e <= len(curve):
            print(f"  epoch {e:>4}: {100 * curve[e - 1]:.2f}%")
    print(f"  -> {chosen} epochs ({100 * curve[chosen - 1]:.2f}%; peak {100 * max(curve):.2f}%, "
          f"epoch {len(curve)}: {100 * curve[-1]:.2f}%)")


def main():
    parser = argparse.ArgumentParser(description="Fit the Component 3 submission bundle.")
    parser.add_argument("--encoder-checkpoint",
                        default="checkpoints/simclr_c_128_384/ckpt_ep100.pt")
    parser.add_argument("--feature-layer", default="proj1", choices=FEATURE_LAYERS)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--unlabelled-root", default=None)
    parser.add_argument("--num-unlabelled-proxy", type=int, default=2000)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--quantile", type=float, default=0.95)
    parser.add_argument("--scorer", default="energy", choices=["auto", *SCORERS])
    parser.add_argument("--energy-t", type=float, default=1.0)
    parser.add_argument("--probe-epochs", default="auto")
    parser.add_argument("--max-probe-epochs", type=int, default=100)
    parser.add_argument("--epoch-tolerance", type=float, default=0.0025)
    parser.add_argument("--ood-probe-epochs", type=int, default=500)
    parser.add_argument("--ood-label-smoothing", type=float, default=None)
    parser.add_argument("--probe-lr", type=float, default=1e-3)
    parser.add_argument("--probe-batch-size", type=int, default=256)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--clean-labels", action="store_true",
                        help="audit folder labels and train/calibrate on the trusted subset")
    parser.add_argument("--ood-soft-alpha", type=float, default=0.5,
                        help="OOD-probe target = alpha*onehot + (1-alpha)*q (with --clean-labels)")
    parser.add_argument("--cls-loss", default="ce", choices=LOSSES)
    parser.add_argument("--gce-q", type=float, default=0.7)
    parser.add_argument("--trust-weighting", action="store_true")
    parser.add_argument("--cls-soft-alpha", type=float, default=1.0)
    parser.add_argument("--mixup-alpha", type=float, default=0.0)
    parser.add_argument("--probe-seeds", type=int, default=1)
    add_audit_args(parser)
    args = parser.parse_args()
    if args.ood_label_smoothing is None:
        args.ood_label_smoothing = args.label_smoothing
    if args.probe_epochs != "auto":
        args.probe_epochs = int(args.probe_epochs)
    if not args.clean_labels and (args.trust_weighting or args.cls_soft_alpha < 1.0):
        parser.error("--trust-weighting and --cls-soft-alpha need --clean-labels (they use the audit)")
    if args.probe_seeds < 1:
        parser.error("--probe-seeds must be >= 1")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    t0 = time.time()
    out_path = Path(args.output)

    ckpt_path = Path(args.encoder_checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = REPO_ROOT / ckpt_path
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = ckpt["config"]
    image_size = config["image_size"]
    mean, std = ckpt["mean"], ckpt["std"]
    encoder = build_feature_model(ckpt, args.feature_layer).to(device)
    head_state = _head_state(ckpt) if args.feature_layer != "encoder" else None
    print(f"encoder {config.get('experiment')} | {config.get('encoder')} "
          f"stem {config.get('stem', 'cifar')} | {image_size}px | features "
          f"{args.feature_layer} | {ckpt_path}")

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
    audit_all, fold_audits, eval_mask, detection_curve, audit_report = None, None, None, None, None
    if args.clean_labels:
        if args.probe_epochs == "auto":
            detection_curve = probe_epoch_curve(feats, labels, folds, num_classes, args, device,
                                                recipe=False)
            detection_epochs = select_probe_epochs(detection_curve, args.epoch_tolerance)
            print_epoch_curve("detection probe epochs (uncleaned labels, plain CE):",
                              detection_curve, detection_epochs)
        else:
            detection_epochs = args.probe_epochs
        cfg, akw = probe_cfg(args, device), audit_kwargs(args)
        audit_all = audit_labels(feats, labels, num_classes, detection_epochs, cfg, args.seed,
                                 **akw)
        summary = summarize_audit(audit_all)
        print("\n" + format_audit_summary(summary))
        fold_audits = []
        for k in range(args.folds):
            tr = folds != k
            fold_audits.append(audit_labels(feats[tr], labels[tr], num_classes,
                                            detection_epochs, cfg, args.seed + k + 1, **akw))
        fold_summaries = [summarize_audit(a) for a in fold_audits]
        print("  per-fold audits (train part only): " + "; ".join(
            f"fold {k}: clean {s['counts']['clean']} relabel {s['counts']['relabel']} "
            f"ambiguous {s['counts']['ambiguous']} outlier {s['counts']['outlier']}"
            for k, s in enumerate(fold_summaries)))
        eval_mask = audit_all["clean"]
        audit_csv = out_path.with_name(out_path.stem + "_noise_audit.csv")
        audit_csv.parent.mkdir(parents=True, exist_ok=True)
        write_audit_csv(audit_csv, audit_all, [str(p) for p, _ in labelled.samples], labels)
        print(f"  audit CSV (most suspicious first): {audit_csv}")
        audit_report = {"all": summary, "folds": fold_summaries, "settings": akw,
                        "ood_soft_alpha": args.ood_soft_alpha, "csv": str(audit_csv)}

    if args.probe_epochs == "auto":
        mean_curve = probe_epoch_curve(feats, labels, folds, num_classes, args, device,
                                       fold_audits=fold_audits, eval_mask=eval_mask)
        probe_epochs = select_probe_epochs(mean_curve, args.epoch_tolerance)
        where = "CLEAN held-out images" if args.clean_labels else "held-out images"
        print_epoch_curve(f"classification probe epochs ({args.folds}-fold accuracy on {where}, "
                          f"mean):", mean_curve, probe_epochs)
    else:
        mean_curve, probe_epochs = None, args.probe_epochs
    print(f"OOD probe epochs {args.ood_probe_epochs or probe_epochs} "
          f"(label smoothing {args.ood_label_smoothing}"
          + (f", soft targets alpha {args.ood_soft_alpha}, OUTLIER excluded" if args.clean_labels
             else "") + ")")

    known_scores = {s: torch.empty(n) for s in SCORERS}
    oof_pred = torch.empty(n, dtype=torch.long)
    proxy_scores = {p: {s: [] for s in SCORERS} for p in proxies}
    for k in range(args.folds):
        train_mask = folds != k
        test_mask = folds == k
        head = fit_head(feats[train_mask], labels[train_mask], num_classes, args, device,
                        args.seed + k, probe_epochs,
                        audit=fold_audits[k] if fold_audits is not None else None)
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

    known_mask = audit_all["trusted"] if audit_all is not None else torch.ones(n, dtype=torch.bool)
    calib_scores = {s: known_scores[s][known_mask] for s in SCORERS}
    best, auroc_table = select_best_scorer(calib_scores, proxy_scores)
    scorer = best if args.scorer == "auto" else args.scorer
    thresholds = {s: calibrate_threshold(calib_scores[s], args.quantile) for s in SCORERS}

    print(f"\nout-of-fold known accuracy (folder labels, all images): {100 * oof_acc:.2f}%")
    oof_acc_clean = None
    if audit_all is not None:
        clean = audit_all["clean"]
        oof_acc_clean = (oof_pred[clean] == labels[clean]).float().mean().item()
        print(f"out-of-fold known accuracy (CLEAN images only):         {100 * oof_acc_clean:.2f}%")
        print(f"threshold calibrated on {int(known_mask.sum())} trusted knowns "
              f"(CLEAN + RELABEL) of {n}")
    print(f"\n{'scorer':<8}" + "".join(f"{'AUROC ' + p:>24}" for p in proxies)
          + f"{'threshold':>12}" + "".join(f"{'flagged ' + p:>26}" for p in proxies))
    for s in SCORERS:
        aurocs = "".join(f"{auroc_table[s][p]:>24.4f}" for p in proxies)
        flagged = "".join(
            f"{100 * (proxy_scores[p][s] > thresholds[s]).float().mean().item():>25.1f}%"
            for p in proxies)
        mark = "  <- selected" if s == scorer else ""
        print(f"{s:<8}{aurocs}{thresholds[s]:>12.4f}{flagged}{mark}")
    print(f"(trusted knowns flagged as unknown by construction: {100 * (1 - args.quantile):.1f}%)")
    outliers_flagged = None
    if audit_all is not None:
        outlier = audit_all["action"] == OUTLIER
        if outlier.any():
            outliers_flagged = (known_scores[scorer][outlier] > thresholds[scorer]).float().mean().item()
            print(f"audit OUTLIER images flagged unknown by the {scorer} threshold: "
                  f"{100 * outliers_flagged:.1f}% of {int(outlier.sum())}")

    oof_with_unknown = oof_pred.clone()
    oof_with_unknown[known_scores[scorer] > thresholds[scorer]] = num_classes
    oof_acc_with_unknown = (oof_with_unknown == labels).float().mean().item()
    print(f"out-of-fold known accuracy after unknown rejection: "
          f"{100 * oof_acc_with_unknown:.2f}%")

    final_head = fit_head(feats, labels, num_classes, args, device, args.seed, probe_epochs,
                          audit=audit_all)
    classifier = {"clean_labels": args.clean_labels, "loss": args.cls_loss,
                  "gce_q": args.gce_q if args.cls_loss == "gce" else None,
                  "trust_weighting": args.trust_weighting, "soft_alpha": args.cls_soft_alpha,
                  "mixup_alpha": args.mixup_alpha, "probe_seeds": args.probe_seeds}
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
        "oof_known_acc_clean": oof_acc_clean,
        "oof_known_acc_after_rejection": oof_acc_with_unknown,
        "outliers_flagged": outliers_flagged,
        "feature_layer": args.feature_layer,
        "classifier": classifier,
        "probe": {"epochs": probe_epochs, "epoch_mode": "auto" if mean_curve else "fixed",
                  "lr": args.probe_lr, "weight_decay": args.weight_decay,
                  "label_smoothing": args.label_smoothing},
        "probe_epoch_curve": mean_curve,
        "detection_epoch_curve": detection_curve,
        "label_cleaning": audit_report,
        "ood_probe": {"epochs": args.ood_probe_epochs,
                      "label_smoothing": args.ood_label_smoothing,
                      "separate": args.ood_probe_epochs > 0},
        "proxies": {p: len(v) for p, v in proxies.items()},
        "elapsed_s": time.time() - t0,
    }
    bundle = make_bundle(config, ckpt["encoder_state"], image_size, mean, std, final_head,
                         num_classes, scorer, thresholds, calib_scores, args.energy_t,
                         args.quantile, extra=report, feature_layer=args.feature_layer,
                         head_state=head_state)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, out_path)
    out_path.with_name(out_path.stem + "_report.json").write_text(json.dumps(report, indent=2))
    size_mb = out_path.stat().st_size / 1024 ** 2
    print(f"\nrecipe: clean_labels={args.clean_labels} loss={args.cls_loss} "
          f"trust_weighting={args.trust_weighting} cls_soft_alpha={args.cls_soft_alpha} "
          f"mixup={args.mixup_alpha} probe_seeds={args.probe_seeds} | probe epochs {probe_epochs} "
          f"| OOF acc {100 * oof_acc:.2f}%"
          + (f" (CLEAN {100 * oof_acc_clean:.2f}%)" if oof_acc_clean is not None else ""))
    print(f"bundle written to {out_path} ({size_mb:.1f} MB) | features {args.feature_layer} | "
          f"OOD probe epochs {args.ood_probe_epochs} | scorer {scorer} | "
          f"threshold {thresholds[scorer]:.4f} | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
