"""
Label-noise audit for intermixed class folders (labels come from folder names, and many
images sit in the wrong folder or belong to no class).

audit_labels runs once, on frozen features only:
  1. Z = L2-normalised standardized features.
  2. Neighbour vote p_knn: label distribution of each image's k nearest neighbours (cosine,
     self excluded), plus density = mean similarity to those neighbours.
  3. Out-of-fold probe p_oof: softmax of short probes that never saw the image, averaged over
     repeated stratified K-fold splits.
  4. q = 0.5 * p_knn + 0.5 * p_oof.
  5. Rules, first match wins: OUTLIER (low density and no class claims it), CLEAN (folder
     label is the top guess or still well supported), RELABEL (one other class strongly
     supported and both signals agree), AMBIGUOUS (everything else).
  6. Guards: relabel cap per folder, minimum trusted images per class, low-clean warning.
  7. Outputs: final label, trusted mask, trust weight and soft target per image.
"""

import csv

import torch
import torch.nn.functional as F

from component_3.ood import fit_standardizer, standardize
from component_3.probe import stratified_folds, train_probe

ACTIONS = ("clean", "relabel", "ambiguous", "outlier")
CLEAN, RELABEL, AMBIGUOUS, OUTLIER = range(4)
LOW_CLEAN_WARNING = 0.4


def add_audit_args(parser):
    g = parser.add_argument_group("label-noise audit")
    g.add_argument("--audit-k", type=int, default=10)
    g.add_argument("--audit-repeats", type=int, default=3)
    g.add_argument("--audit-folds", type=int, default=5)
    g.add_argument("--outlier-quantile", type=float, default=0.03)
    g.add_argument("--outlier-max-q", type=float, default=0.4)
    g.add_argument("--keep-threshold", type=float, default=0.3)
    g.add_argument("--relabel-threshold", type=float, default=0.6)
    g.add_argument("--relabel-max-given", type=float, default=0.15)
    g.add_argument("--max-relabel-frac", type=float, default=0.5)
    g.add_argument("--min-per-class", type=int, default=8)
    g.add_argument("--weight-floor", type=float, default=0.2)
    return g


def audit_kwargs(args):
    return {
        "k": args.audit_k,
        "repeats": args.audit_repeats,
        "folds": args.audit_folds,
        "outlier_quantile": args.outlier_quantile,
        "outlier_max_q": args.outlier_max_q,
        "keep_threshold": args.keep_threshold,
        "relabel_threshold": args.relabel_threshold,
        "relabel_max_given": args.relabel_max_given,
        "max_relabel_frac": args.max_relabel_frac,
        "min_per_class": args.min_per_class,
        "weight_floor": args.weight_floor,
    }


def knn_votes(feats, labels, num_classes, k):
    mu, sigma = fit_standardizer(feats)
    z = F.normalize(standardize(feats, mu, sigma).float(), dim=1)
    sim = z @ z.t()
    sim.fill_diagonal_(-float("inf"))
    top_sim, top_idx = sim.topk(k, dim=1)
    votes = F.one_hot(labels[top_idx], num_classes).float().mean(dim=1)
    return votes, top_sim.mean(dim=1)


def oof_probe_probs(feats, labels, num_classes, epochs, probe_cfg, seed, repeats, folds):
    probs = torch.zeros(len(labels), num_classes)
    for r in range(repeats):
        fold_ids = stratified_folds(labels, folds, seed + 100 * r)
        for k in range(folds):
            tr, te = fold_ids != k, fold_ids == k
            if not te.any():
                continue
            mu, sigma = fit_standardizer(feats[tr])
            probe, _ = train_probe(standardize(feats[tr], mu, sigma), labels[tr], num_classes,
                                   epochs, probe_cfg["lr"], probe_cfg["weight_decay"],
                                   probe_cfg["label_smoothing"], probe_cfg["batch_size"],
                                   probe_cfg["device"], seed + 100 * r + k)
            with torch.no_grad():
                probs[te] += F.softmax(probe(standardize(feats[te], mu, sigma)), dim=1)
    return probs / repeats


def assign_actions(q, p_knn, p_oof, labels, density, num_classes, outlier_quantile=0.03,
                   outlier_max_q=0.4, keep_threshold=0.3, relabel_threshold=0.6,
                   relabel_max_given=0.15, max_relabel_frac=0.5, min_per_class=8):
    q_top, top = q.max(dim=1)
    q_given = q.gather(1, labels[:, None]).squeeze(1)
    knn_top, oof_top = p_knn.argmax(dim=1), p_oof.argmax(dim=1)
    action = torch.full((len(labels),), AMBIGUOUS, dtype=torch.long)
    outlier = (density < torch.quantile(density.float(), outlier_quantile)) & (q_top < outlier_max_q)
    clean = ~outlier & ((top == labels) | (q_given >= keep_threshold))
    relabel = (~outlier & ~clean & (q_top >= relabel_threshold) & (q_given < relabel_max_given)
               & (knn_top == top) & (oof_top == top))
    action[outlier] = OUTLIER
    action[clean] = CLEAN
    action[relabel] = RELABEL

    capped = 0
    for c in range(num_classes):
        idx = ((labels == c) & (action == RELABEL)).nonzero().flatten()
        cap = int(max_relabel_frac * (labels == c).sum().item())
        if len(idx) > cap:
            order = q_top[idx].argsort(descending=True)
            action[idx[order[cap:]]] = AMBIGUOUS
            capped += len(idx) - cap

    promoted = 0
    new_label = torch.where(action == RELABEL, top, labels)
    for c in range(num_classes):
        trusted = ((new_label == c) & ((action == CLEAN) | (action == RELABEL))).sum().item()
        need = min_per_class - trusted
        if need <= 0:
            continue
        for kind in (AMBIGUOUS, OUTLIER):
            cand = ((labels == c) & (action == kind)).nonzero().flatten()
            if need <= 0 or len(cand) == 0:
                continue
            chosen = cand[q[cand, c].argsort(descending=True)[:need]]
            action[chosen] = CLEAN
            promoted += len(chosen)
            need -= len(chosen)
    new_label = torch.where(action == RELABEL, top, labels)
    return action, new_label, {"relabel_capped": capped, "floor_promoted": promoted}


def audit_labels(feats, labels, num_classes, epochs, probe_cfg, seed, k=10, repeats=3,
                 folds=5, outlier_quantile=0.03, outlier_max_q=0.4, keep_threshold=0.3,
                 relabel_threshold=0.6, relabel_max_given=0.15, max_relabel_frac=0.5,
                 min_per_class=8, weight_floor=0.2):
    feats, labels = feats.float(), labels.long()
    counts = torch.bincount(labels, minlength=num_classes)
    k_eff = max(1, min(k, int(counts[counts > 0].min().item()) - 1, len(labels) - 1))
    p_knn, density = knn_votes(feats, labels, num_classes, k_eff)
    p_oof = oof_probe_probs(feats, labels, num_classes, epochs, probe_cfg, seed, repeats, folds)
    q = 0.5 * p_knn + 0.5 * p_oof
    action, new_label, guards = assign_actions(
        q, p_knn, p_oof, labels, density, num_classes, outlier_quantile, outlier_max_q,
        keep_threshold, relabel_threshold, relabel_max_given, max_relabel_frac, min_per_class)
    trusted = (action == CLEAN) | (action == RELABEL)
    q_new = q.gather(1, new_label[:, None]).squeeze(1)
    q_top, top = q.max(dim=1)
    return {
        "action": action,
        "new_label": new_label,
        "trusted": trusted,
        "clean": action == CLEAN,
        "weights": q_new.clamp_min(weight_floor),
        "q": q,
        "q_given": q.gather(1, labels[:, None]).squeeze(1),
        "q_top": q_top,
        "top": top,
        "knn_top": p_knn.argmax(dim=1),
        "oof_top": p_oof.argmax(dim=1),
        "density": density,
        "k": k_eff,
        "epochs": epochs,
        "guards": guards,
    }


def soft_targets(audit, num_classes, alpha):
    onehot = F.one_hot(audit["new_label"], num_classes).float()
    return alpha * onehot + (1.0 - alpha) * audit["q"]


def summarize_audit(audit):
    n = len(audit["action"])
    counts = {name: int((audit["action"] == i).sum().item()) for i, name in enumerate(ACTIONS)}
    clean_frac = counts["clean"] / max(n, 1)
    return {
        "n": n,
        "counts": counts,
        "fractions": {k: v / max(n, 1) for k, v in counts.items()},
        "k": audit["k"],
        "detection_probe_epochs": audit["epochs"],
        "guards": audit["guards"],
        "low_clean_warning": clean_frac < LOW_CLEAN_WARNING,
    }


def format_audit_summary(summary):
    c, n = summary["counts"], summary["n"]
    line = (f"label audit ({n} images, k={summary['k']}, detection probe "
            f"{summary['detection_probe_epochs']} epochs): "
            + ", ".join(f"{name} {c[name]} ({100 * c[name] / max(n, 1):.1f}%)" for name in ACTIONS)
            + f" | relabel capped {summary['guards']['relabel_capped']}, "
              f"floor promoted {summary['guards']['floor_promoted']}")
    if summary["low_clean_warning"]:
        line += (f"\n  WARNING: under {100 * LOW_CLEAN_WARNING:.0f}% of images are CLEAN. This "
                 f"more likely means weak features than labels this bad; check the audit CSV.")
    return line


def write_audit_csv(path, audit, file_paths, labels):
    order = audit["q_given"].argsort()
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["file_path", "given_label", "action", "new_label", "q_given", "q_top",
                    "top_class", "knn_top", "oof_top", "density"])
        for i in order.tolist():
            w.writerow([file_paths[i], int(labels[i]), ACTIONS[int(audit["action"][i])],
                        int(audit["new_label"][i]), f"{audit['q_given'][i].item():.4f}",
                        f"{audit['q_top'][i].item():.4f}", int(audit["top"][i]),
                        int(audit["knn_top"][i]), int(audit["oof_top"][i]),
                        f"{audit['density'][i].item():.4f}"])
