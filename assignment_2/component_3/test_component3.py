import csv
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from component_3.fit_submission import make_bundle, select_probe_epochs, stratified_folds
from component_3.ood import (
    SCORERS,
    auroc,
    calibrate_threshold,
    class_centroids,
    compute_scores,
    ncm_score,
    patch_shuffle,
    select_best_scorer,
)
from eval.linear_probe import build_encoder_from_config
from models.simclr import build_simclr_model
from scripts.eval_predictions import evaluate

NUM_CLASSES = 50
IMAGE_SIZE = 32


def test_auroc():
    known = np.arange(10, dtype=float)
    ood = np.arange(10, 20, dtype=float)
    assert abs(auroc(known, ood) - 1.0) < 1e-9
    assert abs(auroc(ood, known) - 0.0) < 1e-9
    assert abs(auroc(np.ones(5), np.ones(7)) - 0.5) < 1e-9
    print("  [A] AUROC: separated=1.0, reversed=0.0, tied=0.5")


def test_scorer_orientation():
    confident = torch.zeros(1, NUM_CLASSES)
    confident[0, 3] = 20.0
    flat = torch.zeros(1, NUM_CLASSES)
    feats = torch.randn(2, 16)
    cents = class_centroids(feats, torch.tensor([0, 1]), 2)
    s_conf = compute_scores(feats[:1], confident, cents)
    s_flat = compute_scores(feats[:1], flat, cents)
    assert s_flat["msp"] > s_conf["msp"]
    assert s_flat["energy"] > s_conf["energy"]
    on_centroid = ncm_score(cents[:1] * 5.0, cents)
    orthogonal = ncm_score(torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, 1.0]]))
    assert on_centroid.abs().max() < 1e-5 and abs(orthogonal.item() - 1.0) < 1e-6
    print("  [B] higher score = more unknown for msp, energy and ncm")


def test_threshold_quantile():
    scores = torch.arange(1000, dtype=torch.float32)
    thr = calibrate_threshold(scores, 0.95)
    flagged = (scores > thr).float().mean().item()
    assert abs(flagged - 0.05) < 0.002
    print(f"  [C] quantile 0.95 flags {100 * flagged:.1f}% of knowns")


def test_select_best_scorer():
    known = {"msp": torch.zeros(20), "energy": torch.zeros(20), "ncm": torch.zeros(20)}
    proxies = {"p": {"msp": torch.zeros(20), "energy": torch.ones(20),
                     "ncm": torch.zeros(20)}}
    best, table = select_best_scorer(known, proxies)
    assert best == "energy" and table["energy"]["p"] == 1.0
    assert select_best_scorer(known, {})[0] == "energy"
    print("  [D] scorer selection picks the best-separating method")


def test_patch_shuffle():
    images = torch.randn(3, 3, 32, 32)
    out = patch_shuffle(images, generator=torch.Generator().manual_seed(0))
    assert out.shape == images.shape
    for i in range(3):
        assert torch.equal(out[i].flatten().sort().values, images[i].flatten().sort().values)
    assert not torch.equal(out, images)
    print("  [E] patch shuffle keeps pixel content, destroys layout")


def test_stratified_folds():
    labels = torch.arange(NUM_CLASSES).repeat_interleave(26)
    folds = stratified_folds(labels, 5, seed=0)
    for k in range(5):
        assert len(labels[folds == k].unique()) == NUM_CLASSES
    assert set(folds.tolist()) == set(range(5))
    print("  [F] every fold contains every class")


def make_test_bundle(path, scorer="energy", threshold=None):
    torch.manual_seed(0)
    config = {"encoder": "resnet18", "zero_init_residual": True, "stem": "cifar",
              "image_size": IMAGE_SIZE, "experiment": "synthetic"}
    encoder = build_encoder_from_config(config)
    probe = torch.nn.Linear(512, NUM_CLASSES)
    head = {"mu": torch.zeros(1, 512), "sigma": torch.ones(1, 512), "probe": probe,
            "centroids": torch.nn.functional.normalize(torch.randn(NUM_CLASSES, 512), dim=1)}
    oof = {s: torch.randn(200) for s in SCORERS}
    thresholds = {s: (threshold if threshold is not None else 1e9) for s in SCORERS}
    bundle = make_bundle(config, encoder.state_dict(), IMAGE_SIZE, [0.5] * 3, [0.25] * 3,
                         head, NUM_CLASSES, scorer, thresholds, oof, 1.0, 0.95)
    torch.save(bundle, path)


def write_images(root, n):
    paths = []
    rng = np.random.default_rng(0)
    for i in range(n):
        p = root / f"test_{i:05d}.png"
        h, w = (375, 500) if i % 2 else (500, 375)
        Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(p)
        paths.append(str(p))
    corrupt = root / "corrupt.png"
    corrupt.write_bytes(b"not a png")
    paths.append(str(corrupt))
    paths.append(str(root / "missing.png"))
    return paths


def run_test_py(csv_path, out_dir, bundle_path, *extra):
    cmd = [sys.executable, str(REPO_ROOT / "test.py"), "--test-csv", str(csv_path),
           "--output-path", str(out_dir), "--bundle", str(bundle_path),
           "--num-workers", "0", "--device", "cpu", *extra]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]
    with open(Path(out_dir) / "predictions.csv", newline="") as f:
        return list(csv.reader(f))


def test_end_to_end_test_py():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        paths = write_images(tmp, 6)
        ids = [str(100 + i) for i in range(len(paths))]
        csv_path = tmp / "test.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "file_path"])
            w.writerows(zip(ids, paths))
        bundle_path = tmp / "bundle.pt"
        make_test_bundle(bundle_path)
        out_dir = tmp / "out" / "nested"

        rows = run_test_py(csv_path, out_dir, bundle_path)
        assert rows[0] == ["id", "file_path", "label"]
        body = rows[1:]
        assert len(body) == len(paths)
        assert [r[0] for r in body] == ids and [r[1] for r in body] == paths
        labels = [int(r[2]) for r in body]
        assert all(0 <= x <= NUM_CLASSES for x in labels)
        assert labels[-2] == NUM_CLASSES and labels[-1] == NUM_CLASSES
        assert all(x < NUM_CLASSES for x in labels[:-2])

        rows_all_unknown = run_test_py(csv_path, out_dir, bundle_path, "--threshold=-1e9")
        assert all(int(r[2]) == NUM_CLASSES for r in rows_all_unknown[1:])
    print("  [G] test.py: exact header, ids/paths verbatim, nested output dir created,")
    print("      corrupt + missing images -> 50, threshold override works")


def test_select_probe_epochs():
    curve = [0.10, 0.20, 0.300, 0.330, 0.336, 0.334, 0.320, 0.300]
    assert select_probe_epochs(curve, 0.0) == 5
    assert select_probe_epochs(curve, 0.0025) == 5
    assert select_probe_epochs(curve, 0.01) == 4
    print("  [H] auto probe epochs = earliest epoch within tolerance of the peak")


def write_test_csv(tmp, paths):
    ids = [str(100 + i) for i in range(len(paths))]
    csv_path = tmp / "test.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "file_path"])
        w.writerows(zip(ids, paths))
    return csv_path, ids


def make_proj1_bundle(path, threshold, zero_ood=False):
    torch.manual_seed(0)
    config = {"encoder": "resnet18", "zero_init_residual": True, "stem": "cifar",
              "image_size": IMAGE_SIZE, "experiment": "synthetic_proj1"}
    model = build_simclr_model("resnet18", zero_init_residual=True)
    cls_probe = torch.nn.Linear(512, NUM_CLASSES)
    with torch.no_grad():
        cls_probe.weight.mul_(100.0)
    ood_probe = torch.nn.Linear(512, NUM_CLASSES)
    if zero_ood:
        with torch.no_grad():
            ood_probe.weight.zero_()
            ood_probe.bias.zero_()
    head = {"mu": torch.zeros(1, 512), "sigma": torch.ones(1, 512), "probe": cls_probe,
            "ood_probe": ood_probe,
            "centroids": torch.nn.functional.normalize(torch.randn(NUM_CLASSES, 512), dim=1)}
    oof = {s: torch.randn(200) for s in SCORERS}
    thresholds = {s: threshold for s in SCORERS}
    bundle = make_bundle(config, model.encoder.state_dict(), IMAGE_SIZE, [0.5] * 3, [0.25] * 3,
                         head, NUM_CLASSES, "energy", thresholds, oof, 1.0, 0.95,
                         feature_layer="proj1", head_state=model.projection_head.state_dict())
    assert bundle["feature_layer"] == "proj1" and bundle["ood_probe_state"] is not None
    torch.save(bundle, path)


def test_proj1_decoupled_bundle():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        paths = write_images(tmp, 4)
        csv_path, ids = write_test_csv(tmp, paths)
        bundle_path = tmp / "proj1.pt"
        make_proj1_bundle(bundle_path, threshold=1e9)
        rows = run_test_py(csv_path, tmp / "out", bundle_path)
        assert rows[0] == ["id", "file_path", "label"] and len(rows) - 1 == len(paths)
        labels = [int(r[2]) for r in rows[1:]]
        assert all(x < NUM_CLASSES for x in labels[:-2]) and labels[-2:] == [NUM_CLASSES] * 2
    print("  [I] proj1 bundle (encoder + head layer 1, separate OOD probe) runs through test.py")


def test_ood_score_uses_ood_probe():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        paths = write_images(tmp, 4)[:-2]
        csv_path, _ = write_test_csv(tmp, paths)
        bundle_path = tmp / "decoupled.pt"
        make_proj1_bundle(bundle_path, threshold=-10.0, zero_ood=True)
        rows = run_test_py(csv_path, tmp / "out", bundle_path)
        assert all(int(r[2]) == NUM_CLASSES for r in rows[1:]), rows
    print("  [J] energy comes from the OOD probe (zero OOD logits -> all flagged), "
          "not the confident classifier")


def test_old_bundle_back_compat():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        paths = write_images(tmp, 3)
        csv_path, _ = write_test_csv(tmp, paths)
        bundle_path = tmp / "old.pt"
        make_test_bundle(bundle_path)
        bundle = torch.load(bundle_path, weights_only=False)
        for key in ("feature_layer", "head_state", "ood_probe_state"):
            bundle.pop(key, None)
        torch.save(bundle, bundle_path)
        rows = run_test_py(csv_path, tmp / "out", bundle_path)
        assert len(rows) - 1 == len(paths)
    print("  [K] bundles without feature_layer / head / OOD probe still run (encoder, shared probe)")


def test_eval_predictions():
    true = {"1": 3, "2": 7, "3": 50, "4": 50, "5": 9}
    pred = {"1": 3, "2": 50, "3": 50, "4": 12, "5": 9}
    r = evaluate(pred, true, 50)
    assert (r["n_known"], r["n_unknown"]) == (3, 2)
    assert abs(r["known_acc"] - 2 / 3) < 1e-9 and abs(r["known_false_reject"] - 1 / 3) < 1e-9
    assert r["known_wrong_class"] == 0.0 and abs(r["unknown_recall"] - 0.5) < 1e-9
    assert abs(r["overall_acc"] - 3 / 5) < 1e-9 and abs(r["predicted_unknown"] - 2 / 5) < 1e-9
    print("  [L] eval_predictions: known acc, known->50, unknown recall, overall all correct")


def noisy_features(n_per_class=26, dim=64, flip_frac=0.3, n_outliers=20, seed=0):
    g = torch.Generator().manual_seed(seed)
    means = torch.randn(NUM_CLASSES, dim, generator=g) * 3.0
    true = torch.arange(NUM_CLASSES).repeat_interleave(n_per_class)
    feats = means[true] + torch.randn(len(true), dim, generator=g)
    given = true.clone()
    flip = torch.rand(len(true), generator=g) < flip_frac
    shift = torch.randint(1, NUM_CLASSES, (len(true),), generator=g)
    given[flip] = (true[flip] + shift[flip]) % NUM_CLASSES
    outliers = torch.randn(n_outliers, dim, generator=g) * 3.0
    feats = torch.cat([feats, outliers])
    true = torch.cat([true, torch.full((n_outliers,), NUM_CLASSES)])
    given = torch.cat([given, torch.randint(0, NUM_CLASSES, (n_outliers,), generator=g)])
    flip = torch.cat([flip, torch.ones(n_outliers, dtype=torch.bool)])
    return feats, given, true, flip


PROBE_CFG = {"lr": 1e-2, "weight_decay": 0.0, "label_smoothing": 0.1, "batch_size": 256,
             "device": torch.device("cpu")}


def test_noise_audit_recovers_flips():
    from component_3.noise import ACTIONS, CLEAN, OUTLIER, RELABEL, audit_labels
    feats, given, true, flip = noisy_features()
    audit = audit_labels(feats, given, NUM_CLASSES, 10, PROBE_CFG, seed=0)
    action, new = audit["action"], audit["new_label"]
    known = true < NUM_CLASSES
    flipped, kept = known & flip, known & ~flip
    flagged_flips = (action[flipped] != CLEAN).float().mean().item()
    clean_kept = (action[kept] == CLEAN).float().mean().item()
    rel = flipped & (action == RELABEL)
    relabel_ok = (new[rel] == true[rel]).float().mean().item()
    outlier_hit = (action[~known] == OUTLIER).float().mean().item()
    trusted_ok = (audit["new_label"][audit["trusted"] & known]
                  == true[audit["trusted"] & known]).float().mean().item()
    assert flagged_flips > 0.8, flagged_flips
    assert clean_kept > 0.9, clean_kept
    assert rel.sum() > 0.5 * flipped.sum() and relabel_ok > 0.95, (rel.sum(), relabel_ok)
    assert outlier_hit >= 0.5, outlier_hit
    assert trusted_ok > 0.95, trusted_ok
    assert audit["weights"].min() >= 0.2 - 1e-6
    counts = {ACTIONS[i]: int((action == i).sum()) for i in range(4)}
    print(f"  [M] 30% planted flips: {100 * flagged_flips:.0f}% flagged, "
          f"{100 * relabel_ok:.0f}% of relabels correct, {100 * clean_kept:.0f}% of true labels "
          f"kept, {100 * outlier_hit:.0f}% of planted outliers -> OUTLIER, trusted set "
          f"{100 * trusted_ok:.1f}% correct | {counts}")


def test_noise_guards():
    from component_3.noise import CLEAN, RELABEL, assign_actions
    n_per = 20
    labels = torch.arange(3).repeat_interleave(n_per)
    q = torch.zeros(len(labels), 3)
    q[:, 0] = 0.05
    q[labels == 0, 1] = 0.9
    q[labels == 0, 2] = 0.05
    q[labels == 1, 1] = 0.9
    q[labels == 2, 2] = 0.9
    q = q / q.sum(dim=1, keepdim=True)
    q[labels == 0, 1] += torch.linspace(0, 0.01, n_per)
    density = torch.ones(len(labels))
    action, new, guards = assign_actions(q, q, q, labels, density, 3, max_relabel_frac=0.5,
                                         min_per_class=8)
    folder0 = labels == 0
    relabelled = (action[folder0] == RELABEL).sum().item()
    trusted0 = ((new == 0) & ((action == CLEAN) | (action == RELABEL))).sum().item()
    assert relabelled <= n_per // 2, relabelled
    assert guards["relabel_capped"] == n_per - n_per // 2
    assert trusted0 >= 8, trusted0
    assert (new[action == RELABEL] == 1).all()
    print(f"  [N] guards: folder fully claimed by another class -> {relabelled}/{n_per} relabelled "
          f"(cap 50%), {trusted0} kept for its own class (floor 8)")


def test_robust_probe_variants():
    from component_3.probe import average_probes, train_probe
    g = torch.Generator().manual_seed(1)
    means = torch.randn(NUM_CLASSES, 64, generator=g) * 3.0
    true = torch.arange(NUM_CLASSES).repeat_interleave(26)
    x = means[true] + torch.randn(len(true), 64, generator=g)
    noisy = true.clone()
    flip = torch.rand(len(true), generator=g) < 0.3
    noisy[flip] = (true[flip] + 1 + torch.randint(0, NUM_CLASSES - 1, (int(flip.sum()),),
                                                  generator=g)) % NUM_CLASSES
    x_test = means[torch.arange(NUM_CLASSES).repeat_interleave(5)] + torch.randn(250, 64, generator=g)
    y_test = torch.arange(NUM_CLASSES).repeat_interleave(5)
    soft = 0.5 * torch.nn.functional.one_hot(noisy, NUM_CLASSES).float() + 0.5 / NUM_CLASSES
    variants = {
        "ce": {},
        "gce": {"loss_type": "gce"},
        "sce": {"loss_type": "sce"},
        "weights": {"weights": torch.where(flip, 0.2, 1.0)},
        "soft": {"targets": soft},
        "mixup": {"mixup_alpha": 0.4},
    }
    accs = {}
    for name, kw in variants.items():
        probe, _ = train_probe(x, noisy, NUM_CLASSES, 30, 1e-2, 0.0, 0.1, 256,
                               torch.device("cpu"), 0, **kw)
        with torch.no_grad():
            accs[name] = (probe(x_test).argmax(1) == y_test).float().mean().item()
        assert accs[name] > 0.85, (name, accs[name])
    probes = [train_probe(x, noisy, NUM_CLASSES, 5, 1e-2, 0.0, 0.1, 256, torch.device("cpu"),
                          s)[0] for s in range(3)]
    avg = average_probes(probes)
    with torch.no_grad():
        mean_logits = torch.stack([p(x_test) for p in probes]).mean(0)
        assert torch.allclose(avg(x_test), mean_logits, atol=1e-5)
    assert average_probes(probes[:1]) is probes[0]
    print("  [O] ce/gce/sce/trust-weights/soft targets/mixup all train on 30% flips: "
          + ", ".join(f"{k} {100 * v:.0f}%" for k, v in accs.items())
          + "; averaged-weights probe == mean of logits")


def write_class_folders(root, n_per_class=10):
    rng = np.random.default_rng(0)
    for c in range(NUM_CLASSES):
        d = root / f"class_{c}"
        d.mkdir(parents=True)
        color = rng.integers(40, 215, 3)
        for i in range(n_per_class):
            img = np.clip(color + rng.integers(-30, 30, (40, 48, 3)), 0, 255).astype(np.uint8)
            Image.fromarray(img).save(d / f"img_{c:02d}_{i:02d}.png")


def test_fit_with_clean_labels():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        data = tmp / "labelled"
        write_class_folders(data)
        torch.manual_seed(0)
        config = {"encoder": "resnet18", "zero_init_residual": True, "stem": "cifar",
                  "image_size": IMAGE_SIZE, "experiment": "synthetic_clean"}
        encoder = build_encoder_from_config(config)
        ckpt_path = tmp / "encoder.pt"
        torch.save({"config": config, "encoder_state": encoder.state_dict(),
                    "mean": [0.5] * 3, "std": [0.25] * 3}, ckpt_path)
        bundle_path = tmp / "bundle" / "ood_bundle.pt"
        cmd = [sys.executable, str(REPO_ROOT / "component_3" / "fit_submission.py"),
               "--encoder-checkpoint", str(ckpt_path), "--feature-layer", "encoder",
               "--data-root", str(data), "--output", str(bundle_path), "--device", "cpu",
               "--num-workers", "0", "--max-probe-epochs", "4", "--ood-probe-epochs", "4",
               "--audit-repeats", "1", "--min-per-class", "3", "--clean-labels",
               "--cls-loss", "gce", "--trust-weighting", "--cls-soft-alpha", "0.8",
               "--mixup-alpha", "0.4", "--probe-seeds", "2"]
        result = subprocess.run(cmd, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr[-3000:]
        assert "label audit" in result.stdout and "CLEAN images only" in result.stdout
        audit_csv = bundle_path.with_name("ood_bundle_noise_audit.csv")
        with open(audit_csv, newline="") as f:
            audit_rows = list(csv.DictReader(f))
        assert len(audit_rows) == NUM_CLASSES * 10
        assert {r["action"] for r in audit_rows} <= {"clean", "relabel", "ambiguous", "outlier"}
        bundle = torch.load(bundle_path, weights_only=False)
        lc = bundle["extra"]["label_cleaning"]
        trusted = lc["all"]["counts"]["clean"] + lc["all"]["counts"]["relabel"]
        assert len(bundle["oof_known_scores"]["energy"]) == trusted
        assert bundle["extra"]["classifier"]["probe_seeds"] == 2
        paths = write_images(tmp, 3)
        csv_path, _ = write_test_csv(tmp, paths)
        rows = run_test_py(csv_path, tmp / "out", bundle_path)
        assert len(rows) - 1 == len(paths)
        bad = subprocess.run([sys.executable, str(REPO_ROOT / "component_3" / "fit_submission.py"),
                              "--data-root", str(data), "--trust-weighting"],
                             capture_output=True, text=True)
        assert bad.returncode != 0 and "need --clean-labels" in bad.stderr
    print(f"  [P] fit --clean-labels (+gce, trust weights, soft, mixup, 2 seeds) -> audit CSV, "
          f"threshold on {trusted} trusted knowns, bundle runs through test.py")


def test_default_path_unchanged():
    from component_3.probe import train_probe
    g = torch.Generator().manual_seed(2)
    x = torch.randn(300, 32, generator=g)
    y = torch.randint(0, 10, (300,), generator=g)
    a, ha = train_probe(x, y, 10, 3, 1e-3, 0.0, 0.1, 64, torch.device("cpu"), 7,
                        eval_x=x, eval_y=y)
    torch.manual_seed(7)
    ref = torch.nn.Linear(32, 10)
    opt = torch.optim.Adam(ref.parameters(), lr=1e-3, weight_decay=0.0)
    crit = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    for _ in range(3):
        perm = torch.randperm(300)
        for s in range(0, 300, 64):
            idx = perm[s:s + 64]
            loss = crit(ref(x[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    assert torch.equal(a.weight, ref.weight) and torch.equal(a.bias, ref.bias)
    assert len(ha) == 3
    print("  [Q] default probe training (no robustness flags) is bit-identical to before")


def main():
    tests = [
        ("Test A - AUROC", test_auroc),
        ("Test B - scorer orientation", test_scorer_orientation),
        ("Test C - threshold quantile", test_threshold_quantile),
        ("Test D - scorer selection", test_select_best_scorer),
        ("Test E - patch shuffle", test_patch_shuffle),
        ("Test F - stratified folds", test_stratified_folds),
        ("Test G - end-to-end test.py", test_end_to_end_test_py),
        ("Test H - auto probe epochs", test_select_probe_epochs),
        ("Test I - proj1 decoupled bundle", test_proj1_decoupled_bundle),
        ("Test J - OOD probe used for scoring", test_ood_score_uses_ood_probe),
        ("Test K - old bundle back-compat", test_old_bundle_back_compat),
        ("Test L - eval_predictions", test_eval_predictions),
        ("Test M - noise audit recovers planted flips", test_noise_audit_recovers_flips),
        ("Test N - audit guards (relabel cap, class floor)", test_noise_guards),
        ("Test O - robust probe variants", test_robust_probe_variants),
        ("Test P - fit with --clean-labels end-to-end", test_fit_with_clean_labels),
        ("Test Q - default probe path unchanged", test_default_path_unchanged),
    ]
    failures = 0
    for title, fn in tests:
        print(title)
        try:
            fn()
        except AssertionError as exc:
            failures += 1
            print(f"  FAILED: {exc}")
        except Exception as exc:
            failures += 1
            print(f"  ERROR: {type(exc).__name__}: {exc}")
        print()

    if failures:
        print(f"{failures} test(s) failed.")
        sys.exit(1)
    print("All tests passed.")


if __name__ == "__main__":
    main()
