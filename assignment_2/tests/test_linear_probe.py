import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.linear_probe import train_linear_classifier
from models.model_stats import count_parameters
from models.resnet import resnet18_custom


def _make_blobs(num_classes, per_class, dim, seed, noise=0.3, center_seed=100):
    cg = torch.Generator().manual_seed(center_seed)
    centers = torch.randn(num_classes, dim, generator=cg) * 5.0
    g = torch.Generator().manual_seed(seed)
    feats, labels = [], []
    for c in range(num_classes):
        pts = centers[c] + noise * torch.randn(per_class, dim, generator=g)
        feats.append(pts)
        labels.append(torch.full((per_class,), c, dtype=torch.long))
    return torch.cat(feats), torch.cat(labels)


def test_frozen_encoder_has_no_trainable_params():
    encoder = resnet18_custom()
    for p in encoder.parameters():
        p.requires_grad = False
    _, trainable = count_parameters(encoder)
    assert trainable == 0
    print("  [A] frozen encoder reports 0 trainable params")


def test_probe_learns_separable_features():
    num_classes, dim = 10, 32
    train_feats, train_labels = _make_blobs(num_classes, 40, dim, seed=0)
    val_feats, val_labels = _make_blobs(num_classes, 10, dim, seed=1)

    result = train_linear_classifier(
        train_feats, train_labels, val_feats, val_labels,
        num_classes=num_classes, epochs=100, lr=1e-2, batch_size=64,
        device="cpu", seed=0)

    assert result["final_train_acc"] > 0.95
    assert result["best_val_acc"] > 0.9
    print(f"  [B] probe val {result['best_val_acc']:.3f} "
          f"train {result['final_train_acc']:.3f}")


def test_probe_output_shape_classes():
    num_classes, dim = 5, 16
    tf, tl = _make_blobs(num_classes, 20, dim, seed=2)
    vf, vl = _make_blobs(num_classes, 5, dim, seed=3)
    result = train_linear_classifier(
        tf, tl, vf, vl, num_classes=num_classes, epochs=30, device="cpu")
    assert 0.0 <= result["best_val_acc"] <= 1.0
    assert 0.0 <= result["final_train_acc"] <= 1.0
    print("  [C] probe returns valid accuracies")


def main():
    tests = [
        ("Test A - frozen encoder", test_frozen_encoder_has_no_trainable_params),
        ("Test B - separable features", test_probe_learns_separable_features),
        ("Test C - valid accuracies", test_probe_output_shape_classes),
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
