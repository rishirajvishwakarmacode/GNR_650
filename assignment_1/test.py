import argparse
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.join(_here, "src"))

import numpy as np

from vit import ViT
from utility.loss import CrossEntropyLoss
from utility.optimizer import _iter_params, collect_modules
from cuda_ops.matmul import to_host, to_device


def _compute_loss(model, loss_fn, images, labels):
    logits = model.forward(images)
    return float(loss_fn.forward(logits, labels))


def gradient_check(model, loss_fn, images, labels, epsilon=1e-3, num_checks=3, tol=5e-3):
    logits = model.forward(images)
    loss_fn.forward(logits, labels)
    model.backward(loss_fn.backward())

    modules = collect_modules(model)
    rng = np.random.default_rng(0)

    max_relerr = 0.0
    total_checks = 0
    failed = 0

    for module in modules:
        params_to_check = list(_iter_params(module))
        for name, _, _, grad in params_to_check:
            grad_host = to_host(grad).copy()
            param_host_original = to_host(getattr(module, name)).copy()

            flat_size = param_host_original.size
            k = min(num_checks, flat_size)
            check_indices = rng.integers(0, flat_size, size=k)

            for flat_idx in check_indices:
                multi_idx = np.unravel_index(int(flat_idx), param_host_original.shape)
                original_value = param_host_original[multi_idx]

                perturbed = param_host_original.copy()
                perturbed[multi_idx] = original_value + epsilon
                setattr(module, name, to_device(perturbed.astype(np.float32)))
                loss_plus = _compute_loss(model, loss_fn, images, labels)

                perturbed[multi_idx] = original_value - epsilon
                setattr(module, name, to_device(perturbed.astype(np.float32)))
                loss_minus = _compute_loss(model, loss_fn, images, labels)

                setattr(module, name, to_device(param_host_original.astype(np.float32)))

                numerical = (loss_plus - loss_minus) / (2 * epsilon)
                analytical = float(grad_host[multi_idx])

                denom = max(abs(numerical), abs(analytical), 1e-8)
                relerr = abs(numerical - analytical) / denom

                total_checks += 1
                if relerr > tol:
                    failed += 1
                    marker = "FAIL"
                else:
                    marker = "OK"

                print(f"  [{marker}] {type(module).__name__:22s}.{name:12s} idx={multi_idx} "
                      f"num={numerical:+.6e} ana={analytical:+.6e} relerr={relerr:.2e}")
                max_relerr = max(max_relerr, relerr)

    print(f"\nchecks: {total_checks} total, {failed} failed")
    print(f"max relative error: {max_relerr:.2e}")
    return failed == 0


def parse_args():
    p = argparse.ArgumentParser(description="Numerical gradient check for ViT.")
    p.add_argument("--image-size", type=int, default=8)
    p.add_argument("--patch-size", type=int, default=4)
    p.add_argument("--embed-dim", type=int, default=8)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--num-heads", type=int, default=2)
    p.add_argument("--mlp-ratio", type=int, default=2)
    p.add_argument("--num-classes", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--epsilon", type=float, default=1e-3)
    p.add_argument("--num-checks", type=int, default=3)
    p.add_argument("--tol", type=float, default=5e-3)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()

    np.random.seed(args.seed)

    model = ViT(
        img_size=args.image_size, patch_size=args.patch_size,
        embed_dim=args.embed_dim, num_layers=args.num_layers,
        num_heads=args.num_heads, mlp_ratio=args.mlp_ratio,
        num_classes=args.num_classes, seed=args.seed,
    )
    loss_fn = CrossEntropyLoss()

    rng = np.random.default_rng(args.seed)
    images = rng.uniform(-1, 1, (args.batch_size, args.image_size, args.image_size, 3)).astype(np.float32)
    labels = rng.integers(0, args.num_classes, (args.batch_size,)).astype(np.int64)

    print(f"Model: img={args.image_size} patch={args.patch_size} embed={args.embed_dim} "
          f"layers={args.num_layers} heads={args.num_heads} classes={args.num_classes}")
    print(f"Batch: B={args.batch_size} epsilon={args.epsilon} tol={args.tol}\n")

    passed = gradient_check(model, loss_fn, images, labels,
                            epsilon=args.epsilon, num_checks=args.num_checks, tol=args.tol)

    if passed:
        print("\nPASS")
        sys.exit(0)
    else:
        print("\nFAIL")
        sys.exit(1)


if __name__ == "__main__":
    main()
