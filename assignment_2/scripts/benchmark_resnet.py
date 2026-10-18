"""
Synthetic-input benchmark for the three backbone candidates.

Compares the ResNet-18 @128, ResNet-18 @160, and ResNet-34 @160 configurations on
parameter count, forward throughput, and forward+backward throughput, plus peak
GPU memory when run on CUDA. Uses only synthetic tensors -- no dataset, weights,
or downloads.

    python scripts/benchmark_resnet.py                 # auto device, batch 128
    python scripts/benchmark_resnet.py --batch-size 256
    python scripts/benchmark_resnet.py --device cpu --iters 5

NOTE (scope boundary): throughput and parameter count alone do NOT decide which
architecture to use. The real selection happens later from frozen linear-probe
validation accuracy after SimCLR training. This script only helps gauge whether a
config fits comfortably in compute/memory budget.
"""

import argparse
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.resnet import resnet18_custom, resnet34_custom  # noqa: E402
from models.model_stats import count_parameters, format_count  # noqa: E402


CONFIGS = [
    ("resnet18 @128", resnet18_custom, (128, 128)),
    ("resnet18 @160", resnet18_custom, (160, 160)),
    ("resnet34 @160", resnet34_custom, (160, 160)),
]


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_forward(model, x, device, iters, warmup):
    """Return images/second for inference-only forward passes."""
    model.eval()
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        _synchronize(device)
        start = time.perf_counter()
        for _ in range(iters):
            model(x)
        _synchronize(device)
        elapsed = time.perf_counter() - start
    return (x.shape[0] * iters) / elapsed


def benchmark_forward_backward(model, x, device, iters, warmup):
    """Return images/second for forward+backward passes."""
    model.train()
    for _ in range(warmup):
        model.zero_grad(set_to_none=True)
        model(x).mean().backward()
    _synchronize(device)
    start = time.perf_counter()
    for _ in range(iters):
        model.zero_grad(set_to_none=True)
        model(x).mean().backward()
    _synchronize(device)
    elapsed = time.perf_counter() - start
    return (x.shape[0] * iters) / elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--iters", type=int, default=10,
                        help="timed iterations per measurement")
    parser.add_argument("--warmup", type=int, default=3,
                        help="untimed warm-up iterations")
    parser.add_argument("--device", default="auto",
                        choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    print(f"Device: {device}"
          + (f" ({torch.cuda.get_device_name(device)})"
             if device.type == "cuda" else ""))
    print(f"Batch size: {args.batch_size} | iters: {args.iters} | "
          f"warmup: {args.warmup}\n")

    header = (f"{'config':<16}{'params':>10}{'res':>10}"
              f"{'fwd img/s':>12}{'fwd+bwd img/s':>16}{'peak MiB':>12}")
    print(header)
    print("-" * len(header))

    for name, factory, (h, w) in CONFIGS:
        model = factory().to(device)
        total, _ = count_parameters(model)
        x = torch.randn(args.batch_size, 3, h, w, device=device)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        fwd = benchmark_forward(model, x, device, args.iters, args.warmup)
        fwdbwd = benchmark_forward_backward(model, x, device, args.iters, args.warmup)

        if device.type == "cuda":
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            peak_str = f"{peak_mb:>12.0f}"
        else:
            peak_str = f"{'n/a':>12}"

        print(f"{name:<16}{format_count(total):>10}{f'{h}x{w}':>10}"
              f"{fwd:>12.1f}{fwdbwd:>16.1f}{peak_str}")

        del model, x
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("\nReminder: final architecture is chosen from linear-probe accuracy, "
          "not from these numbers.")


if __name__ == "__main__":
    main()
