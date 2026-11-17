"""Verify the strict assignment constraints using an exported checkpoint.

This is intentionally separate from the CPU unit suite because latency must be
measured on a CUDA evaluation-style machine with the real trained weights.

    python tests/verify_assignment_constraints.py --checkpoint-dir checkpoints/final

The command exits nonzero unless:
  * trainable parameters are strictly less than 50,000,000;
  * every timed batch-size-1 sample is generated in strictly less than 1 second;
  * generated samples have the configured RGB shape and uint8 dtype;
  * peak allocated CUDA memory is below 8 GiB.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint-dir", default=str(REPO_ROOT / "checkpoints" / "final"))
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--max-parameters", type=int, default=50_000_000)
    parser.add_argument("--max-seconds", type=float, default=1.0)
    parser.add_argument("--max-vram-gib", type=float, default=8.0)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--cfg", type=float, default=None)
    parser.add_argument("--method", choices=("euler", "midpoint", "heun", "rk4"), default=None)
    parser.add_argument("--time-schedule", choices=("linear", "edm"), default=None)
    args = parser.parse_args(argv)
    if args.samples < 1 or args.warmup < 0:
        parser.error("--samples must be positive and --warmup must be non-negative")

    import torch
    from t2i.inference import Generator

    if not torch.cuda.is_available():
        raise SystemExit("FAIL: CUDA is required for the assignment latency constraint")

    checkpoint_dir = Path(args.checkpoint_dir)
    required = ("config.json", "tokenizer.json", "model.pt")
    missing = [name for name in required if not (checkpoint_dir / name).is_file()]
    if missing:
        raise SystemExit(f"FAIL: checkpoint is missing {', '.join(missing)}")

    generator = Generator(checkpoint_dir, device="cuda")
    parameters = generator.params()
    total_parameters = parameters["total"]
    failures = []
    if not total_parameters < args.max_parameters:
        failures.append(
            f"parameters {total_parameters:,} must be strictly less than {args.max_parameters:,}"
        )

    overrides = {
        key: value for key, value in (
            ("steps", args.steps), ("cfg", args.cfg), ("method", args.method),
            ("time_schedule", args.time_schedule),
        ) if value is not None
    }
    prompts = (
        "a dog sitting on a wooden bench",
        "a dog trying to catch a ball while in the air",
        "a wet dog shaking off water",
        "a dog running down a city street",
    )
    for index in range(args.warmup):
        generator([prompts[index % len(prompts)]], [index], **overrides)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    times = []
    for index in range(args.samples):
        torch.cuda.synchronize()
        started = time.perf_counter()
        images = generator(
            [prompts[index % len(prompts)]], [10_000 + index], **overrides
        )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        times.append(elapsed)
        if not elapsed < args.max_seconds:
            failures.append(
                f"sample {index} took {elapsed:.6f}s; each sample must be strictly less than "
                f"{args.max_seconds:.6f}s"
            )
        image = images[0]
        expected_shape = (generator.res, generator.res, 3)
        if image.shape != expected_shape or image.dtype != np.uint8:
            failures.append(
                f"sample {index} has {image.shape}/{image.dtype}; expected {expected_shape}/uint8"
            )

    peak_vram = torch.cuda.max_memory_allocated()
    vram_limit = int(args.max_vram_gib * 1024 ** 3)
    if not peak_vram < vram_limit:
        failures.append(
            f"peak VRAM {peak_vram / 1024 ** 3:.3f} GiB must be below {args.max_vram_gib:.3f} GiB"
        )

    ordered = sorted(times)
    report = {
        "status": "FAIL" if failures else "PASS",
        "device": torch.cuda.get_device_name(torch.cuda.current_device()),
        "parameters": parameters,
        "strict_parameter_limit": args.max_parameters,
        "sampler": {**generator.cfg["sample"], **overrides},
        "samples": args.samples,
        "seconds": {
            "min": min(times),
            "median": statistics.median(times),
            "p90": ordered[int(0.9 * (len(ordered) - 1))],
            "max": max(times),
            "strict_per_sample_limit": args.max_seconds,
        },
        "peak_vram_gib": peak_vram / 1024 ** 3,
        "failures": failures,
    }
    print(json.dumps(report, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
