"""
OOM-safe maximum-batch-size finder for SimCLR training.

Mirrors one real SimCLR training step -- two concatenated views (2 x batch) through
encoder + projection head, NT-Xent loss, LARS, AMP -- and sweeps batch sizes per
resolution to report peak GPU memory and the largest batch that fits. Uses only
synthetic tensors (no dataset); the dataloader is host-side and not the GPU limiter.

    python scripts/batch_size_ablation.py
    python scripts/batch_size_ablation.py --resolutions 128 160 224 \
        --batch-sizes 256 384 512 640 768 1024

CAVEATS:
- Bigger batch is not free accuracy: adopting batch B needs the LR re-scaled
  (start from base_lr proportional to B/256 for LARS) and re-verified with the
  5-seed probe. The existing bs256 result is a different recipe.
- At 224 this small-image stem (3x3 stride-1, no early maxpool) keeps large feature
  maps, so it fits a much smaller batch than a standard ImageNet ResNet, and raises
  inference cost.
- Synthetic probe slightly underestimates real peak (no pinned dataloader buffers /
  fragmentation); a safety margin is applied, so treat the recommendation as an
  upper-ish bound and confirm with a short real training run.
- CUDA only; the local dev machine has no GPU.
"""

import argparse
import gc
import json
import sys
from pathlib import Path

import torch
from torch.amp import GradScaler, autocast

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from losses.nt_xent import NTXentLoss
from models.simclr import build_simclr_model


def _run_steps(model, optimizer, scaler, criterion, batch, image_size, steps,
               amp, device):
    model.train()
    for _ in range(steps):
        v1 = torch.randn(batch, 3, image_size, image_size, device=device)
        v2 = torch.randn(batch, 3, image_size, image_size, device=device)
        images = torch.cat([v1, v2], dim=0)
        optimizer.zero_grad(set_to_none=True)
        with autocast("cuda", enabled=amp):
            _, projections = model(images)
            loss = criterion(projections[:batch], projections[batch:])
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    torch.cuda.synchronize(device)


def measure(encoder, image_size, batch, steps, temperature, opt_cfg, amp, device):
    from utility.optim import build_optimizer

    model = optimizer = scaler = None
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    try:
        model = build_simclr_model(
            encoder_name=encoder, proj_hidden_dim=512, proj_out_dim=128,
            zero_init_residual=True).to(device)
        optimizer = build_optimizer(
            model, name="lars", lr=opt_cfg["base_lr"],
            weight_decay=opt_cfg["weight_decay"], momentum=opt_cfg["momentum"],
            eta=opt_cfg["eta"])
        scaler = GradScaler("cuda", enabled=amp)
        criterion = NTXentLoss(temperature=temperature)
        _run_steps(model, optimizer, scaler, criterion, batch, image_size,
                   steps, amp, device)
        return {
            "status": "OK",
            "alloc": torch.cuda.max_memory_allocated(device) / 1024 ** 3,
            "reserved": torch.cuda.max_memory_reserved(device) / 1024 ** 3,
        }
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            return {"status": "OOM", "alloc": None, "reserved": None}
        raise
    finally:
        del model, optimizer, scaler
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="SimCLR max-batch-size finder.")
    parser.add_argument("--resolutions", type=int, nargs="+",
                        default=[128, 160, 224])
    parser.add_argument("--batch-sizes", type=int, nargs="+",
                        default=[256, 384, 512, 640, 768, 1024])
    parser.add_argument("--encoder", default="resnet18")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--safety-frac", type=float, default=0.9)
    parser.add_argument("--base-lr", type=float, default=1.2)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--eta", type=float, default=0.001)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if device.type != "cuda":
        print("This finder requires CUDA; no GPU available. Run it on the GPU box.")
        sys.exit(1)

    total_gb = torch.cuda.get_device_properties(device).total_memory / 1024 ** 3
    budget_gb = args.safety_frac * total_gb
    opt_cfg = {"base_lr": args.base_lr, "weight_decay": args.weight_decay,
               "momentum": args.momentum, "eta": args.eta}

    print(f"Device: {torch.cuda.get_device_name(device)} | "
          f"total {total_gb:.1f} GB | amp {args.amp}")
    print(f"Safety budget: {args.safety_frac:.0%} of total = {budget_gb:.1f} GB "
          f"(reserved must stay under this)\n")

    batch_sizes = sorted(args.batch_sizes)
    results = {}
    recommendations = {}
    for image_size in args.resolutions:
        print(f"=== resolution {image_size}x{image_size} ===")
        print(f"{'batch':>8}{'alloc GB':>12}{'reserved GB':>14}{'status':>10}")
        rows = []
        best_fit = None
        for batch in batch_sizes:
            res = measure(args.encoder, image_size, batch, args.steps,
                          args.temperature, opt_cfg, args.amp, device)
            rows.append({"batch": batch, **res})
            if res["status"] == "OK":
                alloc = f"{res['alloc']:.2f}"
                reserved = f"{res['reserved']:.2f}"
                if res["reserved"] <= budget_gb:
                    best_fit = batch
            else:
                alloc = reserved = "-"
            print(f"{batch:>8}{alloc:>12}{reserved:>14}{res['status']:>10}")
            if res["status"] == "OOM":
                break
        results[image_size] = rows
        recommendations[image_size] = best_fit
        last = rows[-1]
        if best_fit is None:
            note = "no tested batch fit the safety budget; lower --batch-sizes"
        elif last["status"] == "OK":
            note = (f"recommended max batch {best_fit}; ceiling not reached, "
                    f"try larger --batch-sizes to push further")
        else:
            note = f"recommended max batch {best_fit} (within {budget_gb:.1f} GB budget)"
        print(f"  -> {note}\n")

    print("================ summary ================")
    for image_size in args.resolutions:
        rec = recommendations[image_size]
        print(f"  {image_size}x{image_size}: "
              f"{'max batch ' + str(rec) if rec else 'none fit budget'}")
    print("\nReminder: re-scale LR (base_lr proportional to batch/256) and re-probe "
          "before trusting a bigger-batch run.")

    if args.output is not None:
        out = {
            "device": torch.cuda.get_device_name(device),
            "total_gb": total_gb,
            "safety_frac": args.safety_frac,
            "amp": args.amp,
            "results": results,
            "recommended_max_batch": recommendations,
        }
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2))
        print(f"\nwritten to {out_path}")


if __name__ == "__main__":
    main()
