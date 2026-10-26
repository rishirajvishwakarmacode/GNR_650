"""
BYOL batch-size benchmark: real GPU memory and throughput of the actual BYOL training
step (asymmetric two-view loader, online + EMA target networks, LARS, AMP, target
update) for a sweep of batch sizes. OOM-safe; stops a sweep at the first OOM.

    python scripts/byol_batch_ablation.py --data-root /path/to/dataset/unlabelled_data
    python scripts/byol_batch_ablation.py --data-root ... --batch-sizes 256 384 512 768 1024 \
        --output results/byol_batch/bench.json
    python scripts/byol_batch_ablation.py --synthetic        # GPU-only, no data loading

BYOL accuracy is largely insensitive to batch size (no negatives), so the useful choice
is the batch that maximises images/s within memory. The LR is rescaled per batch exactly
as train_byol.py does (base_lr x batch/256). nvidia-smi memory is device-wide: run on an
idle GPU.
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch
from torch.amp import GradScaler, autocast

REPO_ROOT = Path(__file__).resolve().parent.parent
for p in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from data.stats import load_or_compute_stats
from models.byol import target_tau
from res34 import NUM_UNLABELLED, SmiPoller, fmt, next_batch, smi_device_id
from train_byol import build_byol_dataloader, build_model_from_config, effective_lr
from utility.optim import build_optimizer
from utility.workers import cap_workers


def synthetic_batches(batch, image_size, device):
    while True:
        yield (torch.randn(batch, 3, image_size, image_size, device=device),
               torch.randn(batch, 3, image_size, image_size, device=device))


def measure(base_config, batch, args, mean, std, device, poller):
    cuda = device.type == "cuda"
    cfg = dict(base_config, batch_size=batch, num_workers=args.num_workers,
               prefetch_factor=args.prefetch_factor, data_root=args.data_root)
    loader = it = model = optimizer = scaler = None
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    try:
        model = build_model_from_config(cfg).to(device).train()
        optimizer = build_optimizer(
            model, name=cfg["optimizer"], lr=effective_lr(cfg),
            weight_decay=cfg["weight_decay"], momentum=cfg["momentum"],
            eta=cfg["lars_eta"])
        scaler = GradScaler("cuda", enabled=args.amp and cuda)
        if args.synthetic:
            it = synthetic_batches(batch, cfg["image_size"], device)
        else:
            loader = build_byol_dataloader(cfg, mean, std)
            it = iter(loader)

        data_wait = compute = 0.0
        loss = None
        for i in range(args.warmup_steps + args.steps):
            if i == args.warmup_steps:
                poller.start()
            t0 = time.perf_counter()
            if args.synthetic:
                view1, view2 = next(it)
            else:
                (view1, view2), it = next_batch(it, loader)
            t1 = time.perf_counter()
            view1 = view1.to(device, non_blocking=True)
            view2 = view2.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=args.amp and cuda):
                loss = model(view1, view2)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            model.update_target(target_tau(i, 1000, cfg["base_target_ema"]))
            if cuda:
                torch.cuda.synchronize(device)
            t2 = time.perf_counter()
            if i >= args.warmup_steps:
                data_wait += t1 - t0
                compute += t2 - t1
        util_avg, util_max, smi_mem = poller.stop()

        step_s = (data_wait + compute) / args.steps
        return {
            "status": "OK",
            "lr": effective_lr(cfg),
            "alloc_gb": torch.cuda.max_memory_allocated(device) / 1024 ** 3 if cuda else None,
            "reserved_gb": torch.cuda.max_memory_reserved(device) / 1024 ** 3 if cuda else None,
            "smi_gb": smi_mem / 1024 if smi_mem is not None else None,
            "ms_per_step": 1000 * step_s,
            "images_per_s": batch / step_s,
            "data_wait_pct": 100 * data_wait / (data_wait + compute),
            "epoch_s": (NUM_UNLABELLED // batch) * step_s,
            "util_avg": util_avg,
            "loss": float(loss.item()),
        }
    except RuntimeError as exc:
        poller.stop()
        if "out of memory" in str(exc).lower():
            return {"status": "OOM", "lr": effective_lr(cfg)}
        raise
    finally:
        del it, loader, model, optimizer, scaler
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()


def recommend(rows, budget_gb, min_batch):
    fitting = [r for r in rows if r["status"] == "OK"
               and (r["reserved_gb"] is None or r["reserved_gb"] <= budget_gb)]
    if not fitting:
        return None, None, None
    largest = max(fitting, key=lambda r: r["batch"])
    fastest = max(fitting, key=lambda r: r["images_per_s"])
    candidates = [r for r in fitting if r["batch"] >= min_batch
                  and r["images_per_s"] >= 0.95 * fastest["images_per_s"]]
    pick = min(candidates, key=lambda r: r["batch"]) if candidates else fastest
    return largest, fastest, pick


def main():
    parser = argparse.ArgumentParser(description="BYOL batch-size benchmark.")
    parser.add_argument("--config", default="configs/byol_r18_128_256_100ep.json")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--batch-sizes", type=int, nargs="+",
                        default=[128, 256, 384, 512, 768, 1024])
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--safety-frac", type=float, default=0.9)
    parser.add_argument("--min-batch", type=int, default=256)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if not args.synthetic and args.data_root is None:
        parser.error("--data-root is required unless --synthetic is given")
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available. Run on the GPU box (or --device cpu --synthetic for a dry run).")
        sys.exit(1)

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = REPO_ROOT / config_path
    base_config = json.loads(config_path.read_text())

    if args.device == "cuda":
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        total_gb = torch.cuda.get_device_properties(device).total_memory / 1024 ** 3
        name = torch.cuda.get_device_name(device)
    else:
        device = torch.device("cpu")
        total_gb, name = float("inf"), "cpu"
    budget_gb = args.safety_frac * total_gb
    poller = SmiPoller(smi_device_id(args.gpu)) if args.device == "cuda" else SmiPoller("none")

    if args.synthetic:
        mean, std = [0.5] * 3, [0.25] * 3
    else:
        mean, std = load_or_compute_stats(
            args.data_root, image_size=base_config["image_size"],
            cache_path=str(REPO_ROOT / "data" / "norm_stats.json"))

    print(f"Device: {name} | total {total_gb:.1f} GB | budget {budget_gb:.1f} GB "
          f"({args.safety_frac:.0%}) | amp {args.amp}")
    print(f"BYOL {base_config['encoder']} stem {base_config.get('stem', 'cifar')} "
          f"@{base_config['image_size']}px | "
          f"{'synthetic data' if args.synthetic else 'real data, workers ' + str(cap_workers(args.num_workers))}"
          f" | {args.warmup_steps} warmup + {args.steps} timed steps\n")
    print(f"{'batch':>6}{'lr':>7}{'status':>8}{'alloc':>8}{'resv':>8}{'smi':>8}"
          f"{'ms/step':>9}{'img/s':>8}{'data%':>7}{'util%':>7}{'epoch':>8}")

    rows = []
    for batch in sorted(args.batch_sizes):
        res = measure(base_config, batch, args, mean, std, device, poller)
        rows.append({"batch": batch, **res})
        if res["status"] == "OK":
            print(f"{batch:>6}{res['lr']:>7.2f}{'OK':>8}{fmt(res['alloc_gb'], '.1f'):>8}"
                  f"{fmt(res['reserved_gb'], '.1f'):>8}{fmt(res['smi_gb'], '.1f'):>8}"
                  f"{res['ms_per_step']:>9.0f}{res['images_per_s']:>8.0f}"
                  f"{res['data_wait_pct']:>7.0f}{fmt(res['util_avg'], '.0f'):>7}"
                  f"{res['epoch_s']:>7.0f}s")
        else:
            print(f"{batch:>6}{res['lr']:>7.2f}{'OOM':>8}")
            break

    largest, fastest, pick = recommend(rows, budget_gb, args.min_batch)
    print("\n================ summary ================")
    if pick is None:
        print("no batch fit the memory budget; lower --batch-sizes")
    else:
        print(f"largest batch within budget : {largest['batch']} "
              f"({fmt(largest['reserved_gb'], '.1f')} GB, {largest['images_per_s']:.0f} img/s)")
        print(f"fastest batch within budget : {fastest['batch']} "
              f"({fastest['images_per_s']:.0f} img/s, {fastest['epoch_s']:.0f} s/epoch)")
        print(f"recommended                 : {pick['batch']} -> set \"batch_size\": {pick['batch']} "
              f"(effective lr {pick['lr']:.2f})")
        print("  rule: smallest batch >= --min-batch within 5% of the fastest throughput "
              "(BYOL accuracy is ~flat in batch size; more steps per epoch at equal speed).")
        print("  data% > 20 means the CPU loader limits throughput; bigger batches won't help.")

    if args.output is not None:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "device": name, "total_gb": total_gb, "budget_gb": budget_gb,
            "config": str(config_path), "synthetic": args.synthetic, "rows": rows,
            "recommended_batch": pick["batch"] if pick else None}, indent=2))
        print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
