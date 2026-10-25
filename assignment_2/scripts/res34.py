"""
Real-data GPU benchmark for ResNet-34 SimCLR training under different stems.

Uses the current training code end to end: real images from unlabelled_data through
build_simclr_dataloader (decode + from-scratch augs + workers), the SimCLR model,
NT-Xent, LARS and AMP, exactly as train_simclr.py does. Stems are swapped on the built
encoder (models/resnet.py is not modified):

    cifar     3x3/s1, no pool          (current code)
    half      3x3/s1 + 3x3/s2 maxpool  (2x downsample)
    imagenet  7x7/s2 + 3x3/s2 maxpool  (4x downsample, SimCLRv2 default for >32px)

    python scripts/res34.py --data-root /path/to/dataset/unlabelled_data
    python scripts/res34.py --data-root ... --stems imagenet --resolutions 192 224 \
        --batch-sizes 256 384 512 768 --output results/res34_bench.json

Notes: nvidia-smi memory is device-wide, so run on an idle GPU. This measures one GPU;
per-GPU memory is what a 2-GPU DDP run needs (epoch time there is roughly /1.7-1.9).
"""

import argparse
import gc
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.simclr_dataset import build_simclr_dataloader
from data.stats import load_or_compute_stats
from losses.nt_xent import NTXentLoss
from models.simclr import build_simclr_model
from utility.optim import build_optimizer
from utility.workers import cap_workers

NUM_UNLABELLED = 25000


def make_stem(kind, channels=64):
    if kind == "cifar":
        return None
    if kind == "half":
        conv = nn.Conv2d(3, channels, kernel_size=3, stride=1, padding=1, bias=False)
    elif kind == "imagenet":
        conv = nn.Conv2d(3, channels, kernel_size=7, stride=2, padding=3, bias=False)
    else:
        raise ValueError(f"unknown stem '{kind}'")
    bn = nn.BatchNorm2d(channels)
    nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")
    nn.init.constant_(bn.weight, 1.0)
    nn.init.constant_(bn.bias, 0.0)
    return nn.Sequential(conv, bn, nn.ReLU(inplace=True),
                         nn.MaxPool2d(kernel_size=3, stride=2, padding=1))


def build_model(stem):
    model = build_simclr_model(
        encoder_name="resnet34", proj_hidden_dim=512, proj_out_dim=128,
        zero_init_residual=True)
    new_stem = make_stem(stem)
    if new_stem is not None:
        model.encoder.stem = new_stem
    return model


@torch.no_grad()
def count_macs(encoder, image_size, device):
    macs = [0]

    def conv_hook(module, inputs, output):
        k = module.kernel_size[0] * module.kernel_size[1]
        per_out = (module.in_channels // module.groups) * k
        macs[0] += output.numel() // output.shape[0] * per_out

    def linear_hook(module, inputs, output):
        macs[0] += module.in_features * module.out_features

    handles = []
    for m in encoder.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))
    was_training = encoder.training
    encoder.eval()
    encoder(torch.zeros(1, 3, image_size, image_size, device=device))
    encoder.train(was_training)
    for h in handles:
        h.remove()
    return macs[0]


def smi_device_id(gpu):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        ids = [v.strip() for v in visible.split(",") if v.strip()]
        if gpu < len(ids):
            return ids[gpu]
    return str(gpu)


class SmiPoller:
    def __init__(self, device_id, interval=0.5):
        self.device_id = device_id
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._thread = None
        self.available = self._query() is not None

    def _query(self):
        try:
            out = subprocess.run(
                ["nvidia-smi", f"--id={self.device_id}",
                 "--query-gpu=utilization.gpu,memory.used",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5)
            util, mem = out.stdout.strip().splitlines()[0].split(",")
            return float(util), float(mem)
        except Exception:
            return None

    def _run(self):
        while not self._stop.is_set():
            s = self._query()
            if s is not None:
                self.samples.append(s)
            self._stop.wait(self.interval)

    def start(self):
        self.samples = []
        if not self.available:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
            self._thread = None
        if not self.samples:
            return None, None, None
        utils = [u for u, _ in self.samples]
        mems = [m for _, m in self.samples]
        return sum(utils) / len(utils), max(utils), max(mems)


def next_batch(it, loader):
    try:
        return next(it), it
    except StopIteration:
        it = iter(loader)
        return next(it), it


def measure(stem, image_size, batch, args, mean, std, device, poller):
    loader = it = model = optimizer = scaler = None
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    try:
        loader = build_simclr_dataloader(
            root=args.data_root, image_size=image_size, batch_size=batch,
            num_workers=args.num_workers, mean=mean, std=std,
            crop_scale=(0.08, 1.0), jitter_strength=1.0,
            persistent_workers=False, prefetch_factor=args.prefetch_factor)
        model = build_model(stem).to(device)
        optimizer = build_optimizer(
            model, name="lars", lr=1.2, weight_decay=1e-6, momentum=0.9, eta=0.001)
        scaler = GradScaler("cuda", enabled=args.amp)
        criterion = NTXentLoss(temperature=args.temperature)
        model.train()

        it = iter(loader)
        data_wait = compute = 0.0
        total = args.warmup_steps + args.steps
        for i in range(total):
            if i == args.warmup_steps:
                poller.start()
            t0 = time.perf_counter()
            (view1, view2), it = next_batch(it, loader)
            t1 = time.perf_counter()
            images = torch.cat([view1, view2], dim=0).to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=args.amp):
                _, projections = model(images)
                loss = criterion(projections[:batch], projections[batch:])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            torch.cuda.synchronize(device)
            t2 = time.perf_counter()
            if i >= args.warmup_steps:
                data_wait += t1 - t0
                compute += t2 - t1
        util_avg, util_max, smi_mem = poller.stop()

        step_s = (data_wait + compute) / args.steps
        return {
            "status": "OK",
            "alloc_gb": torch.cuda.max_memory_allocated(device) / 1024 ** 3,
            "reserved_gb": torch.cuda.max_memory_reserved(device) / 1024 ** 3,
            "smi_gb": smi_mem / 1024 if smi_mem is not None else None,
            "ms_per_step": 1000 * step_s,
            "images_per_s": batch / step_s,
            "data_wait_pct": 100 * data_wait / (data_wait + compute),
            "epoch_s": (NUM_UNLABELLED // batch) * step_s,
            "util_avg": util_avg,
            "util_max": util_max,
            "loss": float(loss.item()),
        }
    except RuntimeError as exc:
        poller.stop()
        if "out of memory" in str(exc).lower():
            return {"status": "OOM"}
        raise
    finally:
        del it, loader, model, optimizer, scaler
        gc.collect()
        torch.cuda.empty_cache()


def fmt(v, spec):
    return "-" if v is None else format(v, spec)


def main():
    parser = argparse.ArgumentParser(description="Real-data ResNet-34 GPU benchmark.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--stems", nargs="+", default=["cifar", "half", "imagenet"],
                        choices=["cifar", "half", "imagenet"])
    parser.add_argument("--resolutions", type=int, nargs="+", default=[128, 160, 192, 224])
    parser.add_argument("--batch-sizes", type=int, nargs="+",
                        default=[128, 256, 384, 512, 768])
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--prefetch-factor", type=int, default=6)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--safety-frac", type=float, default=0.9)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("This benchmark requires CUDA; no GPU available. Run it on the GPU box.")
        sys.exit(1)
    if Path(args.data_root).name != "unlabelled_data":
        print(f"warning: --data-root '{args.data_root}' is not 'unlabelled_data'; "
              f"the image count and epoch projection assume the 25k unlabelled set.")

    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    total_gb = torch.cuda.get_device_properties(device).total_memory / 1024 ** 3
    budget_gb = args.safety_frac * total_gb
    poller = SmiPoller(smi_device_id(args.gpu))

    mean, std = load_or_compute_stats(
        args.data_root, image_size=128,
        cache_path=str(REPO_ROOT / "data" / "norm_stats.json"))

    print(f"Device: {torch.cuda.get_device_name(device)} | total {total_gb:.1f} GB | "
          f"amp {args.amp} | nvidia-smi {'on' if poller.available else 'unavailable'}")
    print(f"Budget: {args.safety_frac:.0%} of total = {budget_gb:.1f} GB (torch reserved)")
    print(f"Real data: {args.data_root} | workers {cap_workers(args.num_workers)} | "
          f"steps {args.warmup_steps} warmup + {args.steps} timed\n")

    header = (f"{'batch':>6}{'status':>8}{'alloc':>8}{'resv':>8}{'smi':>8}"
              f"{'ms/step':>9}{'img/s':>8}{'data%':>7}{'util%':>7}{'epoch':>8}")
    results = []
    summary = []
    for stem in args.stems:
        for image_size in args.resolutions:
            probe = build_model(stem).to(device)
            macs = count_macs(probe.encoder, image_size, device)
            final_map = probe.encoder.stage_output_shapes(input_hw=(image_size, image_size))
            stage4 = dict(final_map)["stage4"]
            del probe
            torch.cuda.empty_cache()

            print(f"=== resnet34 | stem {stem} | {image_size}px | stage4 map "
                  f"{stage4[2]}x{stage4[3]} | {macs / 1e9:.2f} GMACs/img (encoder) ===")
            print(header)
            best = None
            for batch in sorted(args.batch_sizes):
                res = measure(stem, image_size, batch, args, mean, std, device, poller)
                row = {"stem": stem, "image_size": image_size, "batch": batch,
                       "gmacs_per_image": macs / 1e9,
                       "stage4_hw": [stage4[2], stage4[3]], **res}
                results.append(row)
                if res["status"] == "OK":
                    print(f"{batch:>6}{'OK':>8}{fmt(res['alloc_gb'], '.1f'):>8}"
                          f"{fmt(res['reserved_gb'], '.1f'):>8}{fmt(res['smi_gb'], '.1f'):>8}"
                          f"{fmt(res['ms_per_step'], '.0f'):>9}"
                          f"{fmt(res['images_per_s'], '.0f'):>8}"
                          f"{fmt(res['data_wait_pct'], '.0f'):>7}"
                          f"{fmt(res['util_avg'], '.0f'):>7}"
                          f"{fmt(res['epoch_s'], '.0f') + 's':>8}")
                    if res["reserved_gb"] <= budget_gb:
                        best = row
                else:
                    print(f"{batch:>6}{'OOM':>8}")
                    break
            summary.append({"stem": stem, "image_size": image_size,
                            "best_batch": best["batch"] if best else None,
                            "epoch_s": best["epoch_s"] if best else None,
                            "gmacs_per_image": macs / 1e9})
            print()

    print("================ summary (largest batch within budget) ================")
    print(f"{'stem':<10}{'res':>6}{'GMACs':>8}{'best batch':>12}{'epoch time':>12}")
    for s in summary:
        epoch = "-" if s["epoch_s"] is None else f"{s['epoch_s']:.0f}s"
        print(f"{s['stem']:<10}{s['image_size']:>6}{s['gmacs_per_image']:>8.2f}"
              f"{str(s['best_batch'] or '-'):>12}{epoch:>12}")
    print("\ndata% high (>20) means the CPU dataloader is the bottleneck, not the GPU.")
    print("Epoch time is for 1 GPU; a 2-GPU DDP run is roughly /1.7-1.9.")

    if args.output is not None:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({
            "device": torch.cuda.get_device_name(device),
            "total_gb": total_gb, "safety_frac": args.safety_frac, "amp": args.amp,
            "num_workers": args.num_workers, "steps": args.steps,
            "results": results, "summary": summary}, indent=2))
        print(f"\nwritten to {out_path}")


if __name__ == "__main__":
    main()
