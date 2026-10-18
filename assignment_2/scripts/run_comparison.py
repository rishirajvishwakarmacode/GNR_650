import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.simclr import build_encoder
from models.model_stats import count_parameters, format_count

PYTHON = sys.executable


def run(cmd):
    print(">>", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))


def measure_model(encoder_name, image_size, device, batch_size=64,
                  iters=10, warmup=3):
    model = build_encoder(encoder_name).to(device).eval()
    total, _ = count_parameters(model)

    fwd_ips = None
    peak_mib = None
    x = torch.randn(batch_size, 3, image_size, image_size, device=device)
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        for _ in range(iters):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
    fwd_ips = (batch_size * iters) / elapsed
    if device.type == "cuda":
        peak_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    del model, x
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return total, fwd_ips, peak_mib


def main():
    parser = argparse.ArgumentParser(description="SimCLR A-vs-B comparison.")
    parser.add_argument("--data-root-unlabelled", required=True)
    parser.add_argument("--data-root-labelled", required=True)
    parser.add_argument("--configs", nargs="+",
                        default=["configs/simclr_a_128.json",
                                 "configs/simclr_b_160.json"])
    parser.add_argument("--ssl-epochs", type=int, default=None)
    parser.add_argument("--probe-epochs", type=int, default=100)
    parser.add_argument("--baseline-epochs", type=int, default=100)
    parser.add_argument("--baseline-encoder", default="resnet18")
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--no-perf", action="store_true")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--output", default="checkpoints/comparison.json")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    rows = []

    for config_path in args.configs:
        config = json.loads(Path(config_path).read_text())
        exp = config["experiment"]
        image_size = config["image_size"]
        encoder_name = config["encoder"]
        out_dir = Path(config["output_dir"])
        ckpt = out_dir / "encoder_final.pt"

        if args.force_train or not ckpt.exists():
            cmd = [PYTHON, "train_simclr.py", "--config", config_path,
                   "--data-root", args.data_root_unlabelled,
                   "--num-workers", str(args.num_workers)]
            if args.ssl_epochs is not None:
                cmd += ["--epochs", str(args.ssl_epochs)]
            run(cmd)

        probe_out = out_dir / "probe_result.json"
        run([PYTHON, "eval/linear_probe.py", "--checkpoint", str(ckpt),
             "--data-root", args.data_root_labelled,
             "--epochs", str(args.probe_epochs),
             "--num-workers", str(args.num_workers),
             "--output", str(probe_out)])
        probe = json.loads(probe_out.read_text())

        if args.no_perf:
            params, fwd_ips, peak_mib = count_parameters(
                build_encoder(encoder_name))[0], None, None
        else:
            params, fwd_ips, peak_mib = measure_model(
                encoder_name, image_size, device)

        rows.append({
            "experiment": exp,
            "type": "simclr+probe",
            "image_size": image_size,
            "params": params,
            "val_acc": probe["best_val_acc"],
            "train_acc": probe["final_train_acc"],
            "fwd_img_s": fwd_ips,
            "peak_mib": peak_mib,
        })

    if not args.skip_baseline:
        sizes = sorted({json.loads(Path(c).read_text())["image_size"]
                        for c in args.configs})
        for image_size in sizes:
            base_dir = Path(
                f"checkpoints/baseline_{args.baseline_encoder}_{image_size}")
            base_out = base_dir / "result.json"
            run([PYTHON, "eval/baseline_supervised.py",
                 "--data-root", args.data_root_labelled,
                 "--encoder", args.baseline_encoder,
                 "--image-size", str(image_size),
                 "--epochs", str(args.baseline_epochs),
                 "--num-workers", str(args.num_workers),
                 "--output", str(base_out)])
            base = json.loads(base_out.read_text())
            if args.no_perf:
                params = count_parameters(
                    build_encoder(args.baseline_encoder))[0]
                fwd_ips = peak_mib = None
            else:
                params, fwd_ips, peak_mib = measure_model(
                    args.baseline_encoder, image_size, device)
            rows.append({
                "experiment": base["experiment"],
                "type": "supervised",
                "image_size": image_size,
                "params": params,
                "val_acc": base["best_val_acc"],
                "train_acc": None,
                "fwd_img_s": fwd_ips,
                "peak_mib": peak_mib,
            })

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(rows, indent=2))

    header = (f"{'experiment':<20}{'type':<16}{'res':>6}{'params':>10}"
              f"{'val_acc':>9}{'train_acc':>11}{'fwd_img/s':>12}{'peak_MiB':>10}")
    print("\n" + header)
    print("-" * len(header))
    for r in rows:
        train_acc = f"{r['train_acc']:.4f}" if r["train_acc"] is not None else "-"
        fwd = f"{r['fwd_img_s']:.1f}" if r["fwd_img_s"] is not None else "-"
        peak = f"{r['peak_mib']:.0f}" if r["peak_mib"] is not None else "-"
        print(f"{r['experiment']:<20}{r['type']:<16}{r['image_size']:>6}"
              f"{format_count(r['params']):>10}{r['val_acc']:>9.4f}"
              f"{train_acc:>11}{fwd:>12}{peak:>10}")

    best = max((r for r in rows if r["type"] == "simclr+probe"),
               key=lambda r: r["val_acc"], default=None)
    if best is not None:
        print(f"\nbest SSL variant: {best['experiment']} "
              f"(val_acc {best['val_acc']:.4f})")


if __name__ == "__main__":
    main()
