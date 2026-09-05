import argparse
import json
import os
import sys
from pathlib import Path

_here = os.path.dirname(os.path.abspath(__file__))
_assignment_root = os.path.dirname(_here)
sys.path.insert(0, _assignment_root)
sys.path.insert(0, os.path.join(_assignment_root, "src"))

from utility.config import flatten_training_config
from utility.profile import profile_model


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return flatten_training_config(json.load(f))


def _format(n):
    magnitude = float(n)
    for unit in ("", "K", "M", "G", "T"):
        if abs(magnitude) < 1000:
            return f"{magnitude:.3f}{unit}"
        magnitude /= 1000
    return f"{magnitude:.3f}P"


def parse_args():
    p = argparse.ArgumentParser(description="Per-component MAC/FLOP breakdown for a ViT.")
    p.add_argument("--config", default=str(Path(_assignment_root) /"configs"/"ablation.json"))
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--fused", action="store_true", help="Use ViTFused instead of ViT", default=True)
    p.add_argument("--num-classes", type=int, default=100)
    p.add_argument("--per-block", action="store_true", help="Also print per-block breakdown", default=True)
    return p.parse_args()


def build_model(flat, num_classes, use_fused):
    if use_fused:
        from src.vit_fused import ViTFused
        model_cls = ViTFused
    else:
        from src.vit import ViT
        model_cls = ViT
    return model_cls(
        img_size=flat["image_size"],
        patch_size=flat["patch_size"],
        embed_dim=flat["embed_dim"],
        num_layers=flat["num_layers"],
        num_heads=flat["num_heads"],
        mlp_ratio=flat["mlp_ratio"],
        num_classes=num_classes,
    )


def main():
    args = parse_args()
    flat = load_config(args.config)

    model = build_model(flat, args.num_classes, args.fused)
    profile = profile_model(model, batch_size=args.batch_size)

    total_macs = profile["macs"]
    total_flops = profile["flops"]

    breakdown = {
        "Tokeniser": {"macs": profile["per_module"]["tokeniser"]["macs"],
                      "flops": profile["per_module"]["tokeniser"]["flops"]},
        "Attention (sum)": {"macs": 0, "flops": 0},
        "MLP (sum)": {"macs": 0, "flops": 0},
        "LayerNorm (sum)": {"macs": 0, "flops": 0},
        "Classification Head": {"macs": profile["per_module"]["head"]["macs"],
                                "flops": profile["per_module"]["head"]["flops"]},
    }

    for block in profile["per_module"]["encoder"]["blocks"]:
        comps = block["components"]
        breakdown["Attention (sum)"]["macs"] += comps["attn"]["macs"]
        breakdown["Attention (sum)"]["flops"] += comps["attn"]["flops"]
        breakdown["MLP (sum)"]["macs"] += comps["mlp"]["macs"]
        breakdown["MLP (sum)"]["flops"] += comps["mlp"]["flops"]
        breakdown["LayerNorm (sum)"]["macs"] += comps["ln1"]["macs"] + comps["ln2"]["macs"]
        breakdown["LayerNorm (sum)"]["flops"] += comps["ln1"]["flops"] + comps["ln2"]["flops"]

    breakdown["LayerNorm (sum)"]["macs"] += profile["per_module"]["encoder"]["final_norm"]["macs"]
    breakdown["LayerNorm (sum)"]["flops"] += profile["per_module"]["encoder"]["final_norm"]["flops"]

    print("=" * 88)
    print(f"Model: embed={flat['embed_dim']} layers={flat['num_layers']} heads={flat['num_heads']} "
          f"mlp_ratio={flat['mlp_ratio']} patch={flat['patch_size']} img={flat['image_size']}")
    print(f"Batch size:  {args.batch_size}   Sequence length (with CLS): {profile['sequence_length']}")
    print(f"Parameters:  {profile['parameters']:,} ({_format(profile['parameters'])})")
    print(f"Total MACs:  {total_macs:,} ({_format(total_macs)})")
    print(f"Total FLOPs: {total_flops:,} ({_format(total_flops)})")
    print("=" * 88)
    print()

    header = f"{'Component':<24s} {'MACs':>14s} {'FLOPs':>14s} {'MAC %':>10s} {'FLOP %':>10s}"
    print(header)
    print("-" * len(header))
    for name, data in breakdown.items():
        mac_pct = 100.0 * data["macs"] / total_macs if total_macs > 0 else 0.0
        flop_pct = 100.0 * data["flops"] / total_flops if total_flops > 0 else 0.0
        print(
            f"{name:<24s} {_format(data['macs']):>14s} {_format(data['flops']):>14s} "
            f"{mac_pct:>9.2f}% {flop_pct:>9.2f}%"
        )

    print("-" * len(header))
    print(
        f"{'TOTAL':<24s} {_format(total_macs):>14s} {_format(total_flops):>14s} "
        f"{100.00:>9.2f}% {100.00:>9.2f}%"
    )

    if args.per_block:
        print()
        print("Per-block breakdown (each block = ln1 + attention + ln2 + mlp + residuals):")
        print()
        sub_header = f"{'Block':<10s} {'ln1 MACs':>12s} {'attn MACs':>14s} {'ln2 MACs':>12s} {'mlp MACs':>14s}"
        print(sub_header)
        print("-" * len(sub_header))
        for idx, block in enumerate(profile["per_module"]["encoder"]["blocks"]):
            comps = block["components"]
            print(
                f"block[{idx}]  {_format(comps['ln1']['macs']):>12s} "
                f"{_format(comps['attn']['macs']):>14s} "
                f"{_format(comps['ln2']['macs']):>12s} "
                f"{_format(comps['mlp']['macs']):>14s}"
            )


if __name__ == "__main__":
    main()
