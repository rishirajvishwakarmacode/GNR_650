import argparse
import copy
import json
import os
import sys
from pathlib import Path

_here = os.path.dirname(os.path.abspath(__file__))
_assignment_root = os.path.dirname(_here)
sys.path.insert(0, _assignment_root)
sys.path.insert(0, os.path.join(_assignment_root, "src"))

import numpy as np

from cuda_ops.matmul import to_host, to_device
from utility.checkpoint import load_checkpoint, save_checkpoint
from utility.config import flatten_training_config
from utility.optimizer import Adam, collect_modules


def _num_classes_from_config(raw_config):
    ds = raw_config.get("dataset", {})
    if "class_names" in ds:
        return len(ds["class_names"])
    if "num_classes" in ds:
        return int(ds["num_classes"])
    return 100


def load_source(config_path, checkpoint_path):
    from src.vit_fused import ViTFused

    with open(config_path, "r", encoding="utf-8") as f:
        raw_config = json.load(f)
    flat = flatten_training_config(raw_config)

    num_classes = _num_classes_from_config(raw_config)
    model = ViTFused(
        img_size=flat["image_size"],
        patch_size=flat["patch_size"],
        embed_dim=flat["embed_dim"],
        num_layers=flat["num_layers"],
        num_heads=flat["num_heads"],
        mlp_ratio=flat["mlp_ratio"],
        num_classes=num_classes,
        seed=flat.get("seed", 0),
    )
    optimizer = Adam(collect_modules(model), lr=0.0)
    load_checkpoint(checkpoint_path, model, optimizer)
    return model, raw_config, flat, num_classes


def compute_saliency(W1_host, W2_host):
    W1_norms = np.linalg.norm(W1_host, axis=0)
    W2_norms = np.linalg.norm(W2_host, axis=1)
    return W1_norms * W2_norms


def select_keep_indices(saliency, keep_ratio):
    hidden = saliency.shape[0]
    k = max(1, int(round(hidden * keep_ratio)))
    top_k = np.argpartition(saliency, hidden - k)[-k:]
    top_k.sort()
    return top_k


def prune_and_save(source_model, source_config, source_flat, num_classes, keep_ratio, output_dir):
    from src.vit_fused import ViTFused

    orig_hidden = source_model.encoder.blocks[0].mlp.hidden_dim
    embed_dim = source_model.encoder.blocks[0].mlp.embed_dim
    new_hidden = max(1, int(round(orig_hidden * keep_ratio)))
    new_mlp_ratio = new_hidden / embed_dim

    pruned = ViTFused(
        img_size=source_flat["image_size"],
        patch_size=source_flat["patch_size"],
        embed_dim=embed_dim,
        num_layers=source_flat["num_layers"],
        num_heads=source_flat["num_heads"],
        mlp_ratio=new_mlp_ratio,
        num_classes=num_classes,
        seed=source_flat.get("seed", 0),
    )

    for block in pruned.encoder.blocks:
        if block.mlp.hidden_dim != new_hidden:
            block.mlp.hidden_dim = new_hidden

    for attr in ("W_proj", "b_proj", "cls_token", "pos_embed"):
        setattr(pruned.tokeniser, attr, getattr(source_model.tokeniser, attr))

    for src_block, dst_block in zip(source_model.encoder.blocks, pruned.encoder.blocks):
        for attr in ("W_qkv", "b_qkv", "W_o", "b_o"):
            setattr(dst_block.attn, attr, getattr(src_block.attn, attr))
        for ln_name in ("ln1", "ln2"):
            src_ln = getattr(src_block, ln_name)
            dst_ln = getattr(dst_block, ln_name)
            dst_ln.gamma = src_ln.gamma
            dst_ln.beta = src_ln.beta

        W1_host = np.asarray(to_host(src_block.mlp.W1), dtype=np.float32)
        W2_host = np.asarray(to_host(src_block.mlp.W2), dtype=np.float32)
        b1_host = np.asarray(to_host(src_block.mlp.b1), dtype=np.float32)
        b2_host = np.asarray(to_host(src_block.mlp.b2), dtype=np.float32)

        saliency = compute_saliency(W1_host, W2_host)
        keep_idx = select_keep_indices(saliency, keep_ratio)

        dst_block.mlp.W1 = to_device(np.ascontiguousarray(W1_host[:, keep_idx]))
        dst_block.mlp.b1 = to_device(np.ascontiguousarray(b1_host[keep_idx]))
        dst_block.mlp.W2 = to_device(np.ascontiguousarray(W2_host[keep_idx, :]))
        dst_block.mlp.b2 = to_device(np.ascontiguousarray(b2_host))

    pruned.encoder.final_norm.gamma = source_model.encoder.final_norm.gamma
    pruned.encoder.final_norm.beta = source_model.encoder.final_norm.beta

    pruned.head.W = source_model.head.W
    pruned.head.b = source_model.head.b

    ratio_pct = int(round(keep_ratio * 100))
    variant_dir = Path(output_dir) / f"keep_{ratio_pct:03d}"
    variant_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = variant_dir / "pruned.npz"
    fresh_optimizer = Adam(collect_modules(pruned), lr=0.0)
    save_checkpoint(str(checkpoint_path), pruned, fresh_optimizer, epoch=0, step=0, best_acc=None)

    pruned_config = copy.deepcopy(source_config)
    pruned_config.setdefault("model", {})["mlp_ratio"] = new_mlp_ratio
    pruned_config.setdefault("experiment", {})["name"] = f"pruned_keep_{ratio_pct}"
    pruned_config.setdefault("checkpoint", {})["directory"] = str(variant_dir.resolve())
    config_path = variant_dir / "config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(pruned_config, f, indent=2)

    report = {
        "keep_ratio": keep_ratio,
        "original_hidden_dim": orig_hidden,
        "new_hidden_dim": new_hidden,
        "new_mlp_ratio": new_mlp_ratio,
        "checkpoint_path": str(checkpoint_path.resolve()),
        "config_path": str(config_path.resolve()),
        "checkpoint_size_bytes": checkpoint_path.stat().st_size,
    }
    with open(variant_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"[prune] keep_ratio={keep_ratio}  orig_hidden={orig_hidden}  new_hidden={new_hidden}  "
        f"-> {variant_dir}"
    )
    return report


def parse_args():
    p = argparse.ArgumentParser(description="Structural MLP pruning for a fused ViT.")
    p.add_argument("--config", required=True, help="Path to training config.json")
    p.add_argument("--checkpoint", required=True, help="Path to trained checkpoint .npz")
    p.add_argument(
        "--output-dir",
        default=str(Path(_assignment_root) / "checkpoints" / "pruned"),
        help="Directory where pruned variants are written",
    )
    p.add_argument("--keep-ratios", nargs="+", type=float, default=[0.75, 0.5, 0.25])
    return p.parse_args()


def main():
    args = parse_args()

    print(f"[prune] source config:     {args.config}")
    print(f"[prune] source checkpoint: {args.checkpoint}")
    print(f"[prune] output directory:  {args.output_dir}")
    print(f"[prune] keep ratios:       {args.keep_ratios}")
    print()

    source_model, source_config, source_flat, num_classes = load_source(args.config, args.checkpoint)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    reports = []
    for keep_ratio in args.keep_ratios:
        reports.append(
            prune_and_save(source_model, source_config, source_flat, num_classes, keep_ratio, output_dir)
        )

    summary_path = output_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "source_config": str(Path(args.config).resolve()),
                "source_checkpoint": str(Path(args.checkpoint).resolve()),
                "variants": reports,
            },
            f,
            indent=2,
        )

    print()
    print(f"[prune] wrote summary: {summary_path}")
    print("[prune] next step: evaluate each variant with test_fused.py using its own config + checkpoint.")


if __name__ == "__main__":
    main()
