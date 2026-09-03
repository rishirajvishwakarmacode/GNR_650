import argparse
import json
import os
import sys
import time
from pathlib import Path

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.join(_here, "src"))

import numpy as np
from huggingface_hub import hf_hub_download

from src.vit import ViT
from utility.checkpoint import load_checkpoint
from utility.config import flatten_training_config
from utility.dataloader import ImageFolderDataset, DataLoader
from utility.metrics import accuracy_count
from utility.optimizer import Adam, collect_modules
from utility.profile import profile_model, format_profile

def load_weights_hf(model, repo_id = "RishirajVishwakarma/GNR_650_assignment_1_model_1", filename="best_384_6.npz", token=None):
    print(f"[load_weights_hf] downloading {filename} from {repo_id} \n")
    local_path = hf_hub_download(repo_id=repo_id, filename=filename, token=token) if token else hf_hub_download(repo_id=repo_id, filename=filename)
    print(f"[load_weights_hf] loading checkpoint {local_path} \n")
    optimizer = Adam(collect_modules(model), lr=0.0)
    epoch, step, best_val_acc = load_checkpoint(local_path, model, optimizer)
    print(f"[load_weights_hf] best_val_acc={best_val_acc}")
    return epoch, step, best_val_acc


def load_training_metadata(checkpoint_path, config_override=None, result_override=None):
    config_path = os.path.join(_here, "test_config.json")
    result_path = os.makedirs(os.path.join(_here, "results"), exist_ok=True)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Missing training config at {config_path}. "
            f"Provide --config <path> pointing to the config.json saved during training."
        )
    with open(config_path, "r", encoding="utf-8") as f:
        raw_config = json.load(f)
    flat = flatten_training_config(raw_config)

    mean = None
    std = None
    class_to_idx = None
    if result_path.exists():
        with open(result_path, "r", encoding="utf-8") as f:
            result = json.load(f)
        ds_info = result.get("dataset", {})
        if "channel_mean" in ds_info and "channel_std" in ds_info:
            mean = np.array(ds_info["channel_mean"], dtype=np.float32)
            std = np.array(ds_info["channel_std"], dtype=np.float32)
        if "class_names" in ds_info:
            class_to_idx = {name: idx for idx, name in enumerate(ds_info["class_names"])}

    return flat, mean, std, class_to_idx


def build_model(flat_config, num_classes):
    return ViT(
        img_size=flat_config["image_size"],
        patch_size=flat_config["patch_size"],
        embed_dim=flat_config["embed_dim"],
        num_layers=flat_config["num_layers"],
        num_heads=flat_config["num_heads"],
        mlp_ratio=flat_config["mlp_ratio"],
        num_classes=num_classes,
        seed=flat_config.get("seed", 0),
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained ViT checkpoint on a test dataset.")
    parser.add_argument("--test-path", required=True, help="Path to the test dataset (ImageFolder layout)")
    parser.add_argument("--checkpoint", default="checkpoints/best.npz", help="Path to a trained checkpoint .npz")
    parser.add_argument("--config", default=None, help="Path to training config.json (defaults to <ckpt_dir>/config.json)")
    parser.add_argument("--result-file", default=None, help="Path to training result.json (defaults to <ckpt_dir>/result.json)")
    parser.add_argument("--batch-size", type=int, default=128)
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"[eval] loading training metadata alongside checkpoint")
    flat_config, mean, std, class_to_idx = load_training_metadata(
        args.checkpoint, args.config, args.result_file,
    )
    if mean is None or std is None:
        raise RuntimeError(
            "Missing normalization stats (channel_mean/channel_std) in result.json. "
            "Test evaluation requires normalization to match training exactly."
        )
    print(
        f"[eval] image_size={flat_config['image_size']} "
        f"channel_mean={mean.tolist()} channel_std={std.tolist()}"
    )

    print(f"[eval] indexing test dataset from {args.test_path}")
    ds = ImageFolderDataset(
        args.test_path,
        image_size=flat_config["image_size"],
        class_to_idx=class_to_idx,
        mean=mean,
        std=std,
    )
    num_classes = len(ds.class_to_idx)
    print(f"[eval] test: {len(ds)} images, {num_classes} classes")

    model = build_model(flat_config, num_classes)

    epoch, step, best_val_acc = load_weights_hf(model)

    profile = profile_model(model, batch_size=args.batch_size)
    print("[profile]")
    for line in format_profile(profile).splitlines():
        print(f"  {line}")

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, augment=False)

    print(f"[eval] running inference on {len(ds)} samples with batch_size={args.batch_size}")
    start = time.time()
    total_correct = 0
    total_seen = 0
    for images, labels in loader:
        logits = model.forward(images)
        total_correct += accuracy_count(logits, labels)
        total_seen += labels.shape[0]
    elapsed = time.time() - start

    accuracy = total_correct / total_seen
    throughput = total_seen / elapsed

    print()
    print("=" * 72)
    print(f"test_accuracy:            {accuracy:.6f}")
    print(f"total_inference_time:     {elapsed:.3f} seconds")
    print(f"inference_throughput:     {throughput:.2f} samples/sec")
    print(f"trainable_parameters:     {profile['parameters']:,}")
    print(f"MACs per sample:          {profile['macs_per_sample']:,}")
    print(f"FLOPs per sample:         {profile['flops_per_sample']:,}")
    print(f"MACs per batch (B={args.batch_size}): {profile['macs']:,}")
    print(f"FLOPs per batch (B={args.batch_size}): {profile['flops']:,}")
    print("=" * 72)


if __name__ == "__main__":
    main()
