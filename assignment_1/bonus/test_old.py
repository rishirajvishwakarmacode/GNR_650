import os
os.environ.setdefault("CUPY_TF32", "1")

import argparse
import json
import sys
import time
from pathlib import Path

_here = os.path.dirname(os.path.abspath(__file__))
_assignment_root = os.path.dirname(_here)
sys.path.insert(0, _assignment_root)
sys.path.insert(0, os.path.join(_assignment_root, "src"))

import numpy as np

from utility.checkpoint import load_checkpoint
from utility.config import flatten_training_config
from utility.dataloader import ImageFolderDataset, DataLoader
from utility.metrics import accuracy_count
from utility.optimizer import Adam, collect_modules
from utility.profile import profile_model, format_profile


def _resolve_path(ratio):
    if ratio == "ablation":
        checkpoint_path = Path(_assignment_root) / "checkpoints" / "base_training" / "ablation" / "best.npz"
        config_path = Path(_assignment_root) / "checkpoints" / "base_training" / "ablation" / "config.json"
        return checkpoint_path, config_path
    checkpoint_path = Path(_assignment_root) / "checkpoints" / "pruned" / f"keep_{int(ratio * 100):03d}" / "pruned.npz"
    config_path = Path(_assignment_root) / "checkpoints" / "pruned" / f"keep_{int(ratio * 100):03d}" / "config.json"
    return checkpoint_path, config_path

TEST_CONFIG_PATH = Path(_assignment_root) / "test_config.json"
USE_FUSED = True
BATCH_SIZE = 32
SUBSET_FRACTION = 0.3
SUBSET_SEED = 42


def load_model_arch(CONFIG_PATH):
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        raw_config = json.load(f)
    return flatten_training_config(raw_config)


def load_dataset_stats():
    with open(TEST_CONFIG_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    dataset_section = raw.get("dataset", {})
    if "channel_mean" not in dataset_section or "channel_std" not in dataset_section:
        raise RuntimeError(f"{TEST_CONFIG_PATH} missing dataset.channel_mean / dataset.channel_std")
    mean = np.array(dataset_section["channel_mean"], dtype=np.float32)
    std = np.array(dataset_section["channel_std"], dtype=np.float32)
    class_to_idx = None
    if "class_names" in dataset_section:
        class_to_idx = {name: idx for idx, name in enumerate(dataset_section["class_names"])}
    return mean, std, class_to_idx


def build_model(flat, num_classes):
    if USE_FUSED:
        from src.vit_fused import ViTFused
        cls = ViTFused
    else:
        from src.vit import ViT
        cls = ViT
    return cls(
        img_size=flat["image_size"],
        patch_size=flat["patch_size"],
        embed_dim=flat["embed_dim"],
        num_layers=flat["num_layers"],
        num_heads=flat["num_heads"],
        mlp_ratio=flat["mlp_ratio"],
        num_classes=num_classes,
        seed=flat.get("seed", 0),
    )


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a local ViT checkpoint on a fixed subset of the test dataset.")
    p.add_argument("--test-path", required=True, help="Path to test dataset (ImageFolder layout)")
    return p.parse_args()


def main():
    args = parse_args()

    for ratio in ["ablation", 0.9, 0.75, 0.5, 0.25, 0.1]:
        CHECKPOINT_PATH, CONFIG_PATH = _resolve_path(ratio)
        print("=" * 72)
        print("=" * 72)
        print(f"\n[eval] pruning keep_ratio={ratio if isinstance(ratio, float) else ratio}\n")
        print(f"[eval] model config:  {CONFIG_PATH}")
        print(f"[eval] checkpoint:    {CHECKPOINT_PATH}")
        print(f"[eval] stats source:  {TEST_CONFIG_PATH}")
        print(f"[eval] test path:     {args.test_path}")
        print(
            f"[eval] fused={USE_FUSED} batch_size={BATCH_SIZE} "
            f"subset_fraction={SUBSET_FRACTION} subset_seed={SUBSET_SEED}"
        )

        flat = load_model_arch(CONFIG_PATH)
        mean, std, class_to_idx = load_dataset_stats()
        print(f"[eval] image_size={flat['image_size']} channel_mean={mean.tolist()} channel_std={std.tolist()}")

        ds = ImageFolderDataset(
            args.test_path,
            image_size=flat["image_size"],
            class_to_idx=class_to_idx,
            mean=mean,
            std=std,
        )
        num_classes = len(ds.class_to_idx)
        print(f"[eval] full dataset: {len(ds)} images, {num_classes} classes")

        subset_idx = ds.sample_subset(
            fraction=SUBSET_FRACTION,
            mode="uniform",
            seed=SUBSET_SEED,
        )
        print(f"[eval] fixed subset: {len(subset_idx)} images")

        model = build_model(flat, num_classes)
        optimizer = Adam(collect_modules(model), lr=0.0)
        print("[eval] loading checkpoint")
        epoch, step, best_val_acc = load_checkpoint(str(CHECKPOINT_PATH), model, optimizer)
        print(f"[eval] loaded epoch={epoch} step={step} best_val_acc={best_val_acc}")

        profile = profile_model(model, batch_size=BATCH_SIZE)
        print("[profile]")
        for line in format_profile(profile).splitlines():
            print(f"  {line}")

        loader = DataLoader(ds, indices=subset_idx, batch_size=BATCH_SIZE, shuffle=False, augment=False)

        print(f"[eval] running inference on {len(subset_idx)} samples with batch_size={BATCH_SIZE}")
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
        print(f"test_accuracy:            {100 * accuracy:.2f}%")
        print(f"total_inference_time:     {elapsed:.3f} seconds")
        print(f"inference_throughput:     {throughput:.2f} samples/sec")
        print(f"trainable_parameters:     {profile['parameters']:,}")
        print(f"MACs per sample:          {profile['macs_per_sample']:,}")
        print(f"FLOPs per sample:         {profile['flops_per_sample']:,}")
        print(f"MACs per batch (B={BATCH_SIZE}): {profile['macs']:,}")
        print(f"FLOPs per batch (B={BATCH_SIZE}): {profile['flops']:,}")
        print("=" * 72)


if __name__ == "__main__":
    main()
