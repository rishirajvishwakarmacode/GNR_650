import os
os.environ.setdefault("CUPY_TF32", "1")

import argparse
import json
import sys
import time
from pathlib import Path

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.join(_here, "src"))

import numpy as np
from huggingface_hub import hf_hub_download

from src.vit_fused import ViTFused
from utility.checkpoint import load_checkpoint
from utility.config import flatten_training_config
from utility.dataloader import ImageFolderDataset, DataLoader
from utility.metrics import accuracy_count
from utility.optimizer import Adam, collect_modules
from utility.profile import profile_model, format_profile


BATCH_SIZE = 64
HF_REPO_ID = "RishirajVishwakarma/GNR_650_assignment_1_model_1"
HF_CHECKPOINT_FILENAME = "best_384_6_fused.npz"
TEST_CONFIG_PATH = Path(_here) / "test_config.json"


def load_weights_hf(model, repo_id=HF_REPO_ID, filename=HF_CHECKPOINT_FILENAME, token=None):
    print(f"[load_weights_hf] downloading {filename} from {repo_id}")
    local_path = (
        hf_hub_download(repo_id=repo_id, filename=filename, token=token)
        if token
        else hf_hub_download(repo_id=repo_id, filename=filename)
    )
    print(f"[load_weights_hf] loading checkpoint {local_path}")
    optimizer = Adam(collect_modules(model), lr=0.0)
    epoch, step, best_val_acc = load_checkpoint(local_path, model, optimizer)
    print(f"[load_weights_hf] best_val_acc={best_val_acc}")
    return epoch, step, best_val_acc


def load_test_config():
    if not TEST_CONFIG_PATH.exists():
        raise FileNotFoundError(f"Missing bundled test config at {TEST_CONFIG_PATH}")
    with open(TEST_CONFIG_PATH, "r", encoding="utf-8") as f:
        raw_config = json.load(f)

    flat = flatten_training_config(raw_config)
    dataset_section = raw_config.get("dataset", {})

    if "channel_mean" not in dataset_section or "channel_std" not in dataset_section:
        raise RuntimeError("test_config.json must contain dataset.channel_mean and dataset.channel_std")
    mean = np.array(dataset_section["channel_mean"], dtype=np.float32)
    std = np.array(dataset_section["channel_std"], dtype=np.float32)

    class_to_idx = None
    if "class_names" in dataset_section:
        class_to_idx = {name: idx for idx, name in enumerate(dataset_section["class_names"])}

    return flat, mean, std, class_to_idx


def build_model(flat_config, num_classes):
    return ViTFused(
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
    parser = argparse.ArgumentParser(description="Evaluate a trained fused ViT checkpoint on a test dataset.")
    parser.add_argument("--test-path", required=True, help="Path to the test dataset (ImageFolder layout)")
    return parser.parse_args()


def main():
    args = parse_args()

    print("[eval] loading bundled test config")
    flat_config, mean, std, class_to_idx = load_test_config()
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
    load_weights_hf(model)

    profile = profile_model(model, batch_size=BATCH_SIZE)
    print("[profile]")
    for line in format_profile(profile).splitlines():
        print(f"  {line}")

    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, augment=False)

    print(f"[eval] running inference on {len(ds)} samples with batch_size={BATCH_SIZE}")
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
