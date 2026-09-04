import os
os.environ.setdefault("CUPY_TF32", "1")

import argparse
import json
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.join(_here, "src"))

import train as _train_module
from src.vit_fused import ViTFused
from utility.dataloader_fast import PrefetchDataLoader


_train_module.ViT = ViTFused
_train_module.DataLoader = PrefetchDataLoader


def main():
    parser = argparse.ArgumentParser(description="Train fused ViT from a JSON config file.")
    parser.add_argument("config", help="Path to a JSON config file")
    parser.add_argument("--data-path", required=True, help="Path to the dataset root (overrides dataset.path in the config)")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)

    config.setdefault("dataset", {})["path"] = args.data_path

    _train_module.train(config)


if __name__ == "__main__":
    main()
