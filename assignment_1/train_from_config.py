import argparse
import json
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.join(_here, "src"))

from train import train


def main():
    parser = argparse.ArgumentParser(description="Train ViT from a JSON config file.")
    parser.add_argument("config", help="Path to a JSON config file")
    parser.add_argument("--data-path", required=True, help="Path to the dataset root (overrides dataset.path in the config)")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)

    config.setdefault("dataset", {})["path"] = args.data_path
    job_id = os.environ.get("SLURM_JOB_ID")
    if job_id:
        config.setdefault("experiment", {})["run_id"] = job_id
        checkpoint = config.setdefault("checkpoint", {})
        checkpoint["directory"] = os.path.join(checkpoint["directory"], job_id)

    train(config)


if __name__ == "__main__":
    main()
