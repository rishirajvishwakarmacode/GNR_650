"""
Core Component 3 -- Data Scaling experiment.

Mirrors experiments/model_scaling.py: reads one JSON config, generates a run
config per (data_fraction, sampling_mode, seed) combination, and calls the
same train() entrypoint used everywhere else in this repo.

Unlike model_scaling.py, the ARCHITECTURE (model.* section) is left
untouched across every run -- only dataset.fraction and dataset.sampling_mode
vary, per the assignment's "keep the architecture fixed, vary the data"
requirement for Core Component 3. Sampling modes come straight from
utility.dataloader.ImageFolderDataset.sample_subset:

    - "uniform": stratified, same fraction drawn from every class
    - "random":  fraction drawn from the pooled dataset with no class
                 control -- can skew class balance at small fractions,
                 which is exactly the "non-uniform sampling" comparison
                 the assignment asks for.

Usage:
    python -m assignment_1.experiments.data_scaling \\
        --config assignment_1/experiments/config/data_scaling_smoke.json \\
        --data-path /path/to/train_data

Then analyze/plot with:
    python -m assignment_1.experiments.analyze_data_scaling \\
        --summary assignment_1/experiments/outputs/data_scaling/summary.json
"""
from pathlib import Path
import argparse
import copy
import json

from assignment_1.train import train
from assignment_1.utility.config import (
    flatten_training_config,
    is_sectioned_config,
    unwrap_config,
)
from assignment_1.utility.experiment_logging import save_json, tee_output, utc_timestamp


DEFAULT_FRACTIONS = [0.10, 0.25, 0.50, 1.00]
DEFAULT_SAMPLING_MODES = ["uniform", "random"]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run ViT data-scaling experiments (Core Component 3) from one JSON config."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-path", required=True, help="Path to the dataset root (overrides dataset.path in the config)")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--fractions", nargs="+", type=float, default=None)
    parser.add_argument("--sampling-modes", nargs="+", default=None, choices=["uniform", "random"])
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def load_experiment_config(path):
    with open(path, "r", encoding="utf-8") as file:
        return unwrap_config(json.load(file))


def build_configs(fractions, sampling_modes, seeds):
    """One entry per (fraction, sampling_mode, seed) combination. Architecture
    is intentionally NOT part of this sweep -- it stays whatever the source
    config's model.* section says, for every run."""
    configs = {}
    for fraction in fractions:
        if not (0.0 < fraction <= 1.0):
            raise ValueError(f"data fraction must be in (0, 1], got {fraction}")
        for mode in sampling_modes:
            if mode not in ("uniform", "random"):
                raise ValueError(f"Unknown sampling mode '{mode}', expected 'uniform' or 'random'")
            for seed in seeds:
                run_id = f"frac{int(round(fraction * 100)):03d}-{mode}-seed{seed}"
                configs[run_id] = {
                    "fraction": fraction,
                    "sampling_mode": mode,
                    "seed": seed,
                    "run_id": run_id,
                }
    return list(configs.values())


def build_run_configs(data_configs, source_config, output_dir):
    run_configs = []

    for data_config in data_configs:
        config = copy.deepcopy(source_config)
        run_id = data_config["run_id"]

        if not is_sectioned_config(config):
            config["data_fraction"] = data_config["fraction"]
            config["sampling_mode"] = data_config["sampling_mode"]
            config["seed"] = data_config["seed"]
            config["run_id"] = run_id
            config["ckpt_dir"] = str((output_dir / run_id).resolve())
            config["resume"] = None
            run_configs.append(config)
            continue

        config.setdefault("experiment", {})
        config.setdefault("dataset", {})
        config.setdefault("training", {})
        config.setdefault("checkpoint", {})

        # ONLY the data-scaling knobs change; model.* is left as-is so the
        # architecture is identical across the whole sweep.
        config["dataset"]["fraction"] = data_config["fraction"]
        config["dataset"]["sampling_mode"] = data_config["sampling_mode"]
        config["experiment"]["run_id"] = run_id
        config["training"]["seed"] = data_config["seed"]
        config["checkpoint"]["directory"] = str((output_dir / run_id).resolve())
        config["checkpoint"]["resume"] = None
        run_configs.append(config)

    return run_configs


def run_experiments(configs):
    results = []
    total = len(configs)
    for index, config in enumerate(configs, start=1):
        run_id = (
            config.get("experiment", {}).get("run_id")
            if isinstance(config.get("experiment"), dict)
            else config.get("run_id")
        ) or f"run_{index}"

        print("\n" + "=" * 88)
        print(f"[experiment {index}/{total}] {run_id}")
        print(json.dumps(config, indent=2, default=str))
        print("=" * 88)

        try:
            results.append(train(config))
        except Exception as error:
            print(
                f"[experiment {index}/{total}] {run_id} FAILED: "
                f"{type(error).__name__}: {error}"
            )
            results.append(
                {
                    "run_id": run_id,
                    "status": "failed",
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )
    return results


def _summary_entry(result):
    dataset_info = result.get("dataset", {}) or {}
    return {
        "run_id": result.get("run_id"),
        "status": result.get("status", "completed"),
        "data_fraction": dataset_info.get("data_fraction"),
        "sampling_mode": dataset_info.get("sampling_mode"),
        "train_images": dataset_info.get("train_images"),
        "validation_images": dataset_info.get("validation_images"),
        "test_images": dataset_info.get("test_images"),
        "best_epoch": result.get("best_epoch"),
        "best_train_accuracy": result.get("best_train_accuracy"),
        "best_validation_accuracy": result.get("best_val_accuracy"),
        "test_accuracy": result.get("test_accuracy"),
        "total_training_time_seconds": result.get("total_training_time_seconds"),
        "total_run_time_seconds": result.get("total_run_time_seconds"),
        "output_directory": result.get("paths", {}).get("output_directory"),
    }


def main(argv=None):
    args = parse_args(argv)
    source_config = load_experiment_config(args.config)
    source_config.setdefault("dataset", {})["path"] = args.data_path
    experiment_options = source_config.get("experiment", {})
    logging_options = source_config.get("logging", {})
    sweep_options = source_config.get("sweep", {})

    configured_output = experiment_options.get(
        "output_dir", "assignment_1/experiments/outputs/data_scaling"
    )
    output_dir = Path(args.output_dir or configured_output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    experiment_log = output_dir / logging_options.get("experiment_log", "experiment.log")

    with tee_output(experiment_log):
        print(f"Experiment started:       {utc_timestamp()}")
        print(f"Source config:            {args.config.resolve()}")
        print(f"Output directory:         {output_dir}")
        print("\nExperiment options:")
        print(json.dumps(source_config, indent=2))

        flat_defaults = flatten_training_config(source_config)

        fractions = args.fractions or sweep_options.get("fractions", DEFAULT_FRACTIONS)
        sampling_modes = args.sampling_modes or sweep_options.get("sampling_modes", DEFAULT_SAMPLING_MODES)
        seeds = args.seeds or sweep_options.get("seeds", [flat_defaults.get("seed", 0)])

        data_configs = build_configs(fractions, sampling_modes, seeds)
        run_configs = build_run_configs(data_configs, source_config, output_dir)

        source_config_path = save_json(output_dir / "source_config.json", source_config)
        generated_config_path = save_json(output_dir / "generated_configs.json", run_configs)

        print(f"\nData fractions:           {fractions}")
        print(f"Sampling modes:           {sampling_modes}")
        print(f"Seeds:                    {seeds}")
        print(f"Fixed architecture:       {flat_defaults.get('num_layers')} layers, "
              f"embed_dim={flat_defaults.get('embed_dim')}, heads={flat_defaults.get('num_heads')}, "
              f"mlp_ratio={flat_defaults.get('mlp_ratio')}")
        print(f"Generated runs:           {len(run_configs)}")
        print(f"Saved source config:      {source_config_path}")
        print(f"Saved generated configs:  {generated_config_path}")
        for config in run_configs:
            rid = config["experiment"]["run_id"] if is_sectioned_config(config) else config["run_id"]
            print(f"  - {rid}")

        if args.dry_run:
            print("Dry run complete; training was not started.")
            return run_configs

        results = run_experiments(run_configs)
        summary = {
            "experiment": experiment_options.get("name", "data_scaling"),
            "started_from_config": str(args.config.resolve()),
            "completed_at": utc_timestamp(),
            "number_of_runs": len(results),
            "fractions": fractions,
            "sampling_modes": sampling_modes,
            "seeds": seeds,
            "runs": [_summary_entry(result) for result in results],
        }
        summary_path = save_json(output_dir / "summary.json", summary)

        print(f"\nCompleted {len(results)} experiment runs")
        print(f"Experiment summary:       {summary_path}")
        return results


if __name__ == "__main__":
    main()
