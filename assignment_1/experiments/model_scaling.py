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


DEFAULT_SWEEPS = {
    "num_layers": [2, 3, 4, 6],
    "embed_dim": [96, 192, 384, 768],
    "num_heads": [1, 3, 6, 12],
    "mlp_ratio": [1, 2, 4, 8],
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run ViT model-scaling experiments from one JSON config."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-path", required=True, help="Path to the dataset root (overrides dataset.path in the config)")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--sweeps", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def load_experiment_config(path):
    with open(path, "r", encoding="utf-8") as file:
        return unwrap_config(json.load(file))


def build_configs(selected_sweeps, seeds, baseline, sweep_definitions):
    configs = {}

    for field in selected_sweeps:
        if field not in sweep_definitions:
            raise ValueError(f"No values configured for sweep parameter '{field}'")

        for value in sweep_definitions[field]:
            for seed in seeds:
                config = baseline.copy()
                config[field] = value
                config["seed"] = seed

                if config["embed_dim"] % config["num_heads"] != 0:
                    raise ValueError(
                        f"embed_dim={config['embed_dim']} must be divisible by "
                        f"num_heads={config['num_heads']}"
                    )

                run_id = (
                    f"L{config['num_layers']}-D{config['embed_dim']}-"
                    f"H{config['num_heads']}-R{config['mlp_ratio']}-seed{seed}"
                )
                config["run_id"] = run_id
                configs[run_id] = config

    return list(configs.values())


def build_run_configs(model_configs, source_config, output_dir):
    run_configs = []

    for model_config in model_configs:
        config = copy.deepcopy(source_config)
        if not is_sectioned_config(config):
            config.update(model_config)
            config["ckpt_dir"] = str((output_dir / model_config["run_id"]).resolve())
            config["resume"] = None
            run_configs.append(config)
            continue

        config.setdefault("experiment", {})
        config.setdefault("model", {})
        config.setdefault("training", {})
        config.setdefault("checkpoint", {})

        run_id = model_config["run_id"]
        for field in ("num_layers", "embed_dim", "num_heads", "mlp_ratio"):
            config["model"][field] = model_config[field]

        config["experiment"]["run_id"] = run_id
        config["training"]["seed"] = model_config["seed"]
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
    return {
        "run_id": result.get("run_id"),
        "best_epoch": result.get("best_epoch"),
        "best_train_accuracy": result.get("best_train_accuracy"),
        "best_validation_accuracy": result.get("best_val_accuracy"),
        "test_accuracy": result.get("test_accuracy"),
        "total_training_time_seconds": result.get("total_training_time_seconds"),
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
        "output_dir", "assignment_1/experiments/outputs/model_scaling"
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
        baseline = {
            field: flat_defaults[field]
            for field in ("num_layers", "embed_dim", "num_heads", "mlp_ratio")
        }

        sweep_definitions = DEFAULT_SWEEPS
        selected_sweeps = args.sweeps or list(sweep_definitions)
        seeds = args.seeds or sweep_options.get("seeds", [flat_defaults.get("seed", 0)])

        model_configs = build_configs(
            selected_sweeps=selected_sweeps,
            seeds=seeds,
            baseline=baseline,
            sweep_definitions=sweep_definitions,
        )
        run_configs = build_run_configs(model_configs, source_config, output_dir)

        source_config_path = save_json(output_dir / "source_config.json", source_config)
        generated_config_path = save_json(
            output_dir / "generated_configs.json", run_configs
        )

        print(f"\nSelected sweeps:          {', '.join(selected_sweeps)}")
        print(f"Seeds:                    {seeds}")
        print(f"Generated runs:           {len(run_configs)}")
        print(f"Saved source config:      {source_config_path}")
        print(f"Saved generated configs:  {generated_config_path}")
        for config in run_configs:
            print(f"  - {config['experiment']['run_id']}")

        if args.dry_run:
            print("Dry run complete; training was not started.")
            return run_configs

        results = run_experiments(run_configs)
        summary = {
            "experiment": experiment_options.get("name", "model_scaling"),
            "started_from_config": str(args.config.resolve()),
            "completed_at": utc_timestamp(),
            "number_of_runs": len(results),
            "runs": [_summary_entry(result) for result in results],
        }
        summary_path = save_json(output_dir / "summary.json", summary)

        print(f"\nCompleted {len(results)} experiment runs")
        print(f"Experiment summary:       {summary_path}")
        return results


if __name__ == "__main__":
    main()
