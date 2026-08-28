import copy


SECTION_FIELDS = {
    "dataset": {
        "path": "data_path",
        "fraction": "data_fraction",
        "sampling_mode": "sampling_mode",
        "train_fraction": "train_frac",
        "validation_fraction": "val_frac",
        "test_fraction": "test_frac",
        "split_seed": "split_seed",
        "image_size": "image_size",
        "augment": "augment",
    },
    "model": {
        "patch_size": "patch_size",
        "embed_dim": "embed_dim",
        "num_layers": "num_layers",
        "num_heads": "num_heads",
        "mlp_ratio": "mlp_ratio",
    },
    "optimizer": {
        "learning_rate": "lr",
        "beta1": "beta1",
        "beta2": "beta2",
        "epsilon": "optimizer_eps",
    },
    "scheduler": {
        "warmup_steps": "warmup_steps",
        "minimum_learning_rate": "min_lr",
    },
    "training": {
        "batch_size": "batch_size",
        "epochs": "epochs",
        "seed": "seed",
    },
    "checkpoint": {
        "directory": "ckpt_dir",
        "every_epochs": "ckpt_every",
        "resume": "resume",
    },
    "logging": {
        "step_every": "log_every",
        "run_log": "run_log",
        "metrics_file": "metrics_file",
        "result_file": "result_file",
    },
}


def unwrap_config(payload):
    """Extract a config from a source config or a saved training result."""
    if not isinstance(payload, dict):
        raise ValueError("configuration must contain a JSON object")

    if isinstance(payload.get("config"), dict):
        return copy.deepcopy(payload["config"])
    return copy.deepcopy(payload)


def is_sectioned_config(config):
    return any(isinstance(config.get(section), dict) for section in SECTION_FIELDS)


def flatten_training_config(payload):
    """Convert a sectioned config into the flat arguments consumed by train()."""
    config = unwrap_config(payload)

    if isinstance(config.get("resolved_config"), dict):
        return copy.deepcopy(config["resolved_config"])
    if not is_sectioned_config(config):
        return config

    flat = {}
    for section, fields in SECTION_FIELDS.items():
        values = config.get(section, {})
        for source_name, destination_name in fields.items():
            if source_name in values:
                flat[destination_name] = values[source_name]

    experiment = config.get("experiment", {})
    if "name" in experiment:
        flat["experiment_name"] = experiment["name"]
    if "run_id" in experiment:
        flat["run_id"] = experiment["run_id"]

    return flat
