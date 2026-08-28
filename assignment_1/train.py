import argparse
import os
import platform
import socket
import sys
import time
from pathlib import Path

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.join(_here, "src"))

import numpy as np

from cuda_ops.matmul import _HAS_CUPY
from src.vit import ViT
from utility.checkpoint import save_checkpoint, load_checkpoint
from utility.config import flatten_training_config, is_sectioned_config, unwrap_config
from utility.dataloader import ImageFolderDataset, DataLoader, train_val_test_split
from utility.experiment_logging import append_jsonl, save_json, tee_output, utc_timestamp
from utility.loss import CrossEntropyLoss
from utility.lr_scheduler import WarmupCosineSchedule
from utility.metrics import accuracy_count
from utility.model_stats import count_parameters
from utility.optimizer import Adam, collect_modules, _iter_all_params


<<<<<<< HEAD
def parse_args():
    p = argparse.ArgumentParser(description="Train ViT from scratch (numpy/cupy).")
    p.add_argument("--data-path", required=True, help="path to an ImageFolder-style dataset root")
    p.add_argument("--train-frac", type=float, default=0.8)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--test-frac", type=float, default=0.1)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--patch-size", type=int, default=16)
    p.add_argument("--embed-dim", type=int, default=768)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--num-heads", type=int, default=3)
    p.add_argument("--mlp-ratio", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpt-dir", default="checkpoints")
    p.add_argument("--ckpt-every", type=int, default=5)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--resume", default=None)
    p.add_argument("--augment", action="store_true", default=True)
    p.add_argument("--no-augment", dest="augment", action="store_false")
    return p.parse_args()
=======
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train ViT from scratch (NumPy/CuPy).")
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--train-frac", type=float, default=0.8)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--test-frac", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--data-fraction", type=float, default=1.0)
    parser.add_argument("--sampling-mode", choices=["uniform", "random"], default="uniform")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--embed-dim", type=int, default=768)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=3)
    parser.add_argument("--mlp-ratio", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--optimizer-eps", type=float, default=1e-8)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--min-lr", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ckpt-dir", default="checkpoints")
    parser.add_argument("--ckpt-every", type=int, default=5)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--run-log", default="train.log")
    parser.add_argument("--metrics-file", default="metrics.jsonl")
    parser.add_argument("--result-file", default="result.json")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--augment", action="store_true", default=True)
    parser.add_argument("--no-augment", dest="augment", action="store_false")
    return parser.parse_args(argv)
>>>>>>> 6207eeb45dfa5d9ccc24239d23223d01f3b131c1


def evaluate(model, loader, loss_fn):
    total_loss = 0.0
    total_correct = 0
    total_seen = 0
    for images, labels in loader:
        logits = model.forward(images)
        loss = loss_fn.forward(logits, labels)
        batch_size = labels.shape[0]
        total_loss += float(loss) * batch_size
        total_correct += accuracy_count(logits, labels)
        total_seen += batch_size
    return total_loss / total_seen, total_correct / total_seen


def _parameter_bytes(model):
    total = 0
    for module in collect_modules(model):
        for _, parameter in _iter_all_params(module):
            total += int(parameter.nbytes)
    return total


def _checkpoint_info(path):
    path = Path(path).resolve()
    return {"path": str(path), "size_bytes": path.stat().st_size}


def _artifact_manifest(output_dir):
    output_dir = Path(output_dir)
    artifacts = []
    for path in sorted(output_dir.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            artifacts.append(
                {
                    "path": str(path.relative_to(output_dir)),
                    "size_bytes": path.stat().st_size,
                }
            )
    return artifacts


def _resolved_config(args):
    resolved = vars(args).copy()
    resolved["data_path"] = str(Path(args.data_path).resolve())
    resolved["ckpt_dir"] = str(Path(args.ckpt_dir).resolve())
    if args.resume:
        resolved["resume"] = str(Path(args.resume).resolve())
    return resolved


def save_training_result(path, result):
    return save_json(path, result)


def _train(args, structured_config=None):
    started_at = utc_timestamp()
    run_start = time.time()
    output_dir = Path(args.ckpt_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / getattr(args, "metrics_file", "metrics.jsonl")
    result_path = output_dir / getattr(args, "result_file", "result.json")
    config_path = output_dir / "config.json"
    resolved_config_path = output_dir / "resolved_config.json"
    metrics_path.write_text("", encoding="utf-8")

    resolved_config = _resolved_config(args)
    saved_config = structured_config if structured_config is not None else resolved_config
    save_json(config_path, saved_config)
    save_json(resolved_config_path, resolved_config)

    runtime = {
        "started_at": started_at,
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "numpy_version": np.__version__,
        "compute_backend": "CuPy" if _HAS_CUPY else "NumPy CPU",
        "cpu_count": os.cpu_count(),
        "working_directory": str(Path.cwd()),
        "command": " ".join(sys.argv),
    }
    paths = {
        "output_directory": str(output_dir),
        "dataset": resolved_config["data_path"],
        "config": str(config_path),
        "resolved_config": str(resolved_config_path),
        "metrics": str(metrics_path),
        "result": str(result_path),
        "run_log": str(output_dir / getattr(args, "run_log", "train.log")),
    }

    print("\n" + "=" * 88)
    print(f"Run:                      {getattr(args, 'run_id', 'training')}")
    print(f"Started:                  {started_at}")
    print(f"Output directory:         {paths['output_directory']}")
    print(f"Dataset path:             {paths['dataset']}")
    print(f"Python executable:        {runtime['python_executable']}")
    print(f"Compute backend:          {runtime['compute_backend']}")
    print(f"Config snapshot:          {paths['config']}")
    print(f"Resolved config:          {paths['resolved_config']}")
    print(f"Metrics stream:           {paths['metrics']}")
    print("=" * 88)

    append_jsonl(
        metrics_path,
        {"event": "run_start", "timestamp": started_at, "runtime": runtime},
    )
    np.random.seed(args.seed)

    print(f"[data] indexing dataset from {args.data_path}")
    ds = ImageFolderDataset(args.data_path, image_size=args.image_size)
    data_fraction = getattr(args, "data_fraction", 1.0)
    sampling_mode = getattr(args, "sampling_mode", "uniform")
    subset_idx = ds.sample_subset(
        fraction=data_fraction,
        mode=sampling_mode,
        seed=args.split_seed,
    )
    train_idx, val_idx, test_idx = train_val_test_split(
        ds,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        stratified=True,
        seed=args.split_seed,
        indices=subset_idx,
    )
    dataset_info = {
        "path": str(Path(args.data_path).resolve()),
        "total_images": len(ds),
        "number_of_classes": ds.num_classes,
        "class_names": sorted(ds.class_to_idx, key=ds.class_to_idx.get),
        "selected_images": len(subset_idx),
        "data_fraction": data_fraction,
        "sampling_mode": sampling_mode,
        "split_seed": args.split_seed,
        "train_images": len(train_idx),
        "validation_images": len(val_idx),
        "test_images": len(test_idx),
        "image_size": args.image_size,
    }
    print(
        f"[data] total={len(ds)} selected={len(subset_idx)} classes={ds.num_classes} "
        f"train={len(train_idx)} validation={len(val_idx)} test={len(test_idx)}"
    )

    print("[data] computing normalization statistics on the training split")
    mean, std = ds.compute_mean_std(indices=train_idx)
    ds.mean, ds.std = mean, std
    dataset_info["channel_mean"] = mean.tolist()
    dataset_info["channel_std"] = std.tolist()
    print(f"[data] channel_mean={mean.tolist()} channel_std={std.tolist()}")

    train_loader = DataLoader(
        ds, indices=train_idx, batch_size=args.batch_size,
        shuffle=True, augment=args.augment, seed=args.seed,
    )
    val_loader = DataLoader(
        ds, indices=val_idx, batch_size=args.batch_size,
        shuffle=False, augment=False, seed=args.seed,
    ) if val_idx else None
    test_loader = DataLoader(
        ds, indices=test_idx, batch_size=args.batch_size,
        shuffle=False, augment=False, seed=args.seed,
    ) if test_idx else None

    model = ViT(
        img_size=args.image_size,
        patch_size=args.patch_size,
        embed_dim=args.embed_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
        num_classes=ds.num_classes,
        seed=args.seed,
    )
    parameter_count = count_parameters(model)
    model_info = {
        "class_name": "src.vit.ViT",
        "image_size": args.image_size,
        "patch_size": args.patch_size,
        "embed_dim": args.embed_dim,
        "num_layers": args.num_layers,
        "num_heads": args.num_heads,
        "mlp_ratio": args.mlp_ratio,
        "num_classes": ds.num_classes,
        "trainable_parameters": parameter_count,
        "parameter_memory_bytes": _parameter_bytes(model),
    }
    print(
        f"[model] ViT image={args.image_size} patch={args.patch_size} "
        f"embed={args.embed_dim} layers={args.num_layers} heads={args.num_heads} "
        f"mlp_ratio={args.mlp_ratio}"
    )
    print(
        f"[model] trainable_parameters={parameter_count:,} "
        f"parameter_memory={model_info['parameter_memory_bytes'] / (1024 ** 2):.3f} MiB"
    )

    loss_fn = CrossEntropyLoss()
    optimizer = Adam(
        collect_modules(model),
        lr=args.lr,
        betas=(getattr(args, "beta1", 0.9), getattr(args, "beta2", 0.999)),
        eps=getattr(args, "optimizer_eps", 1e-8),
    )
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs
    scheduler = WarmupCosineSchedule(
        optimizer,
        args.warmup_steps,
        total_steps,
        args.lr,
        min_lr=getattr(args, "min_lr", 0.0),
    )
    optimizer_info = {
        "class_name": "utility.optimizer.Adam",
        "learning_rate": args.lr,
        "beta1": optimizer.b1,
        "beta2": optimizer.b2,
        "epsilon": optimizer.eps,
    }
    scheduler_info = {
        "class_name": "utility.lr_scheduler.WarmupCosineSchedule",
        "warmup_steps": args.warmup_steps,
        "total_steps": total_steps,
        "minimum_learning_rate": getattr(args, "min_lr", 0.0),
    }
    print(
        f"[optimizer] Adam lr={args.lr:.3e} betas=({optimizer.b1}, {optimizer.b2}) "
        f"epsilon={optimizer.eps:.1e}"
    )
    print(
        f"[scheduler] WarmupCosine warmup_steps={args.warmup_steps} "
        f"total_steps={total_steps} min_lr={getattr(args, 'min_lr', 0.0):.3e}"
    )

    start_epoch = 0
    global_step = 0
    best_val_acc = 0.0
    checkpoints = []
    history = {
        key: [] for key in (
            "epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy",
            "epoch_training_time_seconds", "samples_per_second", "learning_rate",
        )
    }

    if args.resume:
        print(f"[checkpoint] resuming from {Path(args.resume).resolve()}")
        start_epoch, global_step, previous_best = load_checkpoint(
            args.resume, model, optimizer
        )
        best_val_acc = previous_best if previous_best is not None else 0.0
        scheduler.step_count = global_step
        print(
            f"[checkpoint] resumed epoch={start_epoch} global_step={global_step} "
            f"best_validation_accuracy={best_val_acc:.6f}"
        )

    print(
        f"[training] epochs={args.epochs} batch_size={args.batch_size} "
        f"steps_per_epoch={steps_per_epoch} total_steps={total_steps} seed={args.seed}"
    )

    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()
        running_loss = 0.0
        running_correct = 0
        running_seen = 0

        for step, (images, labels) in enumerate(train_loader):
            step_start = time.time()
            learning_rate = scheduler.step()
            logits = model.forward(images)
            loss = loss_fn.forward(logits, labels)
            model.backward(loss_fn.backward())
            optimizer.step()
            optimizer.zero_grad()

            batch_size = labels.shape[0]
            running_loss += float(loss) * batch_size
            running_correct += accuracy_count(logits, labels)
            running_seen += batch_size
            global_step += 1

            if step % args.log_every == 0:
                step_seconds = time.time() - step_start
                step_metrics = {
                    "event": "train_step",
                    "timestamp": utc_timestamp(),
                    "epoch": epoch + 1,
                    "step_in_epoch": step + 1,
                    "global_step": global_step,
                    "batch_size": int(batch_size),
                    "loss": running_loss / running_seen,
                    "accuracy": running_correct / running_seen,
                    "learning_rate": learning_rate,
                    "step_seconds": step_seconds,
                    "samples_per_second": batch_size / max(step_seconds, 1e-12),
                }
                append_jsonl(metrics_path, step_metrics)
                print(
                    f"step {global_step:<6d} epoch {epoch + 1}/{args.epochs} "
                    f"batch {step + 1}/{steps_per_epoch} "
                    f"loss {step_metrics['loss']:.6f} "
                    f"accuracy {step_metrics['accuracy']:.4f} "
                    f"lr {learning_rate:.3e} "
                    f"sec/step {step_seconds:.3f} "
                    f"samples/sec {step_metrics['samples_per_second']:.1f}"
                )

        epoch_seconds = time.time() - epoch_start
        train_loss = running_loss / running_seen
        train_acc = running_correct / running_seen
        samples_per_second = running_seen / max(epoch_seconds, 1e-12)
        val_loss = None
        val_acc = None

        if val_loader:
            validation_start = time.time()
            val_loss, val_acc = evaluate(model, val_loader, loss_fn)
            validation_seconds = time.time() - validation_start
            print(
                f"[validation] epoch={epoch + 1} loss={val_loss:.6f} "
                f"accuracy={val_acc:.4f} seconds={validation_seconds:.3f}"
            )

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_path = output_dir / "best.npz"
                save_checkpoint(
                    best_path, model, optimizer, epoch + 1, global_step, best_val_acc
                )
                checkpoints.append(_checkpoint_info(best_path))
                print(
                    f"[checkpoint] saved new best model: {best_path} "
                    f"({best_path.stat().st_size} bytes)"
                )

        history["epoch"].append(epoch + 1)
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)
        history["epoch_training_time_seconds"].append(epoch_seconds)
        history["samples_per_second"].append(samples_per_second)
        history["learning_rate"].append(learning_rate)

        epoch_metrics = {
            "event": "epoch_end",
            "timestamp": utc_timestamp(),
            "epoch": epoch + 1,
            "global_step": global_step,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "validation_loss": val_loss,
            "validation_accuracy": val_acc,
            "learning_rate": learning_rate,
            "epoch_seconds": epoch_seconds,
            "samples_per_second": samples_per_second,
        }
        append_jsonl(metrics_path, epoch_metrics)
        print(
            f"[epoch] {epoch + 1}/{args.epochs} train_loss={train_loss:.6f} "
            f"train_accuracy={train_acc:.4f} seconds={epoch_seconds:.3f} "
            f"samples/sec={samples_per_second:.1f}"
        )

        if (epoch + 1) % args.ckpt_every == 0:
            epoch_path = output_dir / f"epoch_{epoch + 1}.npz"
            save_checkpoint(
                epoch_path, model, optimizer, epoch + 1, global_step, best_val_acc
            )
            checkpoints.append(_checkpoint_info(epoch_path))
            print(f"[checkpoint] saved periodic model: {epoch_path}")

        last_path = output_dir / "last.npz"
        save_checkpoint(
            last_path, model, optimizer, epoch + 1, global_step, best_val_acc
        )

    checkpoints.append(_checkpoint_info(output_dir / "last.npz"))
    test_loss = None
    test_acc = None
    test_seconds = None

    if test_loader:
        best_path = output_dir / "best.npz"
        if best_path.exists():
            print(f"[test] loading best validation checkpoint: {best_path}")
            load_checkpoint(best_path, model, optimizer)
        else:
            print("[test] no best checkpoint exists; evaluating the last model")

        test_start = time.time()
        test_loss, test_acc = evaluate(model, test_loader, loss_fn)
        test_seconds = time.time() - test_start
        append_jsonl(
            metrics_path,
            {
                "event": "test_end",
                "timestamp": utc_timestamp(),
                "loss": test_loss,
                "accuracy": test_acc,
                "seconds": test_seconds,
                "number_of_images": len(test_idx),
            },
        )
        print(
            f"[test] loss={test_loss:.6f} accuracy={test_acc:.4f} "
            f"images={len(test_idx)} seconds={test_seconds:.3f}"
        )

    completed_at = utc_timestamp()
    total_seconds = time.time() - run_start
    valid_val_accuracies = [value for value in history["val_accuracy"] if value is not None]
    best_epoch = None
    if valid_val_accuracies:
        best_index = int(np.argmax(valid_val_accuracies))
        best_epoch = history["epoch"][best_index]

    result = {
        "status": "completed",
        "run_id": getattr(args, "run_id", None),
        "started_at": started_at,
        "completed_at": completed_at,
        "config": saved_config,
        "resolved_config": resolved_config,
        "paths": paths,
        "runtime": runtime,
        "dataset": dataset_info,
        "model": model_info,
        "optimizer": optimizer_info,
        "scheduler": scheduler_info,
        "best_epoch": best_epoch,
        "best_train_accuracy": max(history["train_accuracy"], default=None),
        "best_val_accuracy": max(valid_val_accuracies, default=None),
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "test_time_seconds": test_seconds,
        "total_training_time_seconds": sum(history["epoch_training_time_seconds"]),
        "total_run_time_seconds": total_seconds,
        "checkpoints": checkpoints,
        "history": history,
    }
    append_jsonl(
        metrics_path,
        {
            "event": "run_end",
            "timestamp": completed_at,
            "status": "completed",
            "total_run_time_seconds": total_seconds,
            "best_validation_accuracy": result["best_val_accuracy"],
            "test_accuracy": test_acc,
        },
    )
    save_training_result(result_path, result)
    manifest_path = save_json(
        output_dir / "manifest.json",
        {
            "run_id": result["run_id"],
            "created_at": utc_timestamp(),
            "artifacts": _artifact_manifest(output_dir),
        },
    )
    result["paths"]["manifest"] = str(manifest_path)
    save_training_result(result_path, result)

    print("-" * 88)
    print(f"Run completed:             {completed_at}")
    print(f"Total run time:            {total_seconds:.3f} seconds")
    print(f"Best validation accuracy: {result['best_val_accuracy']}")
    print(f"Test accuracy:            {test_acc}")
    print(f"Result summary:           {result_path}")
    print(f"Artifact manifest:        {manifest_path}")
    print("=" * 88)
    return result


def train(config_or_args):
    structured_config = None
    if isinstance(config_or_args, dict):
        unwrapped = unwrap_config(config_or_args)
        if is_sectioned_config(unwrapped):
            structured_config = unwrapped
        args = argparse.Namespace(**flatten_training_config(unwrapped))
    elif isinstance(config_or_args, argparse.Namespace):
        args = config_or_args
    else:
        raise TypeError("training configuration must be an argparse.Namespace or dict")

    output_dir = Path(args.ckpt_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_log = output_dir / getattr(args, "run_log", "train.log")

    with tee_output(run_log):
        try:
            return _train(args, structured_config=structured_config)
        except Exception as error:
            failure = {
                "status": "failed",
                "timestamp": utc_timestamp(),
                "run_id": getattr(args, "run_id", None),
                "error_type": type(error).__name__,
                "error": str(error),
            }
            save_json(output_dir / "failure.json", failure)
            print(f"[failed] {type(error).__name__}: {error}", file=sys.stderr)
            raise


def main(argv=None):
    return train(parse_args(argv=argv))


if __name__ == "__main__":
    main()
