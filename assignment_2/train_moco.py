import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.cuda.amp import GradScaler, autocast

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.simclr_dataset import build_simclr_dataloader
from data.stats import load_or_compute_stats
from models.moco import build_moco_model
from models.model_stats import count_parameters, format_count
from utility.logging import AverageMeter, RunLogger
from utility.optim import build_optimizer
from utility.schedulers import CosineWarmupScheduler


def load_config(path, overrides):
    with open(path, "r", encoding="utf-8") as f:
        config = json.load(f)
    for key, value in overrides.items():
        if value is not None:
            config[key] = value
    if config.get("data_root") is None:
        raise ValueError("data_root must be set in the config or via --data-root")
    return config


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_checkpoint(path, model, optimizer, scheduler, scaler, epoch, config,
                    mean, std):
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "encoder_state": model.encoder.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "scaler_state": scaler.state_dict(),
        "config": config,
        "mean": mean,
        "std": std,
    }, path)


def train_one_epoch(model, loader, optimizer, scheduler, scaler, device, amp,
                    log_interval, logger, epoch, epochs):
    model.train()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    data_time = AverageMeter()
    batch_time = AverageMeter()

    end = time.time()
    for step, (view1, view2) in enumerate(loader):
        data_time.update(time.time() - end)

        batch_size = view1.shape[0]
        view1 = view1.to(device, non_blocking=True)
        view2 = view2.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=amp):
            loss, logits = model(view1, view2)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        lr = scheduler.step()

        acc = (logits.argmax(dim=1) == 0).float().mean().item()
        loss_meter.update(loss.item(), batch_size)
        acc_meter.update(acc, batch_size)
        batch_time.update(time.time() - end)
        end = time.time()

        if step % log_interval == 0:
            logger.info(
                f"epoch {epoch}/{epochs} step {step}/{len(loader)} "
                f"loss {loss_meter.val:.4f} (avg {loss_meter.avg:.4f}) "
                f"acc {acc_meter.avg:.3f} lr {lr:.4f} "
                f"data {data_time.avg:.3f}s batch {batch_time.avg:.3f}s"
            )

    return loss_meter.avg, acc_meter.avg


def main():
    parser = argparse.ArgumentParser(description="MoCo pretraining.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    overrides = {
        "data_root": args.data_root,
        "output_dir": args.output_dir,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
    }
    config = load_config(args.config, overrides)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    amp = bool(config.get("amp", True)) and device.type == "cuda"

    set_seed(config["seed"])

    logger = RunLogger(config["output_dir"])
    logger.save_config(config)
    logger.info(f"device {device} | amp {amp}")
    logger.info(f"config {config['experiment']}")

    mean, std = load_or_compute_stats(
        config["data_root"], image_size=config["image_size"])
    logger.info(f"norm mean {mean} std {std}")

    loader = build_simclr_dataloader(
        root=config["data_root"],
        image_size=config["image_size"],
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
        mean=mean,
        std=std,
        crop_scale=tuple(config["crop_scale"]),
        jitter_strength=config["jitter_strength"],
        prefetch_factor=config.get("prefetch_factor", 4),
    )
    logger.info(f"dataset {len(loader.dataset)} images | {len(loader)} batches")

    model = build_moco_model(
        encoder_name=config["encoder"],
        proj_hidden_dim=config["proj_hidden_dim"],
        proj_out_dim=config["proj_out_dim"],
        zero_init_residual=config["zero_init_residual"],
        queue_size=config["queue_size"],
        momentum=config["moco_momentum"],
        temperature=config["temperature"],
        bn_splits=config.get("bn_splits", 8),
    ).to(device)

    total, trainable = count_parameters(model)
    enc_total, _ = count_parameters(model.encoder)
    logger.info(
        f"params total {format_count(total)} trainable {format_count(trainable)} "
        f"encoder {format_count(enc_total)}")
    logger.info(
        f"queue {config['queue_size']} | moco_m {config['moco_momentum']} "
        f"| bn_splits {config.get('bn_splits', 8)} | temp {config['temperature']}")

    optimizer = build_optimizer(
        model,
        name=config["optimizer"],
        lr=config["base_lr"],
        weight_decay=config["weight_decay"],
        momentum=config["momentum"],
        eta=config["lars_eta"],
    )

    steps_per_epoch = len(loader)
    scheduler = CosineWarmupScheduler(
        optimizer,
        base_lr=config["base_lr"],
        warmup_steps=config["warmup_epochs"] * steps_per_epoch,
        total_steps=config["epochs"] * steps_per_epoch,
        final_lr=config["final_lr"],
    )
    scaler = GradScaler(enabled=amp)

    start_epoch = 0
    if args.resume is not None and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = ckpt["epoch"] + 1
        logger.info(f"resumed from {args.resume} at epoch {start_epoch}")

    output_dir = Path(config["output_dir"])
    epochs = config["epochs"]
    for epoch in range(start_epoch, epochs):
        epoch_start = time.time()
        avg_loss, avg_acc = train_one_epoch(
            model, loader, optimizer, scheduler, scaler,
            device, amp, config["log_interval"], logger, epoch, epochs)
        elapsed = time.time() - epoch_start

        logger.log_metrics({
            "epoch": epoch,
            "loss": avg_loss,
            "infonce_acc": avg_acc,
            "lr": scheduler.get_last_lr(),
            "epoch_time": elapsed,
        })
        logger.info(
            f"epoch {epoch} done | loss {avg_loss:.4f} | acc {avg_acc:.3f} "
            f"| {elapsed:.1f}s")

        save_checkpoint(output_dir / "ckpt_last.pt", model, optimizer,
                        scheduler, scaler, epoch, config, mean, std)
        if (epoch + 1) % config["save_interval"] == 0 or epoch + 1 == epochs:
            save_checkpoint(output_dir / f"ckpt_ep{epoch + 1:03d}.pt", model,
                            optimizer, scheduler, scaler, epoch, config, mean, std)

    torch.save(
        {"encoder_state": model.encoder.state_dict(), "config": config,
         "mean": mean, "std": std},
        output_dir / "encoder_final.pt")
    logger.info("training complete")
    logger.close()


if __name__ == "__main__":
    main()
