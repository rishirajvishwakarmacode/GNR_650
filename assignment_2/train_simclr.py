import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.amp import GradScaler, autocast

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.simclr_dataset import build_simclr_dataloader
from data.stats import load_or_compute_stats
from losses.contrastive import build_contrastive_loss
from models.simclr import build_simclr_model
from models.model_stats import count_parameters, format_count
from utility.logging import AverageMeter, RunLogger
from utility.optim import build_optimizer
from utility.schedulers import CosineWarmupScheduler
from utility.workers import cap_workers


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


def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler,
                    device, amp, log_interval, logger, epoch, epochs):
    model.train()
    loss_meter = AverageMeter()
    data_time = AverageMeter()
    batch_time = AverageMeter()

    end = time.time()
    for step, (view1, view2) in enumerate(loader):
        data_time.update(time.time() - end)

        batch_size = view1.shape[0]
        images = torch.cat([view1, view2], dim=0).to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast("cuda", enabled=amp):
            _, projections = model(images)
            z1, z2 = projections[:batch_size], projections[batch_size:]
            loss = criterion(z1, z2)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        lr = scheduler.step()

        loss_meter.update(loss.item(), batch_size)
        batch_time.update(time.time() - end)
        end = time.time()

        if step % log_interval == 0:
            logger.info(
                f"epoch {epoch}/{epochs} step {step}/{len(loader)} "
                f"loss {loss_meter.val:.4f} (avg {loss_meter.avg:.4f}) "
                f"lr {lr:.4f} data {data_time.avg:.3f}s batch {batch_time.avg:.3f}s"
            )

    return loss_meter.avg


def main():
    parser = argparse.ArgumentParser(description="SimCLR pretraining.")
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
    logger.info(f"dataset {len(loader.dataset)} images | {len(loader)} batches | "
                f"workers {cap_workers(config['num_workers'])}")

    model = build_simclr_model(
        encoder_name=config["encoder"],
        proj_hidden_dim=config["proj_hidden_dim"],
        proj_out_dim=config["proj_out_dim"],
        zero_init_residual=config["zero_init_residual"],
        stem=config.get("stem", "cifar"),
        proj_layers=config.get("proj_layers", 2),
        proj_bn_out=config.get("proj_bn_out", False),
        proj_init=config.get("proj_init", "kaiming"),
    ).to(device)
    logger.info(f"encoder {config['encoder']} | stem {config.get('stem', 'cifar')}")
    logger.info(f"projection head layers {config.get('proj_layers', 2)} | "
                f"bn_out {config.get('proj_bn_out', False)} | "
                f"init {config.get('proj_init', 'kaiming')}")

    total, trainable = count_parameters(model)
    enc_total, _ = count_parameters(model.encoder)
    logger.info(
        f"params total {format_count(total)} trainable {format_count(trainable)} "
        f"encoder {format_count(enc_total)}")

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
    scaler = GradScaler("cuda", enabled=amp)
    criterion = build_contrastive_loss(config)
    logger.info(f"loss {config.get('loss', 'ntxent')} | temperature {config['temperature']}")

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
        avg_loss = train_one_epoch(
            model, loader, criterion, optimizer, scheduler, scaler,
            device, amp, config["log_interval"], logger, epoch, epochs)
        elapsed = time.time() - epoch_start

        logger.log_metrics({
            "epoch": epoch,
            "loss": avg_loss,
            "lr": scheduler.get_last_lr(),
            "epoch_time": elapsed,
        })
        logger.info(f"epoch {epoch} done | loss {avg_loss:.4f} | {elapsed:.1f}s")

        save_checkpoint(output_dir / "ckpt_last.pt", model, optimizer,
                        scheduler, scaler, epoch, config, mean, std)
        if (epoch + 1) % config["save_interval"] == 0 or epoch + 1 == epochs:
            save_checkpoint(output_dir / f"ckpt_ep{epoch + 1:03d}.pt", model,
                            optimizer, scheduler, scaler, epoch, config, mean, std)

    torch.save(
        {"encoder_state": model.encoder.state_dict(),
         "head_state": model.projection_head.state_dict(), "config": config,
         "mean": mean, "std": std},
        output_dir / "encoder_final.pt")
    logger.info("training complete")
    logger.close()


if __name__ == "__main__":
    main()
