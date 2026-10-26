"""
BYOL pretraining (Grill et al., NeurIPS 2020), ported from the official DeepMind recipe
(github.com/google-deepmind/deepmind-research/tree/master/byol) to this codebase.

Online network: encoder -> projector MLP -> predictor MLP. Target network: EMA copy of
encoder + projector (no gradients). Loss: symmetric normalized MSE between each view's
online prediction and the other view's target projection. No negatives.

    python train_byol.py --config configs/byol_r18_128_256_100ep.json \
        --data-root /path/to/dataset/unlabelled_data

Writes the same checkpoint layout as train_simclr.py (ckpt_last.pt, ckpt_epNNN.pt,
encoder_final.pt with encoder_state/config/mean/std), so the linear probe,
compare_checkpoints.py and Component 3 work unchanged.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.simclr_dataset import UnlabelledImageDataset
from data.stats import load_or_compute_stats
from data.transforms import AsymmetricTwoViewTransform, SimCLRTransform
from models.byol import build_byol_model, target_tau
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


def effective_lr(config):
    if config.get("lr_scaling", "linear") == "linear":
        return config["base_lr"] * config["batch_size"] / 256.0
    return config["base_lr"]


def build_byol_transform(config, mean, std):
    common = dict(image_size=config["image_size"], mean=mean, std=std,
                  crop_scale=tuple(config["crop_scale"]),
                  jitter_strength=config["jitter_strength"])
    blur_p = config.get("blur_p", [1.0, 0.1])
    solarize_p = config.get("solarize_p", [0.0, 0.2])
    view1 = SimCLRTransform(**common, blur_p=blur_p[0], solarize_p=solarize_p[0])
    view2 = SimCLRTransform(**common, blur_p=blur_p[1], solarize_p=solarize_p[1])
    return AsymmetricTwoViewTransform(view1, view2)


def build_byol_dataloader(config, mean, std):
    dataset = UnlabelledImageDataset(
        config["data_root"], transform=build_byol_transform(config, mean, std))
    num_workers = cap_workers(config["num_workers"])
    kwargs = dict(batch_size=config["batch_size"], shuffle=True, drop_last=True,
                  num_workers=num_workers, pin_memory=True)
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = config.get("prefetch_factor", 4)
    return DataLoader(dataset, **kwargs)


def build_model_from_config(config):
    return build_byol_model(
        encoder_name=config["encoder"],
        zero_init_residual=config["zero_init_residual"],
        stem=config.get("stem", "cifar"),
        proj_hidden_dim=config["proj_hidden_dim"],
        proj_out_dim=config["proj_out_dim"],
        pred_hidden_dim=config["pred_hidden_dim"],
    )


def save_checkpoint(path, model, optimizer, scheduler, scaler, epoch, global_step,
                    config, mean, std):
    torch.save({
        "epoch": epoch,
        "global_step": global_step,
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
                    global_step, total_steps, base_tau, log_interval, logger,
                    epoch, epochs):
    model.train()
    loss_meter = AverageMeter()
    data_time = AverageMeter()
    batch_time = AverageMeter()
    tau = target_tau(global_step, total_steps, base_tau)

    end = time.time()
    for step, (view1, view2) in enumerate(loader):
        data_time.update(time.time() - end)
        view1 = view1.to(device, non_blocking=True)
        view2 = view2.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast("cuda", enabled=amp):
            loss = model(view1, view2)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        lr = scheduler.step()

        global_step += 1
        tau = target_tau(global_step, total_steps, base_tau)
        model.update_target(tau)

        loss_meter.update(loss.item(), view1.shape[0])
        batch_time.update(time.time() - end)
        end = time.time()

        if step % log_interval == 0:
            logger.info(
                f"epoch {epoch}/{epochs} step {step}/{len(loader)} "
                f"loss {loss_meter.val:.4f} (avg {loss_meter.avg:.4f}) "
                f"lr {lr:.4f} tau {tau:.5f} "
                f"data {data_time.avg:.3f}s batch {batch_time.avg:.3f}s")

    return loss_meter.avg, global_step, tau


def main():
    parser = argparse.ArgumentParser(description="BYOL pretraining.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    config = load_config(args.config, {
        "data_root": args.data_root,
        "output_dir": args.output_dir,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
    })
    if config.get("method", "byol") != "byol":
        raise ValueError(f"config method is '{config.get('method')}', expected 'byol'")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    amp = bool(config.get("amp", True)) and device.type == "cuda"

    set_seed(config["seed"])

    logger = RunLogger(config["output_dir"])
    logger.save_config(config)
    logger.info(f"device {device} | amp {amp}")
    logger.info(f"config {config['experiment']} | method byol")

    mean, std = load_or_compute_stats(
        config["data_root"], image_size=config["image_size"])
    logger.info(f"norm mean {mean} std {std}")

    loader = build_byol_dataloader(config, mean, std)
    logger.info(f"dataset {len(loader.dataset)} images | {len(loader)} batches | "
                f"workers {cap_workers(config['num_workers'])}")
    logger.info(f"augmentation blur_p {config.get('blur_p', [1.0, 0.1])} | "
                f"solarize_p {config.get('solarize_p', [0.0, 0.2])}")

    model = build_model_from_config(config).to(device)
    total, trainable = count_parameters(model)
    enc_total, _ = count_parameters(model.encoder)
    logger.info(f"encoder {config['encoder']} | stem {config.get('stem', 'cifar')} | "
                f"projector {config['proj_hidden_dim']}->{config['proj_out_dim']} | "
                f"predictor {config['pred_hidden_dim']}->{config['proj_out_dim']}")
    logger.info(f"params total {format_count(total)} trainable {format_count(trainable)} "
                f"encoder {format_count(enc_total)}")

    lr = effective_lr(config)
    optimizer = build_optimizer(
        model, name=config["optimizer"], lr=lr,
        weight_decay=config["weight_decay"], momentum=config["momentum"],
        eta=config["lars_eta"])

    steps_per_epoch = len(loader)
    total_steps = config["epochs"] * steps_per_epoch
    scheduler = CosineWarmupScheduler(
        optimizer, base_lr=lr,
        warmup_steps=config["warmup_epochs"] * steps_per_epoch,
        total_steps=total_steps, final_lr=config["final_lr"])
    scaler = GradScaler("cuda", enabled=amp)
    base_tau = config["base_target_ema"]
    logger.info(f"lr {lr:.4f} (base {config['base_lr']} x batch/256, "
                f"scaling {config.get('lr_scaling', 'linear')}) | "
                f"target ema {base_tau} -> 1.0 cosine | total steps {total_steps}")

    start_epoch = 0
    global_step = 0
    if args.resume is not None and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = ckpt["epoch"] + 1
        global_step = ckpt.get("global_step", start_epoch * steps_per_epoch)
        logger.info(f"resumed from {args.resume} at epoch {start_epoch} "
                    f"(step {global_step})")

    output_dir = Path(config["output_dir"])
    epochs = config["epochs"]
    for epoch in range(start_epoch, epochs):
        epoch_start = time.time()
        avg_loss, global_step, tau = train_one_epoch(
            model, loader, optimizer, scheduler, scaler, device, amp, global_step,
            total_steps, base_tau, config["log_interval"], logger, epoch, epochs)
        elapsed = time.time() - epoch_start

        logger.log_metrics({
            "epoch": epoch,
            "loss": avg_loss,
            "lr": scheduler.get_last_lr(),
            "tau": tau,
            "epoch_time": elapsed,
        })
        logger.info(f"epoch {epoch} done | loss {avg_loss:.4f} | tau {tau:.5f} | "
                    f"{elapsed:.1f}s")

        save_checkpoint(output_dir / "ckpt_last.pt", model, optimizer, scheduler,
                        scaler, epoch, global_step, config, mean, std)
        if (epoch + 1) % config["save_interval"] == 0 or epoch + 1 == epochs:
            save_checkpoint(output_dir / f"ckpt_ep{epoch + 1:03d}.pt", model, optimizer,
                            scheduler, scaler, epoch, global_step, config, mean, std)

    torch.save(
        {"encoder_state": model.encoder.state_dict(),
         "projector_state": model.projector.state_dict(),
         "config": config, "mean": mean, "std": std},
        output_dir / "encoder_final.pt")
    logger.info("training complete")
    logger.close()


if __name__ == "__main__":
    main()
