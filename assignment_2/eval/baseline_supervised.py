import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.labelled_dataset import (
    EvalTransform,
    LabelledImageDataset,
    SupervisedTrainTransform,
    stratified_split,
)
from data.stats import load_or_compute_stats
from models.resnet import resnet18_custom, resnet34_custom
from models.model_stats import count_parameters, format_count
from utility.schedulers import CosineWarmupScheduler


def build_encoder(name):
    name = name.lower()
    if name in ("resnet18", "resnet18_custom"):
        return resnet18_custom()
    if name in ("resnet34", "resnet34_custom"):
        return resnet34_custom()
    raise ValueError(f"unknown encoder '{name}'")


class SupervisedClassifier(nn.Module):
    def __init__(self, encoder, num_classes):
        super().__init__()
        self.encoder = encoder
        self.fc = nn.Linear(encoder.feature_dim, num_classes)

    def forward(self, x):
        return self.fc(self.encoder(x))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.numel()
    return correct / max(1, total)


def main():
    parser = argparse.ArgumentParser(description="Supervised-from-scratch baseline.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--encoder", default="resnet18")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    set_seed(args.seed)

    mean, std = load_or_compute_stats(
        args.data_root, image_size=args.image_size,
        cache_path="data/norm_stats_labelled.json")

    train_tf = SupervisedTrainTransform(args.image_size, mean, std)
    eval_tf = EvalTransform(args.image_size, mean, std)
    train_ds = LabelledImageDataset(args.data_root, transform=train_tf)
    val_ds = LabelledImageDataset(args.data_root, transform=eval_tf)

    train_idx, val_idx = stratified_split(
        train_ds.targets, val_frac=args.val_frac, seed=args.seed)
    num_classes = train_ds.num_classes

    pin = device.type == "cuda"
    train_loader = DataLoader(
        Subset(train_ds, train_idx), batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin, drop_last=True)
    val_loader = DataLoader(
        Subset(val_ds, val_idx), batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin)

    model = SupervisedClassifier(build_encoder(args.encoder), num_classes).to(device)
    total, trainable = count_parameters(model)
    print(f"params total {format_count(total)} trainable {format_count(trainable)}")

    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.lr, momentum=args.momentum,
        weight_decay=args.weight_decay, nesterov=True)
    steps_per_epoch = len(train_loader)
    scheduler = CosineWarmupScheduler(
        optimizer, base_lr=args.lr,
        warmup_steps=args.warmup_epochs * steps_per_epoch,
        total_steps=args.epochs * steps_per_epoch)
    criterion = nn.CrossEntropyLoss()

    t0 = time.time()
    best_val = 0.0
    for epoch in range(args.epochs):
        model.train()
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            loss = criterion(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()

        val_acc = evaluate(model, val_loader, device)
        best_val = max(best_val, val_acc)
        print(f"epoch {epoch} loss {loss.item():.4f} val_acc {val_acc:.4f} "
              f"best {best_val:.4f}")

    result = {
        "experiment": f"baseline_{args.encoder}_{args.image_size}",
        "best_val_acc": best_val,
        "num_classes": num_classes,
        "image_size": args.image_size,
        "train_size": len(train_idx),
        "val_size": len(val_idx),
        "elapsed": time.time() - t0,
    }
    print(json.dumps(result, indent=2))
    if args.output is not None:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
