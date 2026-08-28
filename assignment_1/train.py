import argparse
import os
import sys
import time

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.join(_here, "src"))

import numpy as np

from src.vit import ViT
from utility.dataloader import ImageFolderDataset, DataLoader, train_val_test_split
from utility.loss import CrossEntropyLoss
from utility.optimizer import Adam, collect_modules
from utility.lr_scheduler import WarmupCosineSchedule
from utility.checkpoint import save_checkpoint, load_checkpoint
from utility.metrics import accuracy_count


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


def evaluate(model, loader, loss_fn):
    total_loss = 0.0
    total_correct = 0
    total_seen = 0
    for images, labels in loader:
        logits = model.forward(images)
        loss = loss_fn.forward(logits, labels)
        B = labels.shape[0]
        total_loss += float(loss) * B
        total_correct += accuracy_count(logits, labels)
        total_seen += B
    return total_loss / total_seen, total_correct / total_seen


def main():
    args = parse_args()

    np.random.seed(args.seed)

    print(f"[data] loading dataset from {args.data_path}")
    ds = ImageFolderDataset(args.data_path, image_size=args.image_size)
    print(f"[data] total: {len(ds)} images, {ds.num_classes} classes")

    train_idx, val_idx, test_idx = train_val_test_split(
        ds,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        stratified=True,
        seed=args.split_seed,
    )
    print(f"[data] split: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)} "
          f"(fracs={args.train_frac}/{args.val_frac}/{args.test_frac})")

    print(f"[data] computing mean/std on train subset...")
    mean, std = ds.compute_mean_std(indices=train_idx)
    print(f"[data] mean={mean}, std={std}")
    ds.mean, ds.std = mean, std

    train_loader = DataLoader(ds, indices=train_idx, batch_size=args.batch_size,
                              shuffle=True, augment=args.augment, seed=args.seed)
    val_loader = DataLoader(ds, indices=val_idx, batch_size=args.batch_size,
                            shuffle=False, augment=False, seed=args.seed) if val_idx else None
    test_loader = DataLoader(ds, indices=test_idx, batch_size=args.batch_size,
                             shuffle=False, augment=False, seed=args.seed) if test_idx else None

    print(f"[model] building ViT: img={args.image_size} patch={args.patch_size} "
          f"embed={args.embed_dim} layers={args.num_layers} heads={args.num_heads}")
    model = ViT(
        img_size=args.image_size, patch_size=args.patch_size,
        embed_dim=args.embed_dim, num_layers=args.num_layers,
        num_heads=args.num_heads, mlp_ratio=args.mlp_ratio,
        num_classes=ds.num_classes, seed=args.seed,
    )
    loss_fn = CrossEntropyLoss()
    optimizer = Adam(collect_modules(model), lr=args.lr)

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs
    scheduler = WarmupCosineSchedule(optimizer, args.warmup_steps, total_steps, args.lr)

    start_epoch = 0
    global_step = 0
    best_val_acc = 0.0

    if args.resume:
        print(f"[ckpt] resuming from {args.resume}")
        start_epoch, global_step, prev_best = load_checkpoint(args.resume, model, optimizer)
        best_val_acc = prev_best if prev_best is not None else 0.0
        scheduler.step_count = global_step
        print(f"[ckpt] resumed at epoch={start_epoch} step={global_step} best_val_acc={best_val_acc:.4f}")

    os.makedirs(args.ckpt_dir, exist_ok=True)

    print(f"[train] {args.epochs} epochs x {steps_per_epoch} steps/epoch (total={total_steps})")

    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()
        running_loss = 0.0
        running_correct = 0
        running_seen = 0

        for step, (images, labels) in enumerate(train_loader):
            lr = scheduler.step()

            logits = model.forward(images)
            loss = loss_fn.forward(logits, labels)
            model.backward(loss_fn.backward())
            optimizer.step()
            optimizer.zero_grad()

            B = labels.shape[0]
            running_loss += float(loss) * B
            running_correct += accuracy_count(logits, labels)
            running_seen += B
            global_step += 1

            if step % args.log_every == 0:
                print(f"  epoch {epoch+1}/{args.epochs} step {step:4d}/{steps_per_epoch} "
                      f"loss={running_loss/running_seen:.4f} "
                      f"acc={running_correct/running_seen:.4f} "
                      f"lr={lr:.2e}")

        epoch_time = time.time() - epoch_start
        train_loss = running_loss / running_seen
        train_acc = running_correct / running_seen
        print(f"[epoch {epoch+1}] train_loss={train_loss:.4f} train_acc={train_acc:.4f} time={epoch_time:.1f}s")

        if val_loader:
            val_loss, val_acc = evaluate(model, val_loader, loss_fn)
            print(f"[epoch {epoch+1}] val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                save_checkpoint(
                    os.path.join(args.ckpt_dir, "best.npz"),
                    model, optimizer, epoch + 1, global_step, best_val_acc,
                )
                print(f"[ckpt] new best val_acc={val_acc:.4f} -> best.npz")

        if (epoch + 1) % args.ckpt_every == 0:
            path = os.path.join(args.ckpt_dir, f"epoch_{epoch+1}.npz")
            save_checkpoint(path, model, optimizer, epoch + 1, global_step, best_val_acc)
            print(f"[ckpt] saved {path}")

        save_checkpoint(
            os.path.join(args.ckpt_dir, "last.npz"),
            model, optimizer, epoch + 1, global_step, best_val_acc,
        )

    print(f"[done] best val_acc={best_val_acc:.4f}")

    if test_loader:
        best_path = os.path.join(args.ckpt_dir, "best.npz")
        if os.path.exists(best_path):
            print(f"[test] loading best-val checkpoint for test evaluation")
            load_checkpoint(best_path, model, optimizer)
        else:
            print(f"[test] no best.npz found, using last-epoch model")

        test_loss, test_acc = evaluate(model, test_loader, loss_fn)
        print(f"[test] loss={test_loss:.4f} acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
