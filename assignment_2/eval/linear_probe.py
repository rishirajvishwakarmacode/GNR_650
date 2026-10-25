import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.labelled_dataset import EvalTransform, LabelledImageDataset, stratified_split
from models.resnet import resnet18_custom, resnet34_custom
from models.model_stats import count_parameters
from models.simclr import build_projection_head_from_config

FEATURE_LAYERS = ("encoder", "proj1")
from utility.workers import cap_workers


def build_encoder_from_config(config):
    name = config.get("encoder", "resnet18").lower()
    zir = config.get("zero_init_residual", False)
    stem = config.get("stem", "cifar")
    if name in ("resnet18", "resnet18_custom"):
        return resnet18_custom(zero_init_residual=zir, stem=stem)
    if name in ("resnet34", "resnet34_custom"):
        return resnet34_custom(zero_init_residual=zir, stem=stem)
    raise ValueError(f"unknown encoder '{name}'")


def _head_state(ckpt):
    if "head_state" in ckpt:
        return ckpt["head_state"]
    prefix = "projection_head."
    model_state = ckpt.get("model_state", {})
    state = {k[len(prefix):]: v for k, v in model_state.items() if k.startswith(prefix)}
    if not state:
        raise ValueError(
            "checkpoint has no projection head weights (no 'head_state' or "
            "'model_state'); use feature_layer='encoder' or a ckpt_epNNN.pt file")
    return state


def build_feature_model(ckpt, feature_layer="encoder"):
    if feature_layer not in FEATURE_LAYERS:
        raise ValueError(f"feature_layer must be one of {FEATURE_LAYERS}")
    config = ckpt["config"]
    encoder = build_encoder_from_config(config)
    encoder.load_state_dict(ckpt["encoder_state"])
    if feature_layer == "encoder":
        model = encoder
    else:
        head = build_projection_head_from_config(config, encoder.feature_dim)
        head.load_state_dict(_head_state(ckpt))
        model = nn.Sequential(encoder, head.first_block())
    for p in model.parameters():
        p.requires_grad = False
    return model.eval()


@torch.no_grad()
def extract_features(encoder, dataset, indices, device, batch_size, num_workers):
    encoder.eval()
    loader = DataLoader(
        Subset(dataset, indices), batch_size=batch_size, shuffle=False,
        num_workers=cap_workers(num_workers), pin_memory=(device.type == "cuda"))
    feats, labels = [], []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        feats.append(encoder(images).cpu())
        labels.append(targets)
    return torch.cat(feats), torch.cat(labels)


def _accuracy(logits, labels):
    return (logits.argmax(dim=1) == labels).float().mean().item()


def train_linear_classifier(train_feats, train_labels, val_feats, val_labels,
                            num_classes, epochs=100, lr=1e-3, weight_decay=0.0,
                            batch_size=256, device="cpu", seed=0,
                            standardize=True):
    device = torch.device(device)
    torch.manual_seed(seed)

    feat_dim = train_feats.shape[1]
    classifier = nn.Linear(feat_dim, num_classes).to(device)
    optimizer = torch.optim.Adam(
        classifier.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    train_feats = train_feats.to(device)
    train_labels = train_labels.to(device)
    val_feats = val_feats.to(device)
    val_labels = val_labels.to(device)

    if standardize:
        mu = train_feats.mean(dim=0, keepdim=True)
        sigma = train_feats.std(dim=0, keepdim=True).clamp_min(1e-6)
        train_feats = (train_feats - mu) / sigma
        val_feats = (val_feats - mu) / sigma

    n = train_feats.shape[0]
    best_val = 0.0
    final_train = 0.0
    for epoch in range(epochs):
        classifier.train()
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            logits = classifier(train_feats[idx])
            loss = criterion(logits, train_labels[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        classifier.eval()
        with torch.no_grad():
            final_train = _accuracy(classifier(train_feats), train_labels)
            val_acc = _accuracy(classifier(val_feats), val_labels)
        best_val = max(best_val, val_acc)

    return {"best_val_acc": best_val, "final_train_acc": final_train}


def main():
    parser = argparse.ArgumentParser(description="Frozen linear probe.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--feature-layer", default="encoder", choices=FEATURE_LAYERS)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    config = ckpt["config"]
    image_size = config["image_size"]
    mean, std = ckpt["mean"], ckpt["std"]

    encoder = build_feature_model(ckpt, args.feature_layer).to(device)

    _, trainable = count_parameters(encoder)
    assert trainable == 0

    dataset = LabelledImageDataset(
        args.data_root, transform=EvalTransform(image_size, mean, std))
    train_idx, val_idx = stratified_split(
        dataset.targets, val_frac=args.val_frac, seed=args.seed)

    t0 = time.time()
    train_feats, train_labels = extract_features(
        encoder, dataset, train_idx, device, args.batch_size, args.num_workers)
    val_feats, val_labels = extract_features(
        encoder, dataset, val_idx, device, args.batch_size, args.num_workers)

    result = train_linear_classifier(
        train_feats, train_labels, val_feats, val_labels,
        num_classes=dataset.num_classes, epochs=args.epochs, lr=args.lr,
        weight_decay=args.weight_decay, batch_size=args.batch_size,
        device=device, seed=args.seed)
    result["elapsed"] = time.time() - t0
    result["num_classes"] = dataset.num_classes
    result["image_size"] = image_size
    result["experiment"] = config.get("experiment")
    result["feature_layer"] = args.feature_layer
    result["train_size"] = len(train_idx)
    result["val_size"] = len(val_idx)

    print(json.dumps(result, indent=2))
    if args.output is not None:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
