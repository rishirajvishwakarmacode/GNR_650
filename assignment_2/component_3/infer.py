"""
Component 3 inference: classify known classes (0..K-1) and flag unknowns as K.

Invoked through assignment_2/test.py exactly as the grader runs it:

    python test.py --test-csv <abs path to test.csv> --output-path <abs output dir>

Reads `id,file_path` rows, loads the self-contained bundle
(component_3/artifacts_r34/ood_bundle.pt, the ResNet-34 submission built by
component_3/build_submission_r34.py), and writes <output-path>/predictions.csv with
`id,file_path,label`. Every input row yields exactly one output row; an unreadable image
is labelled K (unknown) instead of crashing.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from component_3.ood import SCORERS, calibrate_threshold, compute_scores, standardize
from data.labelled_dataset import EvalTransform
from eval.linear_probe import build_feature_model
from utility.workers import cap_workers

DEFAULT_BUNDLE = REPO_ROOT / "component_3" / "artifacts_r34" / "ood_bundle.pt"


class TestCSVDataset(Dataset):
    def __init__(self, paths, transform, image_size):
        self.paths = paths
        self.transform = transform
        self.image_size = image_size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        try:
            with Image.open(self.paths[index].strip()) as img:
                tensor = self.transform(img.convert("RGB"))
            return index, tensor, True
        except Exception:
            return index, torch.zeros(3, self.image_size, self.image_size), False


def read_test_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.reader(f) if r and any(cell.strip() for cell in r)]
    if not rows:
        return [], []
    header = [h.strip().lower() for h in rows[0]]
    if "id" in header and "file_path" in header:
        i_id, i_path = header.index("id"), header.index("file_path")
        body = rows[1:]
    else:
        i_id, i_path = 0, 1
        body = rows
    return [r[i_id] for r in body], [r[i_path] for r in body]


def write_predictions(output_dir, ids, paths, labels):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / "predictions.csv"
    with open(out_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "file_path", "label"])
        for row_id, path, label in zip(ids, paths, labels):
            writer.writerow([row_id, path, int(label)])
    return out_file


def linear_from_state(state, device):
    layer = nn.Linear(state["weight"].shape[1], state["weight"].shape[0])
    layer.load_state_dict(state)
    return layer.eval().to(device)


def load_bundle(path, device):
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    ckpt = {"config": bundle["encoder_config"], "encoder_state": bundle["encoder_state"]}
    if bundle.get("head_state") is not None:
        ckpt["head_state"] = bundle["head_state"]
    encoder = build_feature_model(ckpt, bundle.get("feature_layer", "encoder")).to(device)
    probe = linear_from_state(bundle["probe_state"], device)
    ood_state = bundle.get("ood_probe_state")
    ood_probe = linear_from_state(ood_state, device) if ood_state is not None else probe
    return bundle, encoder, probe, ood_probe


def resolve_threshold(bundle, scorer, quantile, threshold):
    if threshold is not None:
        return float(threshold)
    if quantile is not None:
        return calibrate_threshold(bundle["oof_known_scores"][scorer], quantile)
    return float(bundle["thresholds"][scorer])


@torch.inference_mode()
def predict(bundle, encoder, probe, ood_probe, loader, n, device, scorer, threshold):
    unknown = int(bundle["unknown_label"])
    mu = bundle["mu"].to(device)
    sigma = bundle["sigma"].to(device)
    centroids = bundle["centroids"].to(device)
    energy_t = float(bundle["energy_t"])
    labels = torch.full((n,), unknown, dtype=torch.long)
    failed = 0
    for index, images, ok in loader:
        feats = encoder(images.to(device, non_blocking=True)).float()
        feats_std = standardize(feats, mu, sigma)
        logits = probe(feats_std)
        scores = compute_scores(feats_std, ood_probe(feats_std), centroids, energy_t)[scorer]
        preds = logits.argmax(dim=1)
        preds[scores > threshold] = unknown
        preds = preds.cpu()
        preds[~ok] = unknown
        failed += int((~ok).sum())
        labels[index] = preds
    return labels, failed


def main(argv=None):
    parser = argparse.ArgumentParser(description="Component 3 test-time inference.")
    parser.add_argument("--test-csv", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--bundle", default=str(DEFAULT_BUNDLE))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--scorer", default=None, choices=SCORERS)
    parser.add_argument("--quantile", type=float, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args(argv)

    t0 = time.time()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    bundle, encoder, probe, ood_probe = load_bundle(args.bundle, device)
    scorer = args.scorer or bundle["scorer"]
    threshold = resolve_threshold(bundle, scorer, args.quantile, args.threshold)

    ids, paths = read_test_csv(args.test_csv)
    n = len(ids)
    image_size = int(bundle["image_size"])
    dataset = TestCSVDataset(paths, EvalTransform(image_size, bundle["mean"], bundle["std"]),
                             image_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=cap_workers(args.num_workers),
                        pin_memory=(device.type == "cuda"))

    if n > 0:
        labels, failed = predict(bundle, encoder, probe, ood_probe, loader, n, device, scorer,
                                 threshold)
    else:
        labels, failed = torch.empty(0, dtype=torch.long), 0

    out_file = write_predictions(args.output_path, ids, paths, labels.tolist())
    unknown = int(bundle["unknown_label"])
    n_unknown = int((labels == unknown).sum()) if n else 0
    print(f"device {device} | features {bundle.get('feature_layer', 'encoder')} | "
          f"OOD probe {'separate' if ood_probe is not probe else 'shared'} | "
          f"scorer {scorer} | threshold {threshold:.4f} | "
          f"{n} images | {n_unknown} labelled unknown ({unknown}) | "
          f"{failed} unreadable | {time.time() - t0:.1f}s")
    print(f"predictions written to {out_file}")


if __name__ == "__main__":
    main()
