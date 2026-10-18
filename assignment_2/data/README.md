# Data layer: SimCLR two-view loader (from scratch)

Produces the input for self-supervised pretraining on `unlabelled_data` (~25,000
flat PNGs). Every augmentation is implemented **from scratch** — PyTorch tensor
math + PIL only, **no torchvision**.

## Files

| File | Purpose |
|------|---------|
| `data/transforms.py` | From-scratch SimCLR augmentations + `SimCLRTransform` / `TwoViewTransform`. |
| `data/simclr_dataset.py` | `UnlabelledImageDataset` + `build_simclr_dataloader(...)`. |
| `data/stats.py` | Per-channel mean/std computed from the dataset, cached to JSON. |
| `scripts/check_simclr_loader.py` | Sanity + visual check (saves a view-pair grid). |
| `tests/test_simclr_data.py` | Synthetic-image tests (no dataset needed). |

## Augmentation pipeline & rationale

Two **independent** views are drawn per image (the SimCLR positive pair). Per view:

1. **RandomResizedCrop** `scale=(0.2, 1.0)` — the single most important SimCLR
   augmentation; forces invariance to scale/position and prevents the encoder
   from solving the task via trivial low-level cues.
2. **RandomHorizontalFlip** `p=0.5`.
3. **ColorJitter** `(0.4, 0.4, 0.4, 0.1)`, `p=0.8` — strong colour distortion is
   essential in SimCLR; without it the network cheats using colour histograms.
   Brightness/contrast/saturation/hue applied in random order (hue via a
   from-scratch `rgb↔hsv`).
4. **RandomGrayscale** `p=0.2` — complements colour jitter.
5. **GaussianBlur** `p=0.5`, kernel ≈ 10% of the image — depthwise separable
   `F.conv2d` with a Gaussian kernel, `sigma ~ U(0.1, 2.0)`.
6. **Normalize** — per-channel stats from `data/stats.py` (computed on the
   unlabelled set; no external/ImageNet constants).

## Usage

```python
from data.simclr_dataset import build_simclr_dataloader

loader = build_simclr_dataloader(
    root="/path/to/dataset/unlabelled_data",
    image_size=128,     # 128 (Exp A) or 160 (Exp B) -- the comparison knob
    batch_size=256,
    num_workers=8,
)
for view1, view2 in loader:        # each [B, 3, image_size, image_size]
    ...
```

`image_size` is the **only** difference between the two variants under
comparison (same resnet18 backbone). `drop_last=True` by default because the
contrastive loss needs fixed-size batches. `mean`/`std` are auto-loaded from the
JSON cache or computed on first use.

## Running checks

```bash
# Augmentation unit tests (no dataset required)
python tests/test_simclr_data.py

# Visual + shape sanity against the real data (saves simclr_pairs.jpg)
python scripts/check_simclr_loader.py \
    --data-root "/path/to/dataset/unlabelled_data" --image-size 128 --batch-size 64
python scripts/check_simclr_loader.py \
    --data-root "/path/to/dataset/unlabelled_data" --image-size 160 --batch-size 64

# Compute/cache normalisation stats explicitly
python data/stats.py --data-root "/path/to/dataset/unlabelled_data" --image-size 128
```

> Scope: this is the data layer only. NT-Xent loss, projection head, the training
> loop, and the A-vs-B comparison run come in later rounds.
