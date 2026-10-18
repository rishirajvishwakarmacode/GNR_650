# Backbone: Configurable From-Scratch ResNet

The SSL encoder for this assignment is a small-image ResNet built **only** from
standard PyTorch layers (`nn.Conv2d`, `nn.BatchNorm2d`, `nn.ReLU`) and initialised
from scratch. No pretrained weights, no `torchvision.models`, no `timm`/Hugging
Face.

## Files

| File | Purpose |
|------|---------|
| `models/resnet.py` | `BasicBlock`, `CustomResNet`, and the `resnet18_custom` / `resnet34_custom` factories. |
| `models/model_stats.py` | `count_parameters(model) -> (total, trainable)` and `format_count`. |
| `tests/test_resnet.py` | Correctness, residual, gradient, init, CPU and GPU-smoke tests. |
| `scripts/benchmark_resnet.py` | Synthetic-input throughput / memory comparison of the 3 configs. |

## Supported configurations

Resolution is a **data-preprocessing** parameter, not an architectural one — the
same encoder class handles every resolution because the final pooling is adaptive.

| Exp | Factory | Blocks | Input |
|-----|---------|--------|-------|
| A | `resnet18_custom()` | (2, 2, 2, 2) | 128 × 128 |
| B | `resnet18_custom()` | (2, 2, 2, 2) | 160 × 160 |
| C | `resnet34_custom()` | (3, 4, 6, 3) | 160 × 160 |

## Architecture & rationale

- **Stem** = single `3×3` conv (stride 1, pad 1) → BN → ReLU, with **no initial
  max-pool**. The canonical ImageNet ResNet stem (`7×7` stride-2 conv + `3×3`
  stride-2 pool) throws away 4× spatial resolution immediately; at 128–160 px
  inputs that is too aggressive, so we keep detail early.
- **Four stages**, widths `64 → 128 → 256 → 512`. Stage 1 keeps resolution;
  stages 2–4 downsample by stride 2 in their first block.
- **Basic block**: two `3×3` convs (`conv→BN→ReLU→conv→BN`), residual add, then
  ReLU. When channels change or the block downsamples, the shortcut becomes a
  `1×1` conv + BN projection; otherwise it is the identity.
- **Head**: adaptive average pool to `1×1`, flatten → **512-d feature vector**.
  There is deliberately **no classification layer** inside the backbone, so it can
  be frozen and linear-probed.

### Initialisation
- Conv: Kaiming-normal, `fan_out`, ReLU.
- BN: weight 1, bias 0.
- `zero_init_residual=True` (opt-in, default **off**): zeroes each block's final
  BN so residual branches start as identity — often helps deep/SSL training.

## Usage

```python
import torch
from models.resnet import resnet18_custom, resnet34_custom, CustomResNet

encoder = resnet18_custom()                 # Exp A / B
# encoder = resnet34_custom()               # Exp C
# encoder = CustomResNet(layers=(2, 2, 2, 2))  # explicit form

feats = encoder(torch.randn(4, 3, 128, 128))  # -> [4, 512]
print(encoder.feature_dim)                    # 512

# Freeze for linear probing:
for p in encoder.parameters():
    p.requires_grad = False
```

## Running tests and the benchmark

```bash
# Correctness/gradient tests (A–E on CPU; F runs only if CUDA is present)
python tests/test_resnet.py

# Throughput / memory comparison on synthetic inputs
python scripts/benchmark_resnet.py --batch-size 256
```

## Parameter counts

Counts are computed **programmatically** from the instantiated model — never
hard-coded. To report them:

```bash
python -c "from models.resnet import resnet18_custom, resnet34_custom; \
from models.model_stats import count_parameters, format_count; \
print('resnet18', format_count(count_parameters(resnet18_custom())[0])); \
print('resnet34', format_count(count_parameters(resnet34_custom())[0]))"
```

> Architecture selection is **not** decided here. These backbones are candidates;
> the winner is chosen later from frozen linear-probe validation accuracy after
> SimCLR training.
