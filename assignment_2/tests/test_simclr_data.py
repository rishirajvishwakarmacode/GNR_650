"""
Tests for the from-scratch SimCLR augmentations and two-view transform.

No dataset required -- synthetic PIL images are generated in-memory, so this
suite runs anywhere PyTorch + PIL are installed. Same plain-assert runner style
as tests/test_resnet.py.

    python tests/test_simclr_data.py
"""

import random
import sys
from pathlib import Path

import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.transforms import (  # noqa: E402
    SimCLRTransform,
    TwoViewTransform,
    color_jitter,
    gaussian_blur,
    hsv_to_rgb,
    random_grayscale,
    random_resized_crop,
    rgb_to_hsv,
    to_tensor,
)


def _rand_pil(w=200, h=150, seed=0):
    """A synthetic RGB image with structure (not a flat colour)."""
    g = torch.Generator().manual_seed(seed)
    arr = (torch.rand(h, w, 3, generator=g) * 255).byte().numpy()
    return Image.fromarray(arr, mode="RGB")


# --------------------------------------------------
# Test A: two-view output shapes & dtype
# --------------------------------------------------
def test_two_view_shapes():
    img = _rand_pil()
    for size in (128, 160):
        tfm = TwoViewTransform(SimCLRTransform(image_size=size))
        v1, v2 = tfm(img)
        for v in (v1, v2):
            assert v.shape == (3, size, size), f"got {tuple(v.shape)}"
            assert v.dtype == torch.float32
            assert torch.isfinite(v).all()
    print("  [A] two-view shapes/dtype OK (128 and 160)")


# --------------------------------------------------
# Test B: the two views actually differ (stochastic aug)
# --------------------------------------------------
def test_views_differ():
    img = _rand_pil(seed=1)
    tfm = TwoViewTransform(SimCLRTransform(image_size=128))
    differ = 0
    for _ in range(5):
        v1, v2 = tfm(img)
        if not torch.allclose(v1, v2):
            differ += 1
    assert differ == 5, "views should differ on every draw"
    print("  [B] two views differ under independent augmentation")


# --------------------------------------------------
# Test C: HSV round-trip
# --------------------------------------------------
def test_hsv_roundtrip():
    x = torch.rand(3, 32, 32)
    back = hsv_to_rgb(rgb_to_hsv(x))
    max_err = (x - back).abs().max().item()
    assert max_err < 1e-4, f"rgb->hsv->rgb error too large: {max_err}"
    print(f"  [C] HSV round-trip OK (max err {max_err:.2e})")


# --------------------------------------------------
# Test D: individual ops produce valid tensors
# --------------------------------------------------
def test_ops_shapes_and_range():
    x = torch.rand(3, 64, 64)

    # color_jitter with p=1 always applies; output stays [0,1] and same shape.
    cj = color_jitter(x.clone(), p=1.0)
    assert cj.shape == x.shape
    assert cj.min() >= 0.0 and cj.max() <= 1.0

    # grayscale with p=1 -> all three channels equal.
    gs = random_grayscale(x.clone(), p=1.0)
    assert gs.shape == x.shape
    assert torch.allclose(gs[0], gs[1]) and torch.allclose(gs[1], gs[2])

    # gaussian blur with p=1 preserves shape and range.
    gb = gaussian_blur(x.clone(), kernel_size=13, sigma=1.5, p=1.0)
    assert gb.shape == x.shape
    assert torch.isfinite(gb).all()
    assert gb.min() >= -1e-4 and gb.max() <= 1.0 + 1e-4

    # random_resized_crop returns the requested size.
    cropped = random_resized_crop(_rand_pil(), size=128)
    assert cropped.size == (128, 128)

    # to_tensor returns CHW float in [0,1].
    t = to_tensor(_rand_pil(64, 64))
    assert t.shape == (3, 64, 64) and t.dtype == torch.float32
    assert t.min() >= 0.0 and t.max() <= 1.0

    print("  [D] color_jitter / grayscale / blur / crop / to_tensor OK")


# --------------------------------------------------
# Test E: determinism under a fixed seed
# --------------------------------------------------
def test_determinism():
    img = _rand_pil(seed=7)
    tfm = SimCLRTransform(image_size=128)

    random.seed(123)
    torch.manual_seed(123)
    a = tfm(img)

    random.seed(123)
    torch.manual_seed(123)
    b = tfm(img)

    assert torch.allclose(a, b), "same seed should give identical augmentation"
    print("  [E] augmentation is deterministic under a fixed seed")


def main():
    tests = [
        ("Test A - two-view shapes", test_two_view_shapes),
        ("Test B - views differ", test_views_differ),
        ("Test C - HSV round-trip", test_hsv_roundtrip),
        ("Test D - op shapes/range", test_ops_shapes_and_range),
        ("Test E - determinism", test_determinism),
    ]
    failures = 0
    for title, fn in tests:
        print(title)
        try:
            fn()
        except AssertionError as exc:
            failures += 1
            print(f"  FAILED: {exc}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"  ERROR: {type(exc).__name__}: {exc}")
        print()

    if failures:
        print(f"{failures} test(s) failed.")
        sys.exit(1)
    print("All tests passed.")


if __name__ == "__main__":
    main()
