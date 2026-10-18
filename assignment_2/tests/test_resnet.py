"""
Correctness and gradient tests for the from-scratch ResNet backbone.

Run directly:

    python tests/test_resnet.py

Tests A-E run on CPU and must pass on any machine with PyTorch installed. Test F
(GPU smoke test) runs only when CUDA is available and is skipped cleanly
otherwise. The suite uses plain ``assert`` statements and a small runner so it
has no dependency on pytest.
"""

import sys
import time
from pathlib import Path

import torch

# Make the repository root importable when run as `python tests/test_resnet.py`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.resnet import (  # noqa: E402
    BasicBlock,
    resnet18_custom,
    resnet34_custom,
)
from models.model_stats import count_parameters, format_count  # noqa: E402


# The three experimental configurations: (name, factory, input HxW).
CONFIGS = [
    ("A: resnet18 @128", resnet18_custom, (128, 128)),
    ("B: resnet18 @160", resnet18_custom, (160, 160)),
    ("C: resnet34 @160", resnet34_custom, (160, 160)),
]


# --------------------------------------------------
# Test A: output shapes
# --------------------------------------------------
def test_output_shapes():
    for name, factory, (h, w) in CONFIGS:
        model = factory().eval()
        assert model.feature_dim == 512, f"{name}: feature_dim should be 512"
        for batch_size in (1, 4):
            x = torch.randn(batch_size, 3, h, w)
            with torch.no_grad():
                out = model(x)
            assert out.shape == (batch_size, 512), (
                f"{name}: expected [{batch_size}, 512], got {tuple(out.shape)}"
            )
    print("  [A] output shapes OK (3 configs x batch {1, 4})")


# --------------------------------------------------
# Test B: residual block dimensions
# --------------------------------------------------
def test_residual_blocks():
    # (i) equal channels, stride 1 -> identity shortcut, shape preserved.
    block = BasicBlock(64, 64, stride=1).eval()
    assert block.downsample is None, "equal-shape block should use identity shortcut"
    x = torch.randn(2, 64, 32, 32)
    out = block(x)
    assert out.shape == (2, 64, 32, 32), f"got {tuple(out.shape)}"

    # (ii) channel change, stride 1 -> projection shortcut, spatial preserved.
    block = BasicBlock(64, 128, stride=1).eval()
    assert block.downsample is not None, "channel change needs projection shortcut"
    out = block(torch.randn(2, 64, 32, 32))
    assert out.shape == (2, 128, 32, 32), f"got {tuple(out.shape)}"

    # (iii) spatial downsample, stride 2 -> projection shortcut, halved spatial.
    block = BasicBlock(64, 128, stride=2).eval()
    assert block.downsample is not None, "downsampling needs projection shortcut"
    out = block(torch.randn(2, 64, 32, 32))
    assert out.shape == (2, 128, 16, 16), f"got {tuple(out.shape)}"

    print("  [B] residual shortcuts OK (identity / channel-change / downsample)")


# --------------------------------------------------
# Test C: gradient flow
# --------------------------------------------------
def test_gradient_flow():
    model = resnet18_custom().train()
    x = torch.randn(4, 3, 128, 128)
    out = model(x)
    loss = out.mean()
    loss.backward()

    # Representative parameters spanning the depth of the network.
    checks = {
        "stem.conv": model.stem[0].weight,
        "stage1.block0.conv1": model.stage1[0].conv1.weight,
        "stage4.last.bn2": model.stage4[-1].bn2.weight,
    }
    for pname, param in checks.items():
        assert param.grad is not None, f"{pname} received no gradient"
        assert torch.isfinite(param.grad).all(), f"{pname} has non-finite grads"

    # Every trainable parameter should have a finite gradient.
    n_without_grad = sum(
        1 for p in model.parameters() if p.requires_grad and p.grad is None
    )
    assert n_without_grad == 0, f"{n_without_grad} trainable params got no grad"
    print("  [C] gradient flow OK (finite grads reach stem, mid, and final layers)")


# --------------------------------------------------
# Test D: initialisation
# --------------------------------------------------
def test_initialisation():
    # Default init: all params finite, no external weights loaded.
    model = resnet18_custom()
    for name, param in model.named_parameters():
        assert torch.isfinite(param).all(), f"{name} has non-finite init values"

    # zero_init_residual option really zeroes the last BN of each block.
    model_zi = resnet18_custom(zero_init_residual=True)
    for module in model_zi.modules():
        if isinstance(module, BasicBlock):
            assert torch.all(module.bn2.weight == 0), (
                "zero_init_residual should zero every block's bn2.weight"
            )

    # Freezing the encoder must zero the trainable count (needed for linear probe).
    for p in model.parameters():
        p.requires_grad = False
    _, trainable = count_parameters(model)
    assert trainable == 0, "frozen encoder should report 0 trainable params"

    print("  [D] initialisation OK (finite, zero-init option, freezable)")


# --------------------------------------------------
# Test E: CPU compatibility (implicit) + parameter / shape report
# --------------------------------------------------
def test_cpu_report():
    for name, factory, (h, w) in CONFIGS:
        model = factory()
        total, trainable = count_parameters(model)
        assert total == trainable, "fresh model should be fully trainable"
        shapes = model.stage_output_shapes(input_hw=(h, w))
        feat_shape = shapes[-2][1]  # avgpool output
        assert feat_shape[1] == 512
        print(
            f"  [E] {name}: params={format_count(total)} "
            f"({total:,}) | stage4={dict(shapes)['stage4']}"
        )


# --------------------------------------------------
# Test F: GPU smoke test (only when CUDA is available)
# --------------------------------------------------
def test_gpu_smoke():
    if not torch.cuda.is_available():
        print("  [F] GPU smoke test SKIPPED (CUDA not available)")
        return

    device = torch.device("cuda")
    name, factory, (h, w) = CONFIGS[-1]  # heaviest config
    batch_size = 64
    model = factory().to(device).train()

    torch.cuda.reset_peak_memory_stats(device)
    x = torch.randn(batch_size, 3, h, w, device=device)

    # Warm-up (kernel autotune / allocator) before timing.
    out = model(x)
    out.mean().backward()
    torch.cuda.synchronize(device)

    model.zero_grad(set_to_none=True)
    start = time.perf_counter()
    out = model(x)
    loss = out.mean()
    loss.backward()
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    assert torch.isfinite(loss).all()
    print(
        f"  [F] GPU smoke OK | {torch.cuda.get_device_name(device)} | "
        f"{name} | res={h}x{w} | batch={batch_size} | "
        f"fwd+bwd={elapsed * 1e3:.1f} ms | peak={peak_mb:.0f} MiB"
    )


# --------------------------------------------------
# Runner
# --------------------------------------------------
def main():
    torch.manual_seed(0)
    tests = [
        ("Test A - output shapes", test_output_shapes),
        ("Test B - residual blocks", test_residual_blocks),
        ("Test C - gradient flow", test_gradient_flow),
        ("Test D - initialisation", test_initialisation),
        ("Test E - CPU report", test_cpu_report),
        ("Test F - GPU smoke test", test_gpu_smoke),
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
