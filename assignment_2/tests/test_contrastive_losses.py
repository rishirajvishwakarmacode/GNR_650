import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from losses.contrastive import DCLLoss, HCLLoss, build_contrastive_loss
from losses.nt_xent import NTXentLoss


def _views(seed=0, batch=6, dim=16):
    torch.manual_seed(seed)
    return torch.randn(batch, dim), torch.randn(batch, dim)


def reference_dcl(z1, z2, t):
    b = z1.shape[0]
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    sim = z @ z.t() / t
    total = 0.0
    for i in range(2 * b):
        p = i + b if i < b else i - b
        negs = torch.stack([sim[i, j] for j in range(2 * b) if j not in (i, p)])
        total += -sim[i, p] + torch.logsumexp(negs, dim=0)
    return total / (2 * b)


def reference_hcl(z1, z2, t, beta, tau_plus):
    b = z1.shape[0]
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    sim = z @ z.t() / t
    n = 2 * b - 2
    total = 0.0
    for i in range(2 * b):
        p = i + b if i < b else i - b
        negs = torch.stack([sim[i, j] for j in range(2 * b) if j not in (i, p)])
        imp = torch.exp(beta * negs)
        rew = (imp * negs.exp()).sum() / imp.mean()
        ng = (rew - tau_plus * n * sim[i, p].exp()) / (1 - tau_plus)
        ng = torch.clamp(ng, min=n * math.exp(-1 / t))
        total += -torch.log(sim[i, p].exp() / (sim[i, p].exp() + ng))
    return total / (2 * b)


def test_dcl_matches_reference():
    z1, z2 = _views()
    loss = DCLLoss(temperature=0.2)(z1, z2)
    ref = reference_dcl(z1, z2, 0.2)
    assert torch.allclose(loss, ref, atol=1e-5), (loss.item(), ref.item())
    print(f"  [A] DCL matches per-anchor reference ({loss.item():.5f})")


def test_dcl_below_ntxent():
    z1, z2 = _views(1)
    assert DCLLoss(0.2)(z1, z2) < NTXentLoss(0.2)(z1, z2)
    print("  [B] DCL < NT-Xent (positive removed from the denominator)")


def test_hcl_matches_reference():
    z1, z2 = _views(2)
    loss = HCLLoss(temperature=0.2, beta=1.0, tau_plus=0.02)(z1, z2)
    ref = reference_hcl(z1, z2, 0.2, 1.0, 0.02)
    assert torch.allclose(loss, ref, atol=1e-4), (loss.item(), ref.item())
    print(f"  [C] HCL matches per-anchor reference ({loss.item():.5f})")


def test_hcl_reduces_to_ntxent():
    z1, z2 = _views(3)
    hcl = HCLLoss(temperature=0.2, beta=0.0, tau_plus=0.0)(z1, z2)
    nt = NTXentLoss(0.2)(z1, z2)
    assert torch.allclose(hcl, nt, atol=1e-5), (hcl.item(), nt.item())
    print("  [D] HCL with beta=0, tau_plus=0 equals NT-Xent exactly")


def test_dclw_weights():
    z1, z2 = _views(4)
    loss = DCLLoss(temperature=0.2, weighted=True, sigma=0.5)(z1, z2)
    assert torch.isfinite(loss)
    print(f"  [E] DCLW finite ({loss.item():.5f})")


def test_gradients_and_half_precision():
    for loss_fn in (DCLLoss(0.2), DCLLoss(0.2, weighted=True), HCLLoss(0.2, 1.0, 0.02)):
        z1 = torch.randn(8, 32, requires_grad=True)
        z2 = torch.randn(8, 32, requires_grad=True)
        loss = loss_fn(z1, z2)
        loss.backward()
        assert torch.isfinite(z1.grad).all() and torch.isfinite(z2.grad).all()
        half = loss_fn(z1.detach().half(), z2.detach().half())
        assert half.dtype == torch.float32 and torch.isfinite(half)
    print("  [F] gradients flow; fp16 inputs computed in fp32")


def test_aligned_lower_than_random():
    base = torch.randn(16, 32)
    r1, r2 = torch.randn(16, 32), torch.randn(16, 32)
    for loss_fn in (DCLLoss(0.2), HCLLoss(0.2, 1.0, 0.02)):
        assert loss_fn(base, base + 0.01 * torch.randn_like(base)) < loss_fn(r1, r2)
    print("  [G] aligned views score lower than random views for DCL and HCL")


def test_factory_and_configs():
    assert isinstance(build_contrastive_loss({"temperature": 0.2}), NTXentLoss)
    assert isinstance(build_contrastive_loss({"temperature": 0.2, "loss": "dcl"}), DCLLoss)
    hcl = build_contrastive_loss({"temperature": 0.2, "loss": "hcl", "hcl_tau_plus": 0.02})
    assert isinstance(hcl, HCLLoss) and hcl.tau_plus == 0.02
    try:
        build_contrastive_loss({"temperature": 0.2, "loss": "bogus"})
        raise AssertionError("bogus loss accepted")
    except ValueError:
        pass
    for name, loss in [("simclr_r1_dcl_128_384", "dcl"), ("simclr_r2_hcl_128_384", "hcl")]:
        cfg = json.loads((REPO_ROOT / "configs" / f"{name}.json").read_text())
        assert cfg["loss"] == loss and cfg["output_dir"].endswith(name)
        assert type(build_contrastive_loss(cfg)).__name__ == {"dcl": "DCLLoss", "hcl": "HCLLoss"}[loss]
    print("  [H] factory: default ntxent (old configs unchanged), dcl/hcl configs build")


def main():
    tests = [
        ("Test A - DCL reference", test_dcl_matches_reference),
        ("Test B - DCL vs NT-Xent", test_dcl_below_ntxent),
        ("Test C - HCL reference", test_hcl_matches_reference),
        ("Test D - HCL reduces to NT-Xent", test_hcl_reduces_to_ntxent),
        ("Test E - DCLW", test_dclw_weights),
        ("Test F - gradients / fp16", test_gradients_and_half_precision),
        ("Test G - aligned < random", test_aligned_lower_than_random),
        ("Test H - factory + configs", test_factory_and_configs),
    ]
    failures = 0
    for title, fn in tests:
        print(title)
        try:
            fn()
        except AssertionError as exc:
            failures += 1
            print(f"  FAILED: {exc}")
        except Exception as exc:
            failures += 1
            print(f"  ERROR: {type(exc).__name__}: {exc}")
        print()
    if failures:
        print(f"{failures} test(s) failed.")
        sys.exit(1)
    print("All tests passed.")


if __name__ == "__main__":
    main()
