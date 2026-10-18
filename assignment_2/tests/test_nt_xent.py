import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from losses.nt_xent import NTXentLoss
from models.projection_head import ProjectionHead


def reference_nt_xent(z1, z2, temperature):
    batch_size = z1.shape[0]
    z = F.normalize(torch.cat([z1, z2], dim=0), dim=1)
    n = 2 * batch_size
    sim = torch.matmul(z, z.t()) / temperature

    total = 0.0
    for i in range(n):
        pos = i + batch_size if i < batch_size else i - batch_size
        logits = torch.cat([sim[i, :i], sim[i, i + 1:]])
        pos_idx = pos - 1 if pos > i else pos
        total += -(sim[i, pos] - torch.logsumexp(logits, dim=0))
    return total / n


def test_matches_reference():
    torch.manual_seed(0)
    z1 = torch.randn(4, 8)
    z2 = torch.randn(4, 8)
    loss = NTXentLoss(temperature=0.5)(z1, z2)
    ref = reference_nt_xent(z1, z2, 0.5)
    assert torch.allclose(loss, ref, atol=1e-5), f"{loss.item()} vs {ref.item()}"
    print(f"  [A] matches reference ({loss.item():.5f})")


def test_finite_and_scalar():
    z1 = torch.randn(16, 32)
    z2 = torch.randn(16, 32)
    loss = NTXentLoss()(z1, z2)
    assert loss.dim() == 0
    assert torch.isfinite(loss)
    print(f"  [B] scalar and finite ({loss.item():.5f})")


def test_symmetry():
    torch.manual_seed(1)
    z1 = torch.randn(8, 16)
    z2 = torch.randn(8, 16)
    loss_fn = NTXentLoss(temperature=0.3)
    assert torch.allclose(loss_fn(z1, z2), loss_fn(z2, z1), atol=1e-6)
    print("  [C] symmetric in z1, z2")


def test_gradient_flow():
    z1 = torch.randn(8, 16, requires_grad=True)
    z2 = torch.randn(8, 16, requires_grad=True)
    loss = NTXentLoss()(z1, z2)
    loss.backward()
    assert z1.grad is not None and torch.isfinite(z1.grad).all()
    assert z2.grad is not None and torch.isfinite(z2.grad).all()
    print("  [D] gradients flow to both views")


def test_aligned_lower_than_random():
    batch_size, dim = 8, 32
    base = F.normalize(torch.randn(batch_size, dim), dim=1)
    aligned = NTXentLoss()(base.clone(), base.clone())

    torch.manual_seed(2)
    r1 = torch.randn(batch_size, dim)
    r2 = torch.randn(batch_size, dim)
    random_loss = NTXentLoss()(r1, r2)

    assert aligned < random_loss
    print(f"  [E] aligned {aligned.item():.4f} < random {random_loss.item():.4f}")


def test_projection_head():
    head = ProjectionHead(in_dim=512, hidden_dim=512, out_dim=128)
    x = torch.randn(4, 512)
    out = head(x)
    assert out.shape == (4, 128)
    out.mean().backward()
    assert all(p.grad is not None for p in head.parameters())
    print("  [F] projection head 512 -> 128, grads OK")


def main():
    tests = [
        ("Test A - reference match", test_matches_reference),
        ("Test B - scalar/finite", test_finite_and_scalar),
        ("Test C - symmetry", test_symmetry),
        ("Test D - gradient flow", test_gradient_flow),
        ("Test E - aligned < random", test_aligned_lower_than_random),
        ("Test F - projection head", test_projection_head),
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
