import sys
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.moco import SplitBatchNorm, build_moco_model, convert_splitbn
from models.resnet import resnet18_custom


def test_forward_shapes():
    torch.manual_seed(0)
    model = build_moco_model(queue_size=256, bn_splits=4)
    model.train()
    v1 = torch.randn(8, 3, 32, 32)
    v2 = torch.randn(8, 3, 32, 32)
    loss, logits = model(v1, v2)
    assert loss.dim() == 0 and torch.isfinite(loss)
    assert logits.shape == (8, 1 + 256)
    print(f"  [A] loss scalar {loss.item():.4f}, logits {tuple(logits.shape)}")


def test_queue_enqueue():
    torch.manual_seed(0)
    model = build_moco_model(queue_size=256, bn_splits=4)
    model.train()
    before = model.queue.clone()
    ptr0 = int(model.queue_ptr)
    v1 = torch.randn(8, 3, 32, 32)
    v2 = torch.randn(8, 3, 32, 32)
    model(v1, v2)
    assert int(model.queue_ptr) == (ptr0 + 8) % 256
    changed = (model.queue[:, ptr0:ptr0 + 8] != before[:, ptr0:ptr0 + 8]).any()
    assert changed
    norms = model.queue.norm(dim=0)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)
    print(f"  [B] ptr {ptr0}->{int(model.queue_ptr)}, keys normalised & enqueued")


def test_momentum_update():
    torch.manual_seed(0)
    model = build_moco_model(queue_size=64, bn_splits=1, momentum=0.9)
    with torch.no_grad():
        for p in model.encoder.parameters():
            p.add_(torch.ones_like(p))
    before = [pk.clone() for pk in model.encoder_k.parameters()]
    model._momentum_update()
    moved = any(not torch.allclose(b, pk) for b, pk in
                zip(before, model.encoder_k.parameters()))
    assert moved
    for pk in model.encoder_k.parameters():
        assert not pk.requires_grad
        assert torch.isfinite(pk).all()
    print("  [C] key encoder tracks query (EMA) and stays frozen")


def test_splitbn_eval_matches_bn():
    torch.manual_seed(0)
    bn = nn.BatchNorm2d(4)
    bn.running_mean.normal_()
    bn.running_var.uniform_(0.5, 1.5)
    sbn = SplitBatchNorm(4, 4)
    sbn.load_state_dict(bn.state_dict())
    bn.eval()
    sbn.eval()
    x = torch.randn(8, 4, 6, 6)
    assert torch.allclose(bn(x), sbn(x), atol=1e-5)
    sbn.train()
    out = sbn(torch.randn(8, 4, 6, 6))
    assert torch.isfinite(out).all()
    print("  [D] SplitBatchNorm == BatchNorm2d in eval; finite in train")


def test_encoder_loads_into_plain_resnet():
    model = build_moco_model(zero_init_residual=True, queue_size=256, bn_splits=8)
    plain = resnet18_custom(zero_init_residual=True)
    plain.load_state_dict(model.encoder.state_dict(), strict=True)
    x = torch.randn(2, 3, 128, 128)
    plain.eval()
    feats = plain(x)
    assert feats.shape == (2, 512)
    print("  [E] query encoder_state loads into plain-BN resnet18 (probe/test ok)")


def test_optimizer_step_runs():
    torch.manual_seed(0)
    model = build_moco_model(queue_size=256, bn_splits=4)
    model.train()
    opt = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad], lr=0.03, momentum=0.9)
    v1 = torch.randn(8, 3, 32, 32)
    v2 = torch.randn(8, 3, 32, 32)
    loss, _ = model(v1, v2)
    opt.zero_grad()
    loss.backward()
    opt.step()
    for p in model.encoder_k.parameters():
        assert p.grad is None
    print(f"  [F] backward/step runs, key encoder gets no gradient")


def main():
    tests = [
        ("Test A - forward shapes", test_forward_shapes),
        ("Test B - queue enqueue", test_queue_enqueue),
        ("Test C - momentum update", test_momentum_update),
        ("Test D - splitbn vs bn", test_splitbn_eval_matches_bn),
        ("Test E - encoder load compat", test_encoder_loads_into_plain_resnet),
        ("Test F - optimizer step", test_optimizer_step_runs),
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
