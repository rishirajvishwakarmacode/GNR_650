import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.linear_probe import build_feature_model
from models.projection_head import ProjectionHead
from models.simclr import build_simclr_model
from utility.optim import build_optimizer

R3_CONFIGS = ("simclr_r3_v2head_wd_128_384", "simclr_r3b_v2head_128_384")


def test_default_head_unchanged():
    head = ProjectionHead(512, 512, 128)
    keys = list(head.state_dict().keys())
    assert keys[:2] == ["net.0.weight", "net.1.weight"] and "net.3.weight" in keys
    assert [type(m).__name__ for m in head.net] == ["Linear", "BatchNorm1d", "ReLU", "Linear"]
    print("  [A] default head = old 512->512->128 layout, same state_dict keys")


def test_v2_head_structure():
    head = ProjectionHead(512, 512, 128, num_layers=3, bn_out=True, init="normal")
    kinds = [type(m).__name__ for m in head.net]
    assert kinds == ["Linear", "BatchNorm1d", "ReLU", "Linear", "BatchNorm1d", "ReLU",
                     "Linear", "BatchNorm1d"], kinds
    assert all(m.bias is None for m in head.net if isinstance(m, nn.Linear))
    out_bn = head.net[-1]
    assert not out_bn.bias.requires_grad and torch.all(out_bn.bias == 0)
    w = head.net[0].weight
    assert abs(w.std().item() - 0.01) < 0.002
    head.train()
    out = head(torch.randn(16, 512))
    assert out.shape == (16, 128)
    print("  [B] v2 head: 3x Linear(no bias)+BN, ReLU on hidden only, output BN w/o shift, N(0,0.01)")


def test_first_block():
    head = ProjectionHead(512, 512, 128, num_layers=3, bn_out=True)
    head.eval()
    x = torch.randn(4, 512)
    h1 = head.first_block()(x)
    assert h1.shape == (4, 512) and (h1 >= 0).all()
    try:
        ProjectionHead(512, 512, 128, num_layers=1).first_block()
        raise AssertionError("linear head returned a first block")
    except ValueError:
        pass
    print("  [C] first_block() = Linear-BN-ReLU (512-d, non-negative); linear head refuses")


def test_optimizer_skips_frozen_bias():
    model = build_simclr_model("resnet18", proj_layers=3, proj_bn_out=True, proj_init="normal")
    opt = build_optimizer(model, name="lars", lr=1.0, weight_decay=1e-4)
    in_opt = {id(p) for g in opt.param_groups for p in g["params"]}
    assert id(model.projection_head.net[-1].bias) not in in_opt
    assert id(model.projection_head.net[-1].weight) in in_opt
    print("  [D] LARS excludes the frozen output-BN shift, keeps its scale")


def test_feature_model_from_checkpoints():
    torch.manual_seed(0)
    cfg = {"encoder": "resnet18", "zero_init_residual": True, "stem": "cifar",
           "proj_layers": 3, "proj_bn_out": True, "proj_init": "normal"}
    model = build_simclr_model("resnet18", zero_init_residual=True, proj_layers=3,
                               proj_bn_out=True, proj_init="normal").eval()
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        expected = model.projection_head.first_block()(model.encoder(x))
    final = {"encoder_state": model.encoder.state_dict(),
             "head_state": model.projection_head.state_dict(), "config": cfg}
    epoch_ckpt = {"encoder_state": model.encoder.state_dict(),
                  "model_state": model.state_dict(), "config": cfg}
    for ckpt in (final, epoch_ckpt):
        fm = build_feature_model(ckpt, "proj1")
        with torch.no_grad():
            assert torch.allclose(fm(x), expected, atol=1e-6)
        assert not any(p.requires_grad for p in fm.parameters())
    enc = build_feature_model(final, "encoder")
    assert enc(x).shape == (2, 512)
    try:
        build_feature_model({"encoder_state": model.encoder.state_dict(), "config": cfg}, "proj1")
        raise AssertionError("proj1 built without head weights")
    except ValueError:
        pass
    print("  [E] proj1 features from encoder_final (head_state) and ckpt_ep*.pt (model_state)")


def test_old_checkpoint_proj1():
    old = build_simclr_model("resnet18", zero_init_residual=True).eval()
    ckpt = {"encoder_state": old.encoder.state_dict(), "model_state": old.state_dict(),
            "config": {"encoder": "resnet18", "zero_init_residual": True}}
    fm = build_feature_model(ckpt, "proj1")
    assert fm(torch.randn(2, 3, 32, 32)).shape == (2, 512)
    print("  [F] existing 2-layer runs: proj1 probe works from their ckpt_ep*.pt")


def test_configs():
    for name in R3_CONFIGS:
        cfg = json.loads((REPO_ROOT / "configs" / f"{name}.json").read_text())
        model = build_simclr_model(
            cfg["encoder"], cfg["proj_hidden_dim"], cfg["proj_out_dim"],
            cfg["zero_init_residual"], stem=cfg["stem"], proj_layers=cfg["proj_layers"],
            proj_bn_out=cfg["proj_bn_out"], proj_init=cfg["proj_init"])
        assert model.projection_head.num_layers == 3 and model.projection_head.bn_out
        assert cfg["output_dir"].endswith(name)
    wd = {n: json.loads((REPO_ROOT / "configs" / f"{n}.json").read_text())["weight_decay"]
          for n in R3_CONFIGS}
    assert wd == {"simclr_r3_v2head_wd_128_384": 1e-4, "simclr_r3b_v2head_128_384": 1e-6}
    print("  [G] R3 (v2 head + wd 1e-4) and R3b (v2 head only) configs build")


def main():
    tests = [
        ("Test A - default head unchanged", test_default_head_unchanged),
        ("Test B - v2 head structure", test_v2_head_structure),
        ("Test C - first block", test_first_block),
        ("Test D - optimizer param groups", test_optimizer_skips_frozen_bias),
        ("Test E - feature model from checkpoints", test_feature_model_from_checkpoints),
        ("Test F - old checkpoints", test_old_checkpoint_proj1),
        ("Test G - configs", test_configs),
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
