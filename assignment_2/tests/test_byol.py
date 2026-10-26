import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.transforms import AsymmetricTwoViewTransform, SimCLRTransform, solarize
from eval.linear_probe import build_encoder_from_config
from models.byol import MLP, build_byol_model, regression_loss, target_tau
from train_byol import build_byol_transform, build_model_from_config, effective_lr
from utility.optim import build_optimizer

CONFIGS = ("byol_r18_128_256_100ep", "byol_r18_128_256_300ep")


def small_model():
    torch.manual_seed(0)
    return build_byol_model("resnet18", zero_init_residual=True,
                            proj_hidden_dim=64, proj_out_dim=32, pred_hidden_dim=64)


def test_mlp_structure():
    mlp = MLP(512, 4096, 256)
    kinds = [type(m).__name__ for m in mlp.net]
    assert kinds == ["Linear", "BatchNorm1d", "ReLU", "Linear"], kinds
    assert mlp.net[0].bias is not None and mlp.net[3].bias is None
    assert mlp(torch.randn(4, 512)).shape == (4, 256)
    print("  [A] MLP = Linear(bias) -> BN -> ReLU -> Linear(no bias), 512->4096->256")


def test_regression_loss():
    x = torch.randn(5, 16)
    assert torch.allclose(regression_loss(x, 3 * x), torch.zeros(5), atol=1e-6)
    assert torch.allclose(regression_loss(x, -x), torch.full((5,), 4.0), atol=1e-5)
    y = torch.randn(5, 16)
    cos = nn.functional.cosine_similarity(x, y, dim=-1)
    assert torch.allclose(regression_loss(x, y), 2 - 2 * cos, atol=1e-5)
    print("  [B] loss = 2 - 2*cos: same direction 0, opposite 4")


def test_target_init_and_frozen():
    model = small_model()
    for po, pt in zip(model.encoder.parameters(), model.target_encoder.parameters()):
        assert torch.equal(po, pt) and not pt.requires_grad and po.requires_grad
    opt = build_optimizer(model, name="lars", lr=1.0, weight_decay=1e-6)
    in_opt = {id(p) for g in opt.param_groups for p in g["params"]}
    assert not any(id(p) in in_opt for p in model.target_parameters())
    assert all(id(p) in in_opt for p in model.predictor.parameters())
    print("  [C] target = copy of online, frozen, excluded from LARS; predictor optimized")


def test_ema_update():
    model = small_model()
    before = [p.clone() for p in model.target_encoder.parameters()]
    with torch.no_grad():
        for p in model.encoder.parameters():
            p.add_(1.0)
    online = [p.clone() for p in model.encoder.parameters()]
    model.update_target(0.9)
    for b, o, t in zip(before, online, model.target_encoder.parameters()):
        assert torch.allclose(t, 0.9 * b + 0.1 * o, atol=1e-6)
    print("  [D] target <- tau*target + (1-tau)*online")


def test_tau_schedule():
    assert abs(target_tau(0, 1000, 0.99) - 0.99) < 1e-12
    assert abs(target_tau(1000, 1000, 0.99) - 1.0) < 1e-12
    assert abs(target_tau(500, 1000, 0.99) - 0.995) < 1e-12
    taus = [target_tau(k, 100, 0.99) for k in range(101)]
    assert all(a <= b for a, b in zip(taus, taus[1:]))
    print("  [E] tau rises 0.99 -> 1.0 on a cosine (0.995 at half-way)")


def test_forward_backward():
    model = small_model().train()
    v1, v2 = torch.randn(6, 3, 32, 32), torch.randn(6, 3, 32, 32)
    loss = model(v1, v2)
    assert loss.dim() == 0 and torch.isfinite(loss) and 0.0 <= loss.item() <= 8.0
    loss.backward()
    assert model.predictor.net[0].weight.grad is not None
    assert model.encoder.stem[0].weight.grad is not None
    assert all(p.grad is None for p in model.target_parameters())
    print(f"  [F] loss {loss.item():.3f} in [0, 8]; online gets grads, target none")


def test_symmetric():
    model = small_model().train()
    v1, v2 = torch.randn(6, 3, 32, 32), torch.randn(6, 3, 32, 32)
    a, b = model(v1, v2), model(v2, v1)
    assert torch.allclose(a, b, atol=1e-5), (a.item(), b.item())
    print("  [G] loss is symmetric in the two views")


def test_encoder_final_compatible():
    model = small_model()
    cfg = {"encoder": "resnet18", "zero_init_residual": True, "stem": "cifar"}
    enc = build_encoder_from_config(cfg)
    enc.load_state_dict(model.encoder.state_dict(), strict=True)
    print("  [H] online encoder_state loads into the probe / Component 3 encoder")


def test_transforms():
    x = torch.tensor([[[0.2, 0.5, 0.9]]]).expand(3, 1, 3).clone()
    out = solarize(x, p=1.0)
    assert torch.allclose(out[0, 0], torch.tensor([0.2, 0.5, 0.1 + 0.0]), atol=1e-6)
    assert torch.equal(solarize(x, p=0.0), x)
    assert SimCLRTransform(32).solarize_p == 0.0
    random.seed(1)
    torch.manual_seed(1)
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (40, 50, 3), dtype=np.uint8))
    a = SimCLRTransform(32)(img)
    random.seed(1)
    torch.manual_seed(1)
    b = SimCLRTransform(32, solarize_p=0.0)(img)
    assert torch.equal(a, b)
    pair = AsymmetricTwoViewTransform(SimCLRTransform(32, blur_p=1.0), SimCLRTransform(32, blur_p=0.1, solarize_p=0.2))
    v1, v2 = pair(img)
    assert v1.shape == v2.shape == (3, 32, 32)
    print("  [I] solarize inverts >= 0.5; SimCLR default unchanged; asymmetric pair OK")


def test_configs_and_train_step():
    for name in CONFIGS:
        cfg = json.loads((REPO_ROOT / "configs" / f"{name}.json").read_text())
        assert cfg["method"] == "byol" and cfg["output_dir"].endswith(name)
        assert abs(effective_lr(cfg) - 2.0) < 1e-9
        tf = build_byol_transform(cfg, [0.5] * 3, [0.25] * 3)
        assert tf.transform1.blur_p == 1.0 and tf.transform2.solarize_p == 0.2
        model = build_model_from_config(cfg).train()
        assert model.projector.net[0].out_features == 4096
        opt = build_optimizer(model, name="lars", lr=effective_lr(cfg),
                              weight_decay=cfg["weight_decay"])
        loss = model(torch.randn(4, 3, 64, 64), torch.randn(4, 3, 64, 64))
        loss.backward()
        opt.step()
        model.update_target(target_tau(1, 100, cfg["base_target_ema"]))
        assert torch.isfinite(loss)
    print("  [J] 100/300-epoch configs: lr 2.0 @ bs256, asymmetric augs, 4096-wide MLPs, step OK")


def main():
    tests = [
        ("Test A - MLP", test_mlp_structure),
        ("Test B - regression loss", test_regression_loss),
        ("Test C - target init / frozen", test_target_init_and_frozen),
        ("Test D - EMA update", test_ema_update),
        ("Test E - tau schedule", test_tau_schedule),
        ("Test F - forward/backward", test_forward_backward),
        ("Test G - symmetry", test_symmetric),
        ("Test H - encoder_final compat", test_encoder_final_compatible),
        ("Test I - transforms", test_transforms),
        ("Test J - configs + train step", test_configs_and_train_step),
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
