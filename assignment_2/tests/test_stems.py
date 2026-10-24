import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.linear_probe import build_encoder_from_config
from models.resnet import resnet18_custom, resnet34_custom
from models.simclr import build_simclr_model

STAGE4_AT_128 = {"cifar": 16, "half": 8, "imagenet": 4}


def test_stage_shapes():
    for stem, side in STAGE4_AT_128.items():
        enc = resnet34_custom(stem=stem)
        shapes = dict(enc.stage_output_shapes(input_hw=(128, 128), batch_size=2))
        assert shapes["stage4"] == (2, 512, side, side), (stem, shapes["stage4"])
        enc.eval()
        with torch.no_grad():
            out = enc(torch.randn(2, 3, 128, 128))
        assert out.shape == (2, 512)
    print("  [A] resnet34 stage4 at 128px: cifar 16x16, half 8x8, imagenet 4x4")


def test_param_counts():
    counts = {s: sum(p.numel() for p in resnet34_custom(stem=s).parameters())
              for s in STAGE4_AT_128}
    assert counts["cifar"] == counts["half"]
    assert counts["imagenet"] - counts["cifar"] == (49 - 9) * 3 * 64
    print(f"  [B] params cifar=half={counts['cifar']:,} imagenet={counts['imagenet']:,}")


def test_state_dict_layout():
    cifar = resnet34_custom(stem="cifar").state_dict()
    half = resnet34_custom(stem="half").state_dict()
    imagenet = resnet34_custom(stem="imagenet").state_dict()
    assert cifar.keys() == half.keys() == imagenet.keys()
    assert all(cifar[k].shape == half[k].shape for k in cifar)
    assert imagenet["stem.0.weight"].shape == (64, 3, 7, 7)
    print("  [C] half shares cifar's state_dict layout; imagenet stem conv is 7x7")


def test_config_backward_compat():
    enc = build_encoder_from_config({"encoder": "resnet18", "zero_init_residual": True})
    assert enc.stem_type == "cifar"
    for stem in STAGE4_AT_128:
        enc = build_encoder_from_config({"encoder": "resnet34", "stem": stem})
        assert enc.stem_type == stem
    print("  [D] config without 'stem' builds cifar; explicit stems honoured")


def test_checkpoint_roundtrip():
    for stem in STAGE4_AT_128:
        model = build_simclr_model(encoder_name="resnet34", zero_init_residual=True,
                                   stem=stem)
        config = {"encoder": "resnet34", "zero_init_residual": True, "stem": stem}
        rebuilt = build_encoder_from_config(config)
        rebuilt.load_state_dict(model.encoder.state_dict(), strict=True)
        model.eval()
        rebuilt.eval()
        x = torch.randn(2, 3, 128, 128)
        with torch.no_grad():
            assert torch.allclose(model.encoder(x), rebuilt(x), atol=1e-6)
    print("  [E] encoder_state reloads via build_encoder_from_config for every stem")


def test_invalid_stem():
    try:
        resnet18_custom(stem="bogus")
    except ValueError:
        print("  [F] invalid stem rejected")
        return
    raise AssertionError("invalid stem was accepted")


def test_new_configs_build():
    for name, stem in [("simclr_r34_half_128_512", "half"),
                       ("simclr_r34_imagenet_128_2048", "imagenet")]:
        config = json.loads((REPO_ROOT / "configs" / f"{name}.json").read_text())
        model = build_simclr_model(
            encoder_name=config["encoder"],
            proj_hidden_dim=config["proj_hidden_dim"],
            proj_out_dim=config["proj_out_dim"],
            zero_init_residual=config["zero_init_residual"],
            stem=config.get("stem", "cifar"))
        assert model.encoder.stem_type == stem
        assert config["experiment"] == name
        assert config["output_dir"].endswith(name)
    print("  [G] new configs build resnet34 with the right stem and own output_dir")


def main():
    tests = [
        ("Test A - stage shapes", test_stage_shapes),
        ("Test B - param counts", test_param_counts),
        ("Test C - state_dict layout", test_state_dict_layout),
        ("Test D - config backward compat", test_config_backward_compat),
        ("Test E - checkpoint round-trip", test_checkpoint_roundtrip),
        ("Test F - invalid stem", test_invalid_stem),
        ("Test G - new configs", test_new_configs_build),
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
