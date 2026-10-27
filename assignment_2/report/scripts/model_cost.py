"""
Parameter counts and forward MAC/FLOP subtotals for the selected submission bundle.

    python report/scripts/model_cost.py
    python -B report/scripts/model_cost.py --print-only

Uses shape-only tensors and reads the architecture from the existing ResNet-34 bundle.
Counts Conv2d/Linear MACs with forward hooks and adds NCM dot products analytically.
FLOPs = 2 x MACs. Other operators are excluded, not estimated from output element counts.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

REPORT_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = REPORT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.simclr import build_simclr_model

DEFAULT_BUNDLE = REPO_ROOT / "component_3" / "artifacts_r34" / "ood_bundle.pt"


def count_macs(model, x):
    macs = {"conv": 0, "linear": 0}

    def conv_hook(m, inp, out):
        k = m.kernel_size[0] * m.kernel_size[1] * (m.in_channels // m.groups)
        macs["conv"] += out.numel() // out.shape[0] * k

    def linear_hook(m, inp, out):
        macs["linear"] += out.numel() // out.shape[0] * m.in_features

    hooks = []
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))
    try:
        with torch.inference_mode():
            model(x)
    finally:
        for h in hooks:
            h.remove()
    return macs


def params(module):
    return sum(p.numel() for p in module.parameters())


def human(n):
    if n >= 1e9:
        return f"{n / 1e9:.2f}\\,G"
    if n >= 1e6:
        return f"{n / 1e6:.2f}\\,M"
    if n >= 1e3:
        return f"{n / 1e3:.1f}\\,K"
    return str(n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--print-only", action="store_true",
                        help="print JSON to the terminal without writing generated files")
    args = parser.parse_args()
    # The bundle is produced by this repository, rather than an untrusted download.
    bundle = torch.load(args.bundle, map_location="meta", weights_only=False)
    config = bundle["encoder_config"]
    image_size = int(bundle["image_size"])
    with torch.device("meta"):
        simclr = build_simclr_model(
            encoder_name=config["encoder"],
            stem=config.get("stem", "cifar"),
            proj_hidden_dim=config.get("proj_hidden_dim", 512),
            proj_out_dim=config.get("proj_out_dim", 128),
            proj_layers=config.get("proj_layers", 2),
            proj_bn_out=config.get("proj_bn_out", False),
            proj_init=config.get("proj_init", "kaiming"),
            zero_init_residual=config.get("zero_init_residual", False),
        ).eval()
        x = torch.empty(1, 3, image_size, image_size)
    encoder, head = simclr.encoder, simclr.projection_head
    proj1 = head.first_block()
    feature_layer = bundle.get("feature_layer", "encoder")
    if feature_layer not in ("encoder", "proj1"):
        raise ValueError(f"unsupported feature layer: {feature_layer}")
    feature_model = (nn.Sequential(encoder, proj1).eval()
                     if feature_layer == "proj1" else encoder)
    probe_state = bundle["probe_state"]
    ood_state = bundle.get("ood_probe_state")
    probe_params = sum(t.numel() for t in probe_state.values())
    ood_params = sum(t.numel() for t in ood_state.values()) if ood_state else 0
    m_enc = count_macs(encoder, x)
    m_feat = count_macs(feature_model, x)
    m_ssl = count_macs(simclr, x)
    probe_macs = probe_state["weight"].numel()
    # infer.py invokes both classifiers, even if the OOD probe is shared.
    ood_macs = (ood_state or probe_state)["weight"].numel()
    ncm_macs = bundle["centroids"].numel()
    inference_macs = m_feat["conv"] + m_feat["linear"] + probe_macs + ood_macs + ncm_macs

    stats = {
        "source_bundle": str(args.bundle.resolve()),
        "encoder": config["encoder"],
        "stem": config.get("stem", "cifar"),
        "image_size": image_size,
        "batch_size_profiled": 1,
        "feature_layer": feature_layer,
        "params_encoder": params(encoder),
        "params_head": params(head),
        "params_proj1": params(proj1),
        "params_ssl_total": params(simclr),
        "params_feature_extractor": params(feature_model),
        "params_probe": probe_params,
        "params_ood_probe": ood_params,
        "params_ncm_centroids": bundle["centroids"].numel(),
        "params_inference_total": params(feature_model) + probe_params + ood_params,
        "macs_encoder": m_enc["conv"] + m_enc["linear"],
        "macs_ssl_forward": m_ssl["conv"] + m_ssl["linear"],
        "macs_inference": inference_macs,
        "macs_feature_extractor": m_feat["conv"] + m_feat["linear"],
        "macs_classification_probe": probe_macs,
        "macs_ood_probe": ood_macs,
        "macs_ncm_dot_products": ncm_macs,
        "excluded_operators": [
            "batch normalization", "activations", "pooling", "residual additions",
            "bias additions", "standardization", "normalization", "softmax",
            "logsumexp", "reductions",
        ],
        "centroids_are_trainable_parameters": False,
        "bundle_file_size_mib": args.bundle.stat().st_size / 1024 ** 2,
    }
    stats["flops_encoder"] = 2 * stats["macs_encoder"]
    stats["flops_ssl_forward"] = 2 * stats["macs_ssl_forward"]
    stats["flops_inference"] = 2 * stats["macs_inference"]
    stats["trainable_ssl"] = sum(p.numel() for p in simclr.parameters() if p.requires_grad)
    stats["trainable_probe_stage"] = stats["params_probe"] + stats["params_ood_probe"]

    print(json.dumps(stats, indent=2))
    if args.print_only:
        return
    out_dir = REPORT_DIR / "generated"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "model_cost.json").write_text(json.dumps(stats, indent=2))
    names = {
        "params_encoder": "ParamsEncoder", "params_head": "ParamsHead",
        "params_proj1": "ParamsProjOne", "params_ssl_total": "ParamsSSL",
        "params_feature_extractor": "ParamsFeatures",
        "params_probe": "ParamsProbe", "params_ood_probe": "ParamsOODProbe",
        "params_ncm_centroids": "ParamsCentroids", "params_inference_total": "ParamsInference",
        "macs_encoder": "MacsEncoder", "macs_ssl_forward": "MacsSSL",
        "macs_inference": "MacsInference", "flops_encoder": "FlopsEncoder",
        "flops_ssl_forward": "FlopsSSL", "flops_inference": "FlopsInference",
        "trainable_ssl": "TrainableSSL",
        "trainable_probe_stage": "TrainableProbe",
    }
    lines = ["% generated by report/scripts/model_cost.py -- do not edit by hand"]
    for key, macro in names.items():
        v = stats[key]
        lines.append(f"\\newcommand{{\\{macro}}}{{{v:,}}}".replace(",", "{,}"))
        lines.append(f"\\newcommand{{\\{macro}H}}{{{human(v)}}}")
    (out_dir / "model_cost.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
