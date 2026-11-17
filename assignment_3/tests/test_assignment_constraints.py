"""Fast checks for the assignment's architectural and training constraints.

Runtime latency requires a real exported checkpoint and GPU; use
tests/verify_assignment_constraints.py for that check.
"""

import json
from pathlib import Path

import torch

from curation_helpers import REPO_ROOT
from curation_helpers import run_all
from t2i.flow import loss_weights, sample_t
from t2i.model import build_model, param_breakdown


def _config():
    return json.loads((REPO_ROOT / "configs" / "t2i_unet128.json").read_text(encoding="utf-8"))


def test_strict_parameter_limit_and_local_architecture():
    cfg = _config()
    breakdown = param_breakdown(build_model(cfg, cfg["tokenizer"]["vocab_size"]))
    assert breakdown["total"] < 50_000_000, (
        f"assignment requires parameters < 50,000,000; got {breakdown['total']:,}"
    )
    assert breakdown["text_encoder"] > 0
    assert breakdown["unet"] > 0

    # A source-level guard against accidentally introducing an external
    # pretrained backbone. Strict state-dict validation happens when Generator
    # loads the exported checkpoint.
    source = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((REPO_ROOT / "t2i").glob("*.py"))
    )
    forbidden = ("from_pretrained(", "load_state_dict_from_url(", "hf_hub_download(")
    assert not any(token in source for token in forbidden), (
        "the trainable text-to-image implementation must be trained from scratch"
    )


def test_training_features_and_edm_objective_are_configured():
    cfg = _config()
    train = cfg["train"]
    assert 0 < train["p_uncond"] < 1, "classifier-free guidance needs unconditional-caption dropout"
    assert train["ema_decays"] and all(0 < decay < 1 for decay in train["ema_decays"])
    assert cfg["sample"]["steps"] > 0

    generator = torch.Generator().manual_seed(7)
    t = sample_t(
        2048, torch.device("cpu"), distribution="edm_lognormal",
        path="linear", shift=1.0, edm_p_mean=-1.2, edm_p_std=1.2,
        generator=generator,
    )
    weights = loss_weights(t, path="linear", weighting="edm", edm_sigma_data=0.5)
    assert torch.isfinite(t).all() and torch.all((t > 0) & (t < 1))
    assert torch.isfinite(weights).all() and torch.all(weights > 0)
    sigma = t / (1 - t)
    assert abs(float(torch.log(sigma).mean()) - (-1.2)) < 0.1


if __name__ == "__main__":
    raise SystemExit(run_all(dict(globals())))
