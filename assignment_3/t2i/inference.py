"""Load an exported checkpoint and generate images (used by test.py and the
latency benchmark).

Exported checkpoint directory:
    config.json     model + sampling settings
    tokenizer.json  our BPE tokenizer
    model.pt        EMA weights (bf16 state dict)
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from .flow import sample, to_uint8
from .model import build_model, param_breakdown
from .tokenizer import TextTokenizer


def model_weights(obj, ema=None):
    """Plain state dict from any of the files this project saves:
    - exported model.pt: the state dict itself;
    - training milestone ema_<step>.pt / ckpt_last.pt: {"step", "ema": {decay: state}, ...}
      -> the requested EMA decay, else the slowest one;
    - {"model": state} -> the raw weights."""
    if isinstance(obj.get("ema"), dict):
        decays = obj["ema"]
        key = str(ema) if ema is not None and str(ema) in decays else max(decays, key=float)
        return decays[key], f"EMA {key} from a training checkpoint (step {obj.get('step')})"
    if isinstance(obj.get("model"), dict):
        return obj["model"], f"raw weights from a training checkpoint (step {obj.get('step')})"
    return obj, "exported weights"


class Generator:
    def __init__(self, ckpt_dir, device=None):
        ckpt_dir = Path(ckpt_dir)
        self.cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tok = TextTokenizer(ckpt_dir / "tokenizer.json", self.cfg["text"]["max_len"])
        self.model = build_model(self.cfg, self.tok.vocab_size)
        raw = torch.load(ckpt_dir / "model.pt", map_location="cpu", weights_only=True)
        state, self.weights_info = model_weights(raw, self.cfg.get("source", {}).get("ema"))
        self.model.load_state_dict({k: v.float() for k, v in state.items()})
        self.model.to(self.device).eval().requires_grad_(False)
        self.null_ids, self.null_mask = (t.to(self.device) for t in self.tok([""]))
        self.res = self.cfg["res"]

    def params(self):
        return param_breakdown(self.model)

    @torch.no_grad()
    def __call__(self, prompts, seeds, **overrides):
        """prompts: list[str], seeds: list[int] -> list of (H, W, 3) uint8 arrays.
        Each image depends only on its own prompt and seed, not on batching."""
        sc = {**self.cfg["sample"], **overrides}
        noise = torch.stack([torch.randn(3, self.res, self.res, generator=torch.Generator().manual_seed(int(s)))
                             for s in seeds])
        ids, mask = self.tok(prompts)
        x = sample(self.model, ids.to(self.device), mask.to(self.device), self.null_ids, self.null_mask,
                   steps=sc["steps"], cfg=sc["cfg"], shift=sc["shift"], size=self.res, method=sc["method"],
                   noise=noise, path=sc.get("path", "linear"),
                   time_schedule=sc.get("time_schedule", "linear"),
                   edm_rho=sc.get("edm_rho", 7.0), edm_sigma_min=sc.get("edm_sigma_min", 0.002),
                   edm_sigma_max=sc.get("edm_sigma_max", 80.0))
        return list(to_uint8(x))
