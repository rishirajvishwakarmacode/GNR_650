"""Pack the curated dataset to 128 px arrays and train the BPE tokenizer.

    python -m t2i.prepare --config configs/t2i_unet128.json

CPU only (login node is fine). Writes into cfg["packed_dir"]:
    train_images.npy, val_images.npy, *_meta.jsonl, tokenizer.json, prepare_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "t2i"

from .data import CAPTION_TYPES, all_caption_texts, pack, read_meta
from .tokenizer import TextTokenizer, train_tokenizer

REPO = Path(__file__).resolve().parent.parent


def prepare(cfg, workers=8, log=print):
    packed = Path(cfg["packed_dir"])
    if not (packed / "val_meta.jsonl").exists():
        pack(cfg["dataset_dir"], packed, cfg["res"], workers=workers, log=log)
    else:
        log(f"[prepare] {packed} already packed (delete it to repack)")
    meta = read_meta(packed / "train_meta.jsonl")
    tok_path = packed / "tokenizer.json"
    train_tokenizer(list(all_caption_texts(meta)), cfg["tokenizer"]["vocab_size"], tok_path)
    tok = TextTokenizer(tok_path, cfg["text"]["max_len"])

    lens = {t: [] for t in CAPTION_TYPES}
    for r in meta:
        for t in CAPTION_TYPES:
            v = r["captions"].get(t)
            for s in ([v] if isinstance(v, str) else v or []):
                if s:
                    lens[t].append(len(tok.ids(s)))
    prompts_file = REPO / cfg.get("prompts_file", "prompts/ta_style_prompts.txt")
    prompts = [p.strip() for p in prompts_file.read_text(encoding="utf-8").splitlines()
               if p.strip() and not p.startswith("#")] if prompts_file.exists() else []
    report = {
        "vocab_size": tok.vocab_size,
        "max_len": tok.max_len,
        "tokens_per_caption": {t: {"mean": round(float(np.mean(v)), 1), "p95": int(np.percentile(v, 95)),
                                   "truncated_frac": round(float(np.mean([n >= tok.max_len for n in v])), 4)}
                               for t, v in lens.items() if v},
        "prompt_unk_rate": round(tok.unk_rate(prompts), 4),
        "example": {p: tok.tok.encode(p).tokens for p in prompts[:3]},
    }
    (packed / "prepare_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    log(json.dumps(report, indent=1))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    prepare(json.loads(Path(args.config).read_text(encoding="utf-8")), args.workers)


if __name__ == "__main__":
    main()
