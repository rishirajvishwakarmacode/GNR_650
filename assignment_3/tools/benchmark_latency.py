"""Per-image generation latency, measured the way the grader experiences it.

    python tools/benchmark_latency.py --checkpoint-dir checkpoints/final
    python tools/benchmark_latency.py --config configs/t2i_unet128.json   # random weights, before training

Batch size 1, warm-up first, CUDA synchronised; covers tokenise -> text
encoder -> all sampler steps (CFG batched) -> uint8. Reports median/p90/max,
peak VRAM and the parameter breakdown. Also times one batch of 16.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def random_checkpoint(config_path, tmp):
    """Export-format checkpoint with random weights (latency does not depend on weights)."""
    import shutil
    import torch
    from t2i.model import build_model
    from t2i.tokenizer import train_tokenizer
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    tok = Path(cfg["packed_dir"]) / "tokenizer.json"
    if tok.exists():
        shutil.copy2(tok, tmp / "tokenizer.json")
    else:  # stand-in vocabulary of the configured size
        words = [f"w{i}" for i in range(cfg["tokenizer"]["vocab_size"] * 2)]
        train_tokenizer(words + ["a dog sitting on a bench"] * 10, cfg["tokenizer"]["vocab_size"], tmp / "tokenizer.json", 1)
    from t2i.tokenizer import TextTokenizer
    vocab = TextTokenizer(tmp / "tokenizer.json", cfg["text"]["max_len"]).vocab_size
    model = build_model(cfg, vocab)
    torch.save({k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}, tmp / "model.pt")
    (tmp / "config.json").write_text(json.dumps({k: cfg[k] for k in ("res", "text", "unet", "sample")}), encoding="utf-8")
    from t2i.model import param_breakdown
    print(f"[random weights] params {param_breakdown(model)['total'] / 1e6:.2f}M")
    return tmp


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--checkpoint-dir")
    g.add_argument("--config")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--cfg", type=float, default=None)
    ap.add_argument("--omega", type=float, default=None)
    args = ap.parse_args(argv)

    import torch
    from t2i.inference import Generator
    tmp = None
    ckpt = args.checkpoint_dir
    if args.config:
        tmp = tempfile.TemporaryDirectory()
        ckpt = random_checkpoint(args.config, Path(tmp.name))
    gen = Generator(ckpt)
    ov = {k: v for k, v in (("steps", args.steps), ("cfg", args.cfg), ("omega", args.omega)) if v is not None}
    sc = {**gen.cfg["sample"], **ov}
    prompts = ["a dog sitting on a bench", "a dog trying to catch a ball while in air", "a dog running down the street"]
    sync = torch.cuda.synchronize if gen.device.type == "cuda" else (lambda: None)
    for i in range(args.warmup):
        gen([prompts[i % 3]], [i], **ov)
    sync()
    if gen.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(args.n):
        sync()
        t0 = time.perf_counter()
        gen([prompts[i % 3]], [1000 + i], **ov)
        sync()
        times.append(time.perf_counter() - t0)
    sync()
    t0 = time.perf_counter()
    gen([prompts[i % 3] for i in range(16)], list(range(16)), **ov)
    sync()
    batch16 = (time.perf_counter() - t0) / 16
    res = {
        "device": torch.cuda.get_device_name(0) if gen.device.type == "cuda" else "cpu",
        "torch": torch.__version__, "params_M": {k: round(v / 1e6, 2) for k, v in gen.params().items()},
        "sampler": sc, "batch1_s": {"median": round(statistics.median(times), 4),
                                    "p90": round(sorted(times)[int(0.9 * (len(times) - 1))], 4), "max": round(max(times), 4)},
        "batch16_s_per_image": round(batch16, 4),
        "peak_vram_GB": round(torch.cuda.max_memory_allocated() / 1e9, 3) if gen.device.type == "cuda" else None,
    }
    print(json.dumps(res, indent=1))
    if tmp:
        tmp.cleanup()


if __name__ == "__main__":
    main()
