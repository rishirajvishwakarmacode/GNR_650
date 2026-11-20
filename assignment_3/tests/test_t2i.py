"""Tests for the text-to-image model, training loop, export and test.py.
CPU only, tiny model, synthetic data.

    python tests/test_t2i.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from curation_helpers import REPO_ROOT, rand_image, run_all  # noqa: E402

from t2i.data import PackedDataset, action_weights, pick_caption  # noqa: E402
from t2i.flow import loss_weights, make_noisy, sample, schedule, shift_t  # noqa: E402
from t2i.model import build_model, param_breakdown  # noqa: E402

ACTIONS = ["sitting", "standing", "running", "lying", "catching a ball"]


def make_dataset(d, n=24):
    """A curated-dataset folder in the export format (metadata.jsonl + 256 px PNGs)."""
    d = Path(d)
    (d / "images").mkdir(parents=True)
    rows = []
    for i in range(n):
        rand_image(256, 256, seed=i).save(d / "images" / f"x{i:03d}.png")
        act = ACTIONS[i % len(ACTIONS)]
        rows.append({"id": f"x{i:03d}", "file": f"images/x{i:03d}.png", "split": "val" if i % 6 == 0 else "train",
                     "source": "tsinghua_dogs", "breed": "beagle",
                     "fields": {"action": act, "setting": "on a bench"},
                     "captions": {"short": [f"a dog {act} on a bench", f"a brown dog {act}"],
                                  "medium": f"a brown beagle {act} on a wooden bench in a park",
                                  "long": "", "template": f"a brown dog {act} on a bench", "human": []}})
    (d / "metadata.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return d


def tiny_config(root):
    cfg = json.loads((REPO_ROOT / "configs" / "t2i_unet128.json").read_text(encoding="utf-8"))
    root = Path(root)
    cfg.update(dataset_dir=str(root / "ds"), packed_dir=str(root / "packed"), out_dir=str(root / "run"), res=32)
    cfg["tokenizer"]["vocab_size"] = 120
    cfg["text"].update(max_len=16, dim=32, depth=1, heads=2)
    cfg["unet"].update(ch=16, mults=[1, 2], num_res=1, attn_levels=[1], head_dim=16)
    cfg["train"].update(batch_size=4, workers=0, compile=False, total_steps=6, warmup_steps=2, log_every=2,
                        val_every=3, val_images=4, sample_every=3, ckpt_every=3, keep_every=6, max_hours=1.0)
    cfg["sample"].update(steps=3)
    return cfg


def _prepared(d):
    from t2i.prepare import prepare
    make_dataset(Path(d) / "ds")
    cfg = tiny_config(d)
    prepare(cfg, workers=1, log=lambda m: None)
    return cfg


# --------------------------------------------------
def test_real_config_is_under_50M():
    cfg = json.loads((REPO_ROOT / "configs" / "t2i_unet128.json").read_text(encoding="utf-8"))
    pb = param_breakdown(build_model(cfg, cfg["tokenizer"]["vocab_size"]))
    assert pb["total"] < 50_000_000, pb
    assert pb["text_encoder"] > 0 and pb["unet"] > 0


def test_prepare_packs_and_trains_tokenizer():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        cfg = _prepared(d)
        packed = Path(cfg["packed_dir"])
        tr = np.load(packed / "train_images.npy")
        assert tr.shape == (20, 32, 32, 3) and tr.dtype == np.uint8
        assert np.load(packed / "val_images.npy").shape[0] == 4
        rep = json.loads((packed / "prepare_report.json").read_text())
        assert rep["vocab_size"] <= 120
        from t2i.tokenizer import TextTokenizer
        tok = TextTokenizer(packed / "tokenizer.json", 16)
        ids, mask = tok(["a dog sitting on a bench", "", "skateboarding " * 40])
        assert ids.shape == (3, 16) and mask[1].sum() == 2, "empty caption = [BOS][EOS]"
        assert mask[2].all(), "long text truncated to max_len"
        assert tok.unk_rate(["a dog zzqx on a bench"]) < 1.0


def test_dataset_items_and_caption_sampling():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        cfg = _prepared(d)
        ds = PackedDataset(cfg["packed_dir"], "train", cfg["data"]["caption_type_probs"])
        x, cap = ds[0]
        assert x.shape == (3, 32, 32) and -1.0 <= x.min() and x.max() <= 1.0 and isinstance(cap, str) and cap
        import random
        rng = random.Random(0)
        caps = {"short": ["s1", "s2"], "medium": "m", "long": "", "template": "t", "human": []}
        picks = [pick_caption(caps, {"short": 0.6, "medium": 0.2, "long": 0.1, "template": 0.1}, rng) for _ in range(4000)]
        frac_short = sum(p in ("s1", "s2") for p in picks) / len(picks)
        assert 0.62 < frac_short < 0.72, frac_short  # long missing -> renormalised over 0.9
        assert "" not in picks
        w = action_weights(ds.meta, 1.0)
        acts = [r["action"] for r in ds.meta]
        per_bucket = {a: w[[i for i, b in enumerate(acts) if b == a]].sum() for a in set(acts)}
        assert max(per_bucket.values()) / min(per_bucket.values()) < 1.01, "alpha=1 balances buckets"


def test_device_batches_sample_by_weight_and_flip():
    from t2i.data import DeviceBatches, read_meta
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        cfg = _prepared(d)
        meta = read_meta(Path(cfg["packed_dir"]) / "train_meta.jsonl")
        w = np.zeros(len(meta))
        w[3] = 1.0  # only image 3 may be drawn
        b = DeviceBatches(cfg["packed_dir"], "train", {"short": 1.0}, w, 8, torch.device("cpu"), hflip=True, seed=0)
        x, caps = next(b)
        assert x.shape == (8, 3, 32, 32) and x.dtype == torch.float32 and -1.0 <= x.min() and x.max() <= 1.0
        assert set(caps) <= set(meta[3]["captions"]["short"])
        ref = torch.from_numpy(np.load(Path(cfg["packed_dir"]) / "train_images.npy")[3]).permute(2, 0, 1).float() / 127.5 - 1
        flipped = [torch.allclose(xi, ref.flip(-1)) for xi in x]
        same = [torch.allclose(xi, ref) for xi in x]
        assert all(f or s for f, s in zip(flipped, same)), "each image is the original or its mirror"
        xs = torch.cat([next(b)[0] for _ in range(20)])
        n_flip = sum(torch.allclose(xi, ref.flip(-1)) for xi in xs)
        assert 40 < n_flip < 120, n_flip  # ~half of 160


def test_flow_schedule_and_sampler_shapes():
    t = torch.linspace(0, 1, 11)
    s = shift_t(t, 2.0)
    assert torch.all(s[1:] >= s[:-1]) and s[0] == 0 and s[-1] == 1 and s[5] > 0.5
    ts = schedule(5, 2.0, torch.device("cpu"))
    assert ts[0] == 1 and ts[-1] == 0
    edm_ts = schedule(5, 1.0, torch.device("cpu"), kind="edm", path="linear")
    assert len(edm_ts) == 6 and edm_ts[0] == 1 and edm_ts[-1] == 0
    assert torch.all(edm_ts[1:] <= edm_ts[:-1])
    cfg = tiny_config("/tmp")
    m = build_model(cfg, 50).eval()
    ids = torch.randint(1, 50, (2, 16))
    mask = torch.zeros(2, 16, dtype=torch.bool)
    mask[:, :5] = True
    null_ids, null_mask = torch.zeros(1, 16, dtype=torch.long), torch.zeros(1, 16, dtype=torch.bool)
    null_ids[0, :2], null_mask[0, :2] = 1, True
    x0, eps = torch.randn(4, 3, 8, 8), torch.randn(4, 3, 8, 8)
    times = torch.tensor([0.05, 0.25, 0.5, 0.95])
    for path in ("linear", "cosine"):
        xt, target = make_noisy(x0, eps, times, path)
        assert xt.shape == target.shape == x0.shape
        for weighting in ("none", "min_snr", "sigmoid", "elbo"):
            weights = loss_weights(times, path=path, weighting=weighting, normalize=True)
            assert weights.shape == times.shape and torch.isfinite(weights).all() and torch.all(weights > 0)
            assert torch.allclose(weights.mean(), torch.tensor(1.0), atol=1e-5)

    for kw in ({"cfg": 1.0}, {"cfg": 3.0, "method": "midpoint"},
               {"cfg": 3.0, "method": "heun", "time_schedule": "edm"},
               {"cfg": 1.0, "method": "rk4", "path": "cosine"}):
        x = sample(m, ids, mask, null_ids, null_mask, steps=3, size=32, **kw)
        assert x.shape == (2, 3, 32, 32) and torch.isfinite(x).all()


def test_train_resume_export_and_test_py():
    from t2i.export import export
    from t2i.inference import Generator
    from t2i.train import train
    import test as submission
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        cfg = _prepared(d)
        logs = []
        assert train(cfg, log=logs.append) == 6
        run = Path(cfg["out_dir"])
        for f in ("ckpt_last.pt", "ema_0000006.pt", "tokenizer.json", "config.json", "metrics.jsonl"):
            assert (run / f).exists(), f
        assert len(list((run / "samples").glob("step_*.png"))) >= 2
        metrics = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]
        assert any("val_loss" in m for m in metrics) and any("loss" in m for m in metrics)

        cfg["train"]["total_steps"] = 8  # resume continues from the saved step
        assert train(cfg, log=logs.append) == 8
        assert any("resumed from step 6" in l for l in logs)

        from t2i.distill import distill
        distilled = Path(d) / "distilled"
        assert distill(run, distilled, {
            "teacher_steps": 4, "student_steps": 2, "total_steps": 1,
            "batch_size": 2, "lr": 1e-4, "warmup_steps": 1,
            "log_every": 1, "ckpt_every": 1, "max_hours": 1.0,
            "t": {"weighting": "none"},
        }, log=logs.append) == 1
        distilled_cfg = json.loads((distilled / "config.json").read_text())
        assert distilled_cfg["sample"]["steps"] == 2
        assert (distilled / "ckpt_last.pt").exists()

        ck = Path(d) / "final"
        info = export(run, ck)
        assert info["source"]["step"] == 8 and (ck / "model.pt").exists()
        gen = Generator(ck, device="cpu")
        a = gen(["a dog sitting on a bench", "a dog running"], [5, 7])
        b = gen(["a dog running"], [7])
        assert a[0].shape == (32, 32, 3) and a[0].dtype == np.uint8
        assert np.array_equal(a[1], b[0]), "image depends only on its own prompt and seed"

        csv_path = Path(d) / "prompts.csv"
        csv_path.write_text('﻿id,prompt\n0,a dog sitting on a bench\n\n1,"a dog, wet, shaking off water"\n'
                            "2,a dog trying to catch a ball, while in air\n7,\n", encoding="utf-8")
        assert [p for p in submission.read_prompts(csv_path)] == [
            ("0", "a dog sitting on a bench"), ("1", "a dog, wet, shaking off water"),
            ("2", "a dog trying to catch a ball, while in air"), ("7", "")]
        out = Path(d) / "out" / "nested"
        assert submission.main(["--test-prompts", str(csv_path), "--output-dir", str(out),
                                "--checkpoint-dir", str(ck), "--batch-size", "3"]) == 0
        assert sorted(p.name for p in out.glob("*.png")) == ["image_0.png", "image_1.png", "image_2.png", "image_7.png"]
        assert Image.open(out / "image_1.png").size == (32, 32)


def test_model_weights_accepts_export_and_training_files():
    from t2i.inference import model_weights
    w1, w2 = {"a": torch.zeros(1)}, {"a": torch.ones(1)}
    assert model_weights(w1)[0] is w1, "exported state dict is used as is"
    milestone = {"step": 360000, "ema": {"0.999": w1, "0.9999": w2}, "vocab_size": 4096}
    assert model_weights(milestone)[0] is w2, "default: slowest EMA"
    assert model_weights(milestone, "0.999")[0] is w1
    assert model_weights(milestone, 0.999)[0] is w1, "decay given as a number"
    assert model_weights(milestone, "0.5")[0] is w2, "unknown decay falls back to the slowest"
    assert model_weights({"step": 5, "model": w1, "opt": {}})[0] is w1


def test_read_prompts_without_header():
    import test as submission
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        p = Path(d) / "p.csv"
        p.write_text("3,a puppy sleeping\n4,a dog swimming\n", encoding="utf-8")
        assert submission.read_prompts(p) == [("3", "a puppy sleeping"), ("4", "a dog swimming")]


if __name__ == "__main__":
    sys.exit(run_all(dict(globals())))
