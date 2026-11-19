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
from t2i.flow import sample, schedule, shift_t  # noqa: E402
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
    cfg = tiny_config("/tmp")
    m = build_model(cfg, 50).eval()
    ids = torch.randint(1, 50, (2, 16))
    mask = torch.zeros(2, 16, dtype=torch.bool)
    mask[:, :5] = True
    null_ids, null_mask = torch.zeros(1, 16, dtype=torch.long), torch.zeros(1, 16, dtype=torch.bool)
    null_ids[0, :2], null_mask[0, :2] = 1, True
    for kw in ({"cfg": 1.0}, {"cfg": 3.0, "method": "heun"}):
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


# --------------------------------------------------
# improved shortcut models (t2i/shortcut.py)
# --------------------------------------------------
def tiny_ism_config(root):
    cfg = tiny_config(root)
    cfg["method"] = "ism"
    cfg["unet"].update(step_cond=True, guidance_cond=True, step_levels=7, guidance_max=3.5)
    cfg["ism"] = {"sc_frac": 0.25, "w_max": 3.5, "w_step": 0.25, "t_interval": 0.3, "target_ema": 0.95,
                  "wavelet": {"levels": 5, "hf_weight": 1.0}, "ot_pool": 2}
    cfg["train"]["ema_decays"] = [0.95, 0.999, 0.9999]
    cfg["sample"] = {"family": "shortcut", "steps": 4, "omega": 3.0, "shift": 2.0, "grid_steps": [1, 4]}
    return cfg


def test_real_ism_configs_under_50M():
    for name in ("t2i_ism128_warm.json", "t2i_ism128_scratch.json"):
        cfg = json.loads((REPO_ROOT / "configs" / name).read_text(encoding="utf-8"))
        pb = param_breakdown(build_model(cfg, cfg["tokenizer"]["vocab_size"]))
        assert pb["total"] < 50_000_000, (name, pb)
        assert cfg["ism"]["target_ema"] in cfg["train"]["ema_decays"]


def test_ism_zero_init_reproduces_base_model():
    base_cfg, ism_cfg = tiny_config("/tmp"), tiny_ism_config("/tmp")
    base = build_model(base_cfg, 50).eval()
    ism = build_model(ism_cfg, 50).eval()
    missing, unexpected = ism.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(k.startswith(("unet.d_mlp.", "unet.w_mlp.")) for k in missing) and missing
    x, t = torch.randn(3, 3, 32, 32), torch.rand(3)
    ids = torch.randint(1, 50, (3, 16))
    mask = ids != 0
    with torch.no_grad():
        ref = base(x, t, ids, mask)
        for d, w in ((None, None), (0.0, 0.0), (0.5, 3.0), (torch.tensor([1.0, 0.25, 0.0]), torch.tensor([0.0, 1.0, 3.5]))):
            assert torch.allclose(ism(x, t, ids, mask, d=d, w=w), ref), (d, w)


def test_step_code_levels():
    m = build_model(tiny_ism_config("/tmp"), 50).unet
    d = torch.tensor([1.0, 0.5, 2 ** -6, 2 ** -7, 0.0])
    assert torch.allclose(m.step_code(d), torch.tensor([0.0, 1 / 7, 6 / 7, 1.0, 1.0])), "finest step coded as flow"


def test_wavelet_loss_equals_mse_with_equal_weights():
    from t2i.shortcut import haar_dwt, wavelet_mse
    a, b = torch.randn(2, 3, 32, 32), torch.randn(2, 3, 32, 32)
    mse = (a - b).square().flatten(1).mean(1)
    assert torch.allclose(wavelet_mse(a, b, 5, 1.0), mse, atol=1e-6), "orthonormal Haar preserves energy"
    assert torch.allclose(haar_dwt(a).square().sum(), a.square().sum(), rtol=1e-5)
    smooth = torch.ones(1, 3, 32, 32)
    noisy = torch.randn(1, 3, 32, 32)
    # high-frequency error is up-weighted relative to a constant (pure low-pass) error of equal energy
    lo = wavelet_mse(smooth * noisy.square().mean().sqrt(), torch.zeros_like(smooth), 3, 4.0)
    hi = wavelet_mse(noisy, torch.zeros_like(noisy), 3, 4.0)
    assert hi > lo


def test_auction_assignment_is_optimal():
    import itertools
    from t2i.shortcut import auction_assignment
    g = torch.Generator().manual_seed(0)
    for _ in range(10):
        c = torch.rand(6, 6, generator=g)
        col = auction_assignment(c)
        assert sorted(col.tolist()) == list(range(6))
        best = min(sum(c[i, p[i]].item() for i in range(6)) for p in itertools.permutations(range(6)))
        assert c[torch.arange(6), col].sum().item() <= best + 1e-5
    assert auction_assignment(torch.rand(1, 1)).tolist() == [0]


def test_ot_batches_pair_noise_and_keep_captions():
    from t2i.shortcut import OTBatches

    class Src:
        def __init__(self):
            self.k = 0

        def __next__(self):
            self.k += 1
            return torch.full((4, 3, 8, 8), float(self.k)) / 10, [f"cap{self.k}_{i}" for i in range(4)]

    torch.manual_seed(0)
    ot = OTBatches(Src(), pool=3)
    first = [next(ot) for _ in range(3)]
    assert [b[1][0] for b in first] == ["cap1_0", "cap2_0", "cap3_0"], "captions stay with their images"
    x = torch.cat([b[0] for b in first]).flatten(1)
    e = torch.cat([b[2] for b in first]).flatten(1)
    paired = (x - e).square().sum(1).mean()
    torch.manual_seed(0)
    rand = (x - torch.randn_like(e)).square().sum(1).mean()
    assert paired <= rand + 1e-3


def test_ism_loss_and_shortcut_sampler():
    from t2i.shortcut import ism_loss, sample_shortcut
    cfg = tiny_ism_config("/tmp")
    m = build_model(cfg, 50)
    with torch.no_grad():  # zero-initialised output layers would block every gradient to the d / w MLPs
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.02)
    tgt = build_model(cfg, 50).eval()
    x0, eps = torch.rand(8, 3, 32, 32) * 2 - 1, torch.randn(8, 3, 32, 32)
    ids = torch.randint(3, 50, (8, 16))
    ids[:, 0], ids[:, 6:] = 1, 0
    ids[:, 5] = 2
    ids[1, 2:], ids[1, 1] = 0, 2  # one null caption
    mask = ids != 0
    null_ids, null_mask = ids[1:2], mask[1:2]
    has_text = mask.sum(1) > 2
    loss, logs = ism_loss(m, tgt, x0, eps, ids, mask, null_ids, null_mask, has_text, cfg["ism"], cfg["train"]["t"], 7,
                          guid_model=tgt)
    loss.backward()
    assert torch.isfinite(loss) and set(logs) == {"fm", "guid", "sc"}
    assert m.unet.w_mlp[2].weight.grad.abs().sum() > 0 and m.unet.d_mlp[2].weight.grad.abs().sum() > 0
    m.eval()
    for steps in (1, 2, 4, 128, 3):  # 3 -> flow fallback on the shifted schedule
        x = sample_shortcut(m, ids[:2], mask[:2], steps=steps, omega=2.0, size=32)
        assert x.shape == (2, 3, 32, 32) and torch.isfinite(x).all()


def test_ism_warm_start_train_export_and_test_py():
    from t2i.export import export
    from t2i.inference import Generator
    from t2i.train import train
    import test as submission
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        base = _prepared(d)
        assert train(base, log=lambda m: None) == 6
        cfg = tiny_ism_config(d)
        cfg["out_dir"] = str(Path(d) / "ism_run")
        cfg["init_from"] = {"path": str(Path(base["out_dir"]) / "ckpt_last.pt"), "ema": "0.9999"}
        logs = []
        assert train(cfg, log=logs.append) == 6
        assert any("initialised from" in l for l in logs) and any("iSM:" in l for l in logs)
        run = Path(cfg["out_dir"])
        assert (run / "samples" / "step_0000006_n1.png").exists() and (run / "samples" / "step_0000006_n4.png").exists()
        metrics = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]
        assert any("loss_sc" in m for m in metrics)
        cfg["train"]["total_steps"] = 8  # resume must not re-run init_from
        logs = []
        assert train(cfg, log=logs.append) == 8
        assert any("resumed from step 6" in l for l in logs) and not any("initialised from" in l for l in logs)

        ck = Path(d) / "final"
        info = export(run, ck, sample_overrides={"steps": 2})
        assert info["method"] == "ism" and info["sample"]["family"] == "shortcut" and "grid_steps" not in info["sample"]
        gen = Generator(ck, device="cpu")
        a = gen(["a dog sitting on a bench", "a dog running"], [5, 7])
        b = gen(["a dog running"], [7])
        assert a[0].shape == (32, 32, 3) and np.array_equal(a[1], b[0])
        csv_path = Path(d) / "p.csv"
        csv_path.write_text("id,prompt\n0,a dog sitting on a bench\n5,a dog running\n", encoding="utf-8")
        out = Path(d) / "out"
        assert submission.main(["--test-prompts", str(csv_path), "--output-dir", str(out),
                                "--checkpoint-dir", str(ck)]) == 0
        assert sorted(p.name for p in out.glob("*.png")) == ["image_0.png", "image_5.png"]


def test_guidance_draw_keeps_plain_share_and_null_captions_plain():
    from t2i.shortcut import _draw_guidance
    cfg = tiny_ism_config("/tmp")["ism"]
    g = torch.Generator().manual_seed(0)
    has_text = torch.ones(4000, dtype=torch.bool)
    w = _draw_guidance(has_text, cfg, torch.device("cpu"), generator=g)
    frac = (w > 0).float().mean().item()
    assert abs(frac - cfg.get("guided_frac", 0.5)) < 0.03, frac  # half the captioned samples are guided
    assert set(w.unique().tolist()) <= {0.0} | {round(i * cfg["w_step"], 6) for i in range(1, 15)}
    w_null = _draw_guidance(torch.zeros(100, dtype=torch.bool), cfg, torch.device("cpu"), generator=g)
    assert (w_null == 0).all(), "null captions never get guidance"


def test_ism_guidance_uses_slow_ema_and_can_be_switched_off():
    from t2i.shortcut import ism_loss
    cfg = tiny_ism_config("/tmp")
    m = build_model(cfg, 50)
    slow = build_model(cfg, 50).eval()
    x0, eps = torch.rand(8, 3, 32, 32) * 2 - 1, torch.randn(8, 3, 32, 32)
    ids = torch.randint(3, 50, (8, 16)); ids[:, 0], ids[:, 6:] = 1, 0; ids[:, 5] = 2
    mask = ids != 0
    null_ids = torch.zeros(1, 16, dtype=torch.long); null_ids[0, :2] = 1  # [BOS][EOS] = empty caption
    null_mask = null_ids != 0
    has_text = mask.sum(1) > 2

    calls = []
    class Spy(torch.nn.Module):
        def __init__(self, inner):
            super().__init__(); self.inner = inner
        def forward(self, *a, **k):
            calls.append(1); return self.inner(*a, **k)

    spy = Spy(slow)
    torch.manual_seed(0)
    loss, logs = ism_loss(m, m, x0, eps, ids, mask, null_ids, null_mask, has_text, cfg["ism"], cfg["train"]["t"], 7,
                          guid_model=spy)
    assert calls, "guidance gap must be computed with the slow model"
    assert torch.isfinite(loss)

    try:
        ism_loss(m, m, x0, eps, ids, mask, null_ids, null_mask, has_text, cfg["ism"], cfg["train"]["t"], 7)
        raise AssertionError("missing guid_model should raise while guidance is on")
    except ValueError:
        pass

    calls.clear()
    torch.manual_seed(0)
    loss_off, logs_off = ism_loss(m, m, x0, eps, ids, mask, null_ids, null_mask, has_text, cfg["ism"],
                                  cfg["train"]["t"], 7, guid_model=None, guidance_on=False)
    assert torch.isfinite(loss_off) and not calls and logs_off["guid"] != logs_off["guid"], "NaN guid when off"


def test_read_prompts_without_header():
    import test as submission
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        p = Path(d) / "p.csv"
        p.write_text("3,a puppy sleeping\n4,a dog swimming\n", encoding="utf-8")
        assert submission.read_prompts(p) == [("3", "a puppy sleeping"), ("4", "a dog swimming")]


if __name__ == "__main__":
    sys.exit(run_all(dict(globals())))
