"""Tests for the evaluation code: FID / IS math, the pure-torch Inception and CLIP,
the safetensors reader, setting strings / NFE, and tools/evaluate.py +
tools/latency_compare.py end to end. CPU only, tiny models, random weights.

    python tests/test_metrics.py
"""

import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from curation_helpers import REPO_ROOT, run_all  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "tools"))
from t2i import metrics as M  # noqa: E402
from t2i.evalutil import check_setting, nfe_per_image, parse_setting, setting_tag  # noqa: E402

# Parameter names in openai/clip-vit-large-patch14/model.safetensors (layers.N collapsed, position_ids dropped).
HF_CLIP_KEYS = {
    "logit_scale", "text_projection.weight", "visual_projection.weight",
    "text_model.embeddings.position_embedding.weight", "text_model.embeddings.token_embedding.weight",
    "text_model.final_layer_norm.bias", "text_model.final_layer_norm.weight",
    "vision_model.embeddings.class_embedding", "vision_model.embeddings.patch_embedding.weight",
    "vision_model.embeddings.position_embedding.weight", "vision_model.post_layernorm.bias",
    "vision_model.post_layernorm.weight", "vision_model.pre_layrnorm.bias", "vision_model.pre_layrnorm.weight",
} | {f"{m}_model.encoder.layers.N.{p}" for m in ("text", "vision") for p in (
    "layer_norm1.bias", "layer_norm1.weight", "layer_norm2.bias", "layer_norm2.weight",
    "mlp.fc1.bias", "mlp.fc1.weight", "mlp.fc2.bias", "mlp.fc2.weight",
    "self_attn.k_proj.bias", "self_attn.k_proj.weight", "self_attn.out_proj.bias", "self_attn.out_proj.weight",
    "self_attn.q_proj.bias", "self_attn.q_proj.weight", "self_attn.v_proj.bias", "self_attn.v_proj.weight")}

TINY_CLIP = {"projection_dim": 16,
             "text_config": {"hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
                             "intermediate_size": 64, "max_position_embeddings": 12, "vocab_size": 80,
                             "hidden_act": "quick_gelu", "layer_norm_eps": 1e-5},
             "vision_config": {"hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
                               "intermediate_size": 64, "image_size": 28, "patch_size": 14,
                               "hidden_act": "quick_gelu", "layer_norm_eps": 1e-5}}


def make_clip_dir(d):
    """HF-style snapshot dir with a tiny random CLIP: config.json, model.safetensors, tokenizer.json."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(models.BPE(unk_token="<|endoftext|>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(["a dog sitting on a bench", "a brown dog running in a park"] * 5,
                            trainers.BpeTrainer(vocab_size=80, special_tokens=["<|startoftext|>", "<|endoftext|>"],
                                                show_progress=False))
    tok.save(str(d / "tokenizer.json"))
    cfg = json.loads(json.dumps(TINY_CLIP))
    cfg["text_config"]["vocab_size"] = tok.get_vocab_size()
    (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    torch.manual_seed(0)
    state = M.CLIP(cfg).state_dict()
    state["text_model.embeddings.position_ids"] = torch.arange(12)[None]  # present in HF files, ignored
    M.save_safetensors(state, d / "model.safetensors")
    return d


def random_inception_weights(path):
    torch.manual_seed(0)
    state = M.FIDInception().state_dict()
    state = {k: v for k, v in state.items() if not k.endswith("num_batches_tracked")}
    state["AuxLogits.fc.weight"] = torch.zeros(3)  # extra key as in torchvision checkpoints: ignored
    torch.save(state, path)
    return path


# --------------------------------------------------
def test_gaussian_stats_matches_numpy_cov():
    f = np.random.default_rng(0).normal(size=(50, 7))
    mu, sigma = M.gaussian_stats(torch.from_numpy(f))
    assert np.allclose(mu.numpy(), f.mean(0)) and np.allclose(sigma.numpy(), np.cov(f, rowvar=False))


def test_frechet_distance_closed_form_and_symmetry():
    g = torch.Generator().manual_seed(0)
    d = 6
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    a = torch.rand(d, generator=g, dtype=torch.float64) + 0.1
    b = torch.rand(d, generator=g, dtype=torch.float64) + 0.1
    s1, s2 = q @ torch.diag(a) @ q.T, q @ torch.diag(b) @ q.T  # commuting: closed form
    mu1, mu2 = torch.randn(d, generator=g, dtype=torch.float64), torch.randn(d, generator=g, dtype=torch.float64)
    want = float(((mu1 - mu2) ** 2).sum() + (a + b - 2 * (a * b).sqrt()).sum())
    assert abs(M.frechet_distance(mu1, s1, mu2, s2) - want) < 1e-8
    assert abs(M.frechet_distance(mu1, s1, mu1, s1)) < 1e-8
    x = torch.randn(d, d, generator=g, dtype=torch.float64)
    s3 = x @ x.T + 0.1 * torch.eye(d, dtype=torch.float64)  # does not commute with s1
    f13, f31 = M.frechet_distance(mu1, s1, mu2, s3), M.frechet_distance(mu2, s3, mu1, s1)
    assert f13 > 0 and abs(f13 - f31) < 1e-8


def test_inception_score_limits():
    k, per = 10, 20
    logits = torch.full((k * per, 1008), -30.0)
    logits[torch.arange(k * per), torch.arange(k * per) % k] = 30.0  # confident, k classes equally often
    m, s = M.inception_score(logits, splits=1)
    assert abs(m - k) < 1e-3 and s == 0.0
    m, _ = M.inception_score(torch.zeros(50, 1008), splits=5)
    assert abs(m - 1.0) < 1e-9, "identical predictions -> IS 1"


def test_fid_inception_names_shapes_and_loading():
    net = M.FIDInception().eval()
    sd = net.state_dict()
    for k in ("Conv2d_1a_3x3.conv.weight", "Conv2d_1a_3x3.bn.running_var", "Mixed_5b.branch_pool.conv.weight",
              "Mixed_6e.branch7x7dbl_5.conv.weight", "Mixed_7c.branch3x3dbl_3b.bn.weight", "fc.bias"):
        assert k in sd, k
    assert sd["fc.weight"].shape == (1008, 2048) and sd["Mixed_7b.branch1x1.conv.weight"].shape == (320, 1280, 1, 1)
    with tempfile.TemporaryDirectory() as d:
        w = random_inception_weights(Path(d) / "inc.pth")
        feats = M.InceptionFeatures(w, "cpu")
        imgs = np.random.default_rng(0).integers(0, 256, size=(2, 64, 64, 3), dtype=np.uint8)
        pool, logits = feats(imgs)
        assert pool.shape == (2, 2048) and logits.shape == (2, 1008) and torch.isfinite(pool).all()
        p1, _ = feats(imgs[1:])
        assert torch.allclose(p1[0], pool[1], atol=1e-4), "features do not depend on the batch"
        try:
            M.load_inception(Path(d) / "missing.pth")
            raise AssertionError("missing weights must raise")
        except FileNotFoundError as e:
            assert M.FID_WEIGHTS_URL in str(e)


def test_safetensors_round_trip():
    t = {"a": torch.randn(3, 4), "b": torch.arange(5), "c": torch.tensor(2.5), "d": torch.randn(2, 2).bfloat16()}
    with tempfile.TemporaryDirectory() as d:
        M.save_safetensors(t, Path(d) / "x.safetensors")
        back = M.load_safetensors(Path(d) / "x.safetensors", skip=lambda k: k == "b")
    assert set(back) == {"a", "c", "d"}
    for k in back:
        assert back[k].dtype == t[k].dtype and back[k].shape == t[k].shape and torch.equal(back[k], t[k]), k


def test_clip_parameter_names_match_hf():
    keys = {re.sub(r"layers\.\d+\.", "layers.N.", k) for k in M.CLIP(TINY_CLIP).state_dict()}
    assert keys == HF_CLIP_KEYS, (keys ^ HF_CLIP_KEYS)


def test_clip_scorer_tokenize_and_scores():
    with tempfile.TemporaryDirectory() as d:
        clip = M.CLIPScorer(make_clip_dir(Path(d) / "snap"), "cpu")
        ids, eos = clip.tokenize(["a dog", "dog " * 40, ""])
        assert ids.shape == (3, 12) and (ids[:, 0] == clip.bos).all()
        assert eos.tolist()[0] < 11 and eos[1] == 11 and eos[2] == 1 and (ids[torch.arange(3), eos] == clip.eos).all()
        imgs = np.random.default_rng(1).integers(0, 256, size=(3, 32, 32, 3), dtype=np.uint8)
        s = clip.score(imgs, ["a dog sitting", "a dog running", "a bench"])
        assert s.shape == (3,) and ((s >= 0) & (s <= 100)).all()
        s1 = clip.score(imgs[1:2], ["a dog running"])
        assert torch.allclose(s1[0], s[1], atol=1e-3), "score does not depend on the batch"
        e = clip.embed_images(imgs)
        assert torch.allclose(e.norm(dim=-1), torch.ones(3), atol=1e-5)
        assert M.resolve_hf_snapshot(Path(d) / "snap") == Path(d) / "snap"


def test_settings_and_nfe():
    assert parse_setting("steps=4, cfg=1,method=heun") == {"steps": 4, "cfg": 1.0, "method": "heun"}
    assert parse_setting("") == {}
    assert setting_tag({"steps": 4, "cfg": 1.0}) == "steps4_cfg1" and setting_tag({}) == "default"
    assert setting_tag({"omega": 2.5}) == "omega2.5"
    assert nfe_per_image({"steps": 28, "cfg": 4.0, "method": "euler"}) == 56
    assert nfe_per_image({"steps": 4, "cfg": 1.0, "method": "euler"}) == 4
    assert nfe_per_image({"steps": 3, "cfg": 4.0, "method": "heun"}) == 10
    assert nfe_per_image({"steps": 3, "cfg": 1.0, "method": "midpoint"}) == 6
    assert nfe_per_image({"steps": 3, "cfg": 4.0, "method": "midpoint"}) == 12
    assert nfe_per_image({"steps": 3, "cfg": 1.0, "method": "rk4"}) == 9
    assert nfe_per_image({"steps": 3, "cfg": 4.0, "method": "rk4"}) == 18
    assert nfe_per_image({"family": "shortcut", "steps": 4, "omega": 3.0}) == 4
    check_setting({"steps": 2}, {"steps": 28, "cfg": 4.0})
    for bad in ("steps", "step=4"):
        try:
            check_setting(parse_setting(bad), {"steps": 28})
            raise AssertionError(bad)
        except ValueError:
            pass


def test_evaluate_and_latency_end_to_end():
    import evaluate
    import latency_compare
    from t2i.export import export
    from t2i.train import train
    from test_t2i import _prepared
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        d = Path(d)
        cfg = _prepared(d)
        assert train(cfg, log=lambda m: None) == 6
        run, out = Path(cfg["out_dir"]), d / "eval"
        common = ["--n", "4", "--batch-size", "3", "--device", "cpu", "--out-dir", str(out),
                  "--packed-dir", cfg["packed_dir"],  # an exported checkpoint does not record it
                  "--inception-weights", str(random_inception_weights(d / "inc.pth")),
                  "--clip-dir", str(make_clip_dir(d / "clip"))]
        rows = evaluate.main(["--model", str(run), "--name", "tiny", "--floor", "--save-images",
                              "--setting", "steps=2,cfg=1", "--setting", "steps=2,cfg=3"] + common)
        assert [r["nfe"] for r in rows] == [2, 4] and [r["setting"] for r in rows] == ["steps2_cfg1", "steps2_cfg3"]
        for r in rows:
            assert np.isfinite(r["fid"]) and r["fid"] > -1e-6 and r["is_mean"] >= 1 - 1e-6 and r["clip_score"] is not None
        ref = json.loads((out / "reference.json").read_text())
        assert ref["n"] == 4 and "fid_train_vs_val" in ref and ref["real_val_clip_score"] is not None
        assert (out / "grid_tiny_steps2_cfg1.png").exists() and len(list((out / "images" / "tiny_steps2_cfg1").glob("*.png"))) == 4
        cache = out / "ref_val_n4_seed0_short.npz"
        stamp = cache.stat().st_mtime_ns

        ck = d / "final"
        export(run, ck)  # an exported checkpoint gives the same images as the run dir
        again = evaluate.main(["--model", str(ck), "--name", "tiny_export", "--setting", "steps=2,cfg=1"] + common)
        assert cache.stat().st_mtime_ns == stamp, "reference statistics reused from the cache"
        assert abs(again[0]["fid"] - rows[0]["fid"]) < 1e-6 and abs(again[0]["clip_score"] - rows[0]["clip_score"]) < 1e-6
        assert len((out / "results.jsonl").read_text().splitlines()) == 3
        try:
            evaluate.main(["--model", str(ck), "--setting", "stepz=2"] + common)
            raise AssertionError("an unknown sampler key must be rejected")
        except ValueError:
            pass

        lat = latency_compare.main(["--model", str(ck), "--n", "2", "--warmup", "1", "--device", "cpu",
                                    "--setting", "steps=2,cfg=1", "--setting", "steps=3,cfg=4",
                                    "--out", str(d / "lat.jsonl")])
        assert [r["nfe"] for r in lat] == [2, 6] and all(r["batch1_s"]["median"] > 0 for r in lat)
        assert len((d / "lat.jsonl").read_text().splitlines()) == 2
        cfg_path = d / "tiny.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        rnd = latency_compare.main(["--config", str(cfg_path), "--n", "1", "--warmup", "0", "--device", "cpu"])
        assert rnd[0]["nfe"] == nfe_per_image(cfg["sample"])


if __name__ == "__main__":
    sys.exit(run_all(dict(globals())))
