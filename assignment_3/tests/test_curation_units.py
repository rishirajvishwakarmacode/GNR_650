"""Unit tests for the pure logic of each stage: sources, filters, dedup, crop
geometry, OWLv2 pre/post-processing, caption parsing, splits and coverage.

    python tests/test_curation_units.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from curation_helpers import GOOD_JSON, build_fake_sources, make_config, rand_image, run_all  # noqa: E402

from curation.captioning import (build_prompt, normalize_caption, parse_caption_json,  # noqa: E402
                                 template_caption)
from curation.crop import analyze, square_crop  # noqa: E402
from curation.dedup import cluster_keep, exact_groups, phash_pairs, similar_pairs  # noqa: E402
from curation.export import (action_bucket, assign_splits, filter_captions,  # noqa: E402
                             prompt_coverage, vocabulary)
from curation.imagefilters import ingest_one, is_grayscale, laplacian_variance  # noqa: E402
from curation.models import decode_owl, nms, oom_safe, owl_preprocess  # noqa: E402
from curation.sources import enumerate_all  # noqa: E402


# --------------------------------------------------
# Sources
# --------------------------------------------------
def test_enumerate_sources_layouts_breeds_and_limit():
    with tempfile.TemporaryDirectory() as d:
        exp = build_fake_sources(d)
        cfg = make_config(d)
        rows = enumerate_all(Path(d), cfg["sources"])
        assert len(rows) == exp["n_candidates"], len(rows)
        assert len({r["id"] for r in rows}) == len(rows), "ids must be unique"
        by = {}
        for r in rows:
            by.setdefault(r["source"], []).append(r)
        assert {r["breed"] for r in by["stanford_dogs"]} == {"chihuahua", "golden retriever"}
        assert {r["breed"] for r in by["tsinghua_dogs"]} == {"shiba dog"}
        assert all(r["breed"] == "beagle" for r in by["oxford_pets"]), "cat files must be excluded"
        assert all(len(r["human_captions"]) == 2 for r in by["coco"])
        assert len(by["open_images"]) == 2, "index entries whose image never downloaded are skipped"
        assert all("CC BY 2.0" in r["license"] and "someone" in r["license"] for r in by["open_images"])
        assert all(not Path(r["path"]).is_absolute() for r in rows), "paths are relative to data_root"
        lim = enumerate_all(Path(d), cfg["sources"], limit=2, seed=0)
        assert all(sum(r["source"] == s for r in lim) <= 2 for s in by)
        assert [r["id"] for r in lim] == [r["id"] for r in enumerate_all(Path(d), cfg["sources"], limit=2, seed=0)]


def test_open_images_index_keeps_real_upright_dogs():
    from curation.sources import OI_DOG, build_open_images_index
    with tempfile.TemporaryDirectory() as d:
        bbox = Path(d) / "bbox.csv"
        bbox.write_text(
            "ImageID,Source,LabelName,Confidence,XMin,XMax,YMin,YMax,IsOccluded,IsTruncated,IsGroupOf,IsDepiction,IsInside\n"
            f"dog_real,x,{OI_DOG},1,0,1,0,1,0,0,0,0,0\n"
            f"dog_real,x,{OI_DOG},1,0,1,0,1,0,0,0,0,0\n"          # second box, same image
            f"dog_drawing,x,{OI_DOG},1,0,1,0,1,0,0,0,1,0\n"       # depiction only
            f"dog_mixed,x,{OI_DOG},1,0,1,0,1,0,0,0,1,0\n"
            f"dog_mixed,x,{OI_DOG},1,0,1,0,1,0,0,0,0,0\n"         # one real dog box -> keep
            "cat_only,x,/m/01yrx,1,0,1,0,1,0,0,0,0,0\n"
            f"dog_rotated,x,{OI_DOG},1,0,1,0,1,0,0,0,0,0\n"
            f"dog_no_rot,x,{OI_DOG},1,0,1,0,1,0,0,0,0,0\n", encoding="utf-8")
        meta = Path(d) / "meta.csv"
        hdr = "ImageID,Subset,OriginalURL,OriginalLandingURL,License,AuthorProfileURL,Author,Title,OriginalSize,OriginalMD5,Thumbnail300KURL,Rotation\n"
        line = "{},train,u,land,https://creativecommons.org/licenses/by/2.0/,a,Ann é,t,1,m,th,{}\n"
        meta.write_text(hdr + "".join(line.format(i, r) for i, r in [
            ("dog_real", "0.0"), ("dog_drawing", "0.0"), ("dog_mixed", "0.0"), ("cat_only", "0.0"),
            ("dog_rotated", "90.0"), ("dog_no_rot", "")]), encoding="utf-8")
        idx = build_open_images_index(bbox, meta, "train")
        assert sorted(e["image_id"] for e in idx) == ["dog_mixed", "dog_no_rot", "dog_real"], idx
        assert idx[0]["split"] == "train" and idx[0]["author"] == "Ann é"


def test_shrink_image_caps_longest_side():
    from curation.sources import shrink_image
    with tempfile.TemporaryDirectory() as d:
        rand_image(2048, 1536, seed=3).save(Path(d) / "big.jpg")
        shrink_image(Path(d) / "big.jpg", Path(d) / "out" / "small.jpg", 1024)
        assert Image.open(Path(d) / "out" / "small.jpg").size == (1024, 768)
        rand_image(500, 400, seed=4).save(Path(d) / "s.jpg")
        shrink_image(Path(d) / "s.jpg", Path(d) / "s2.jpg", 1024)
        assert Image.open(Path(d) / "s2.jpg").size == (500, 400), "small images are not upscaled"
        assert not list(Path(d).rglob("*.tmp"))


def test_enumerate_handles_missing_sources():
    with tempfile.TemporaryDirectory() as d:
        assert enumerate_all(Path(d), make_config(d)["sources"]) == []


# --------------------------------------------------
# Ingest filters
# --------------------------------------------------
def test_ingest_one_statuses():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        cfg = make_config(d)["ingest"]
        rand_image(seed=1).save(d / "ok.jpg")
        rand_image(100, 90, seed=2).save(d / "small.jpg")
        rand_image(900, 200, seed=3).save(d / "wide.jpg")
        Image.new("RGB", (300, 300), (90, 90, 90)).save(d / "grey.jpg")
        (d / "bad.jpg").write_bytes(b"\x00\x01")
        want = {"ok.jpg": "ok", "small.jpg": "too_small", "wide.jpg": "bad_aspect", "grey.jpg": "grayscale"}
        for name, status in want.items():
            out = ingest_one(({"id": name, "path": name}, str(d), cfg))
            assert out["status"] == status, (name, out["status"])
        ok = ingest_one(({"id": "ok", "path": "ok.jpg"}, str(d), cfg))
        assert len(ok["md5"]) == 32 and len(ok["phash"]) == 16
        bad = ingest_one(({"id": "bad", "path": "bad.jpg"}, str(d), cfg))
        assert bad["status"].startswith("error:"), "corrupt files are recorded, not raised"


def test_grayscale_and_blur_metrics():
    assert is_grayscale(Image.new("RGB", (80, 80), (50, 50, 50)))
    assert not is_grayscale(rand_image(seed=4))
    sharp = rand_image(256, 256, seed=5)
    from PIL import ImageFilter
    blurred = sharp.filter(ImageFilter.GaussianBlur(4))
    assert laplacian_variance(sharp) > 5 * laplacian_variance(blurred)


# --------------------------------------------------
# Dedup
# --------------------------------------------------
def test_phash_finds_resized_copy_not_different_images():
    import imagehash
    a = rand_image(seed=10)
    imgs = [a, a.resize((160, 128)), rand_image(seed=11), rand_image(seed=12)]
    hashes = [str(imagehash.phash(im)) for im in imgs]
    pairs = phash_pairs(hashes, 4)
    assert (0, 1) in pairs and len(pairs) == 1, pairs


def test_similar_pairs_matches_brute_force():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 16)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    x[5] = x[200]
    x[7] = x[8] * 0.99 + 0.01 * x[9]
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    got = set(similar_pairs(x, 0.9, chunk=64))
    sims = x @ x.T
    want = {(i, j) for i in range(300) for j in range(i + 1, 300) if sims[i, j] >= 0.9}
    assert got == want and (5, 200) in got


def test_cluster_keep_transitive_groups_keep_best():
    keep, dup_of = cluster_keep(5, [(0, 1), (1, 2), (3, 4)], rank=[1, 9, 3, 0, 0])
    assert keep == [1, 3] and dup_of == {0: 1, 2: 1, 4: 3}
    assert exact_groups(["a", "b", "a", "a"]) == [(0, 2), (0, 3)]


# --------------------------------------------------
# Crop
# --------------------------------------------------
def test_square_crop_invariants():
    rng = np.random.default_rng(1)
    for _ in range(500):
        w, h = int(rng.integers(160, 2000)), int(rng.integers(160, 2000))
        x0, y0 = rng.uniform(0, w - 10), rng.uniform(0, h - 10)
        box = [x0, y0, rng.uniform(x0 + 5, w), rng.uniform(y0 + 5, h)]
        c = square_crop(w, h, box, context=1.6, min_side_frac=0.6)
        assert c[2] - c[0] == c[3] - c[1], "square"
        assert c[0] >= 0 and c[1] >= 0 and c[2] <= w and c[3] <= h, (w, h, box, c)
        assert c[2] - c[0] <= min(w, h)


def _cfg():
    return make_config("/tmp")["crop"]


def test_analyze_rules():
    cfg = _cfg()
    W, H = 640, 480
    dog = {"label": "dog", "score": 0.9, "box": [200, 150, 440, 400]}
    s, why = analyze([dog], W, H, cfg)
    assert why is None and s["n_dogs"] == 1 and s["cut_frac"] == 0.0
    assert analyze([], W, H, cfg)[1] == "no_dog"
    assert analyze([{**dog, "score": 0.1}], W, H, cfg)[1] == "no_dog"
    tiny = {"label": "dog", "score": 0.9, "box": [10, 10, 40, 40]}
    assert analyze([tiny], W, H, cfg)[1] == "dog_too_small"
    cat = {"label": "cat", "score": 0.95, "box": dog["box"]}
    assert analyze([dog, cat], W, H, cfg)[1] == "cat_not_dog"
    person = {"label": "person", "score": 0.9, "box": [0, 0, 640, 480]}
    small_dog = {"label": "dog", "score": 0.9, "box": [260, 240, 420, 420]}
    assert analyze([small_dog, person], W, H, cfg)[1] == "person_dominant"
    # two dogs side by side both end up in the crop
    d2 = {"label": "dog", "score": 0.8, "box": [450, 150, 620, 400]}
    s, why = analyze([dog, d2], W, H, cfg)
    assert why is None and s["n_dogs"] == 2


# --------------------------------------------------
# OWLv2 pre/post-processing, NMS, OOM splitting
# --------------------------------------------------
def test_owl_preprocess_pads_bottom_right():
    img = Image.new("RGB", (200, 100), (255, 0, 0))
    t = owl_preprocess(img, size=64)
    assert t.shape == (3, 64, 64)
    assert t[0, 5, 5] > t[0, 60, 5], "top is image (red), bottom is grey padding"


def test_decode_owl_maps_boxes_to_pixels():
    P, Q = 6, 3
    logits = torch.full((1, P, Q), -10.0)
    boxes = torch.zeros(1, P, 4)
    logits[0, 2, 0] = 3.0                                  # dog
    boxes[0, 2] = torch.tensor([0.25, 0.25, 0.2, 0.2])     # cx cy w h on the padded square
    logits[0, 3, 0] = 2.0                                  # overlapping duplicate dog
    boxes[0, 3] = torch.tensor([0.26, 0.25, 0.2, 0.2])
    logits[0, 4, 1] = 1.0                                  # person
    boxes[0, 4] = torch.tensor([0.5, 0.9, 0.2, 0.4])       # extends past image bottom -> clamped
    out = decode_owl(logits, boxes, [(400, 200)], ["dog", "person", "cat"], 0.1, 0.5)[0]
    dogs = [d for d in out if d["label"] == "dog"]
    assert len(dogs) == 1, "NMS removes the duplicate"
    assert dogs[0]["box"] == [60.0, 60.0, 140.0, 140.0], dogs[0]["box"]
    person = [d for d in out if d["label"] == "person"][0]
    assert person["box"][3] == 200.0, "clamped to image height"


def test_nms_keeps_separate_boxes():
    b = torch.tensor([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=torch.float32)
    assert sorted(nms(b, torch.tensor([0.9, 0.8, 0.7]), 0.5)) == [0, 2]


def test_pooled_features_handles_transformers_4_and_5():
    from types import SimpleNamespace
    from curation.models import pooled_features
    t = torch.ones(2, 768)
    assert pooled_features(t) is t                                   # transformers 4.x: tensor
    assert pooled_features(SimpleNamespace(pooler_output=t)) is t    # 5.x: BaseModelOutputWithPooling


def test_offline_env_for_processing_stages():
    from curation.run import OFFLINE_ENV, apply_offline_env
    env = {}
    assert apply_offline_env(["detect", "caption"], environ=env) is True
    assert all(env[k] == v for k, v in OFFLINE_ENV.items())
    env = {"VLLM_USE_FLASHINFER_SAMPLER": "1"}
    apply_offline_env(["caption"], environ=env)
    assert env["VLLM_USE_FLASHINFER_SAMPLER"] == "1", "explicit user settings are kept"
    env = {}
    assert apply_offline_env(["fetch"], environ=env) is False and env == {}
    try:
        apply_offline_env(["models"], environ={"HF_HUB_OFFLINE": "1"})
        raise AssertionError("download stage in an offline shell must be refused")
    except SystemExit as e:
        assert "login node" in str(e)


def test_config_hf_home_overrides_shell():
    from curation.run import apply_hf_home
    env = {"HF_HOME": "/home/me/.cache/huggingface"}
    apply_hf_home({"hf_home": "/janaki/x/hf_home"}, environ=env)
    assert env["HF_HOME"] == "/janaki/x/hf_home"
    env = {"HF_HOME": "/keep"}
    apply_hf_home({"hf_home": None}, environ=env)
    assert env["HF_HOME"] == "/keep", "no hf_home in config: leave the shell's value"


def test_resolve_model_missing_gives_clear_error_without_network():
    from curation.models import resolve_model
    try:
        resolve_model("gnr650-nonexistent-org/definitely-not-cached-model")
        raise AssertionError("should fail")
    except RuntimeError as e:
        assert "--stages models" in str(e) and "login node" in str(e)


def _fake_hub(snapshot_files, repo_files):
    """Imitates huggingface_hub 2.x offline snapshot_download: raise
    IncompleteSnapshotError-like errors for repo files that pass the patterns
    but are not on disk."""
    import fnmatch

    def fake(repo_id, local_files_only=False, ignore_patterns=None, **kw):
        assert local_files_only, "offline lookup must never hit the network"
        wanted = [f for f in repo_files
                  if not any(fnmatch.fnmatch(f, p) for p in (ignore_patterns or []))]
        missing = [f for f in wanted if f not in snapshot_files["names"]]
        if missing:
            raise RuntimeError(f"IncompleteSnapshotError: missing {missing}")
        return snapshot_files["dir"]
    return fake


def test_resolve_model_accepts_snapshots_with_skipped_formats():
    import huggingface_hub
    from curation.models import download_ignore_patterns, resolve_model
    clip_repo = ["config.json", "model.safetensors", "pytorch_model.bin", "tf_model.h5", "flax_model.msgpack"]
    bin_only_repo = ["config.json", "pytorch_model.bin"]
    assert "*.bin" in download_ignore_patterns(clip_repo)
    assert "*.bin" not in download_ignore_patterns(bin_only_repo)
    real = huggingface_hub.snapshot_download
    try:
        with tempfile.TemporaryDirectory() as d:
            # what the models stage leaves on disk for CLIP / OWLv2 (the case that failed on the cluster)
            (Path(d) / "config.json").write_text("{}")
            (Path(d) / "model.safetensors").write_bytes(b"w")
            huggingface_hub.snapshot_download = _fake_hub({"dir": d, "names": {"config.json", "model.safetensors"}}, clip_repo)
            assert resolve_model("openai/clip-vit-large-patch14") == d
        with tempfile.TemporaryDirectory() as d:
            # repo that only ships .bin: the first (strict) attempt finds no weights, the second succeeds
            (Path(d) / "config.json").write_text("{}")
            (Path(d) / "pytorch_model.bin").write_bytes(b"w")
            huggingface_hub.snapshot_download = _fake_hub({"dir": d, "names": {"config.json", "pytorch_model.bin"}}, bin_only_repo)
            assert resolve_model("some/bin-only") == d
        with tempfile.TemporaryDirectory() as d:
            # weights genuinely missing -> clear error
            (Path(d) / "config.json").write_text("{}")
            huggingface_hub.snapshot_download = _fake_hub({"dir": d, "names": {"config.json"}}, clip_repo)
            try:
                resolve_model("openai/clip-vit-large-patch14")
                raise AssertionError("missing weights must fail")
            except RuntimeError as e:
                assert "login node" in str(e)
    finally:
        huggingface_hub.snapshot_download = real


def test_collate_stacks_tensors_and_lists_bad_items():
    from curation.stages import collate_skip_bad
    items = [{"ok": True, "idx": 0, "a": torch.zeros(3, 4), "size": (5, 6)},
             {"ok": False, "idx": 1},
             {"ok": True, "idx": 2, "a": torch.ones(3, 4), "size": (7, 8)}]
    batch, bad = collate_skip_bad(items)
    assert bad == [1] and batch["idx"] == [0, 2]
    assert isinstance(batch["a"], torch.Tensor) and batch["a"].shape == (2, 3, 4), "one tensor per batch"
    assert batch["size"] == [(5, 6), (7, 8)]
    assert collate_skip_bad([{"ok": False, "idx": 4}]) == (None, [4])


class _TwoTensorDS:
    """Same shape of output as the score stage: two image tensors per item."""

    def __len__(self):
        return 600

    def __getitem__(self, i):
        if i % 97 == 0:
            return {"ok": False, "idx": i}
        return {"ok": True, "idx": i, "clip": torch.full((3, 32, 32), float(i)),
                "sscd": torch.full((3, 40, 40), float(i))}


def test_multiworker_loader_score_stage_shape():
    from curation.stages import _loader
    seen, bad_all = [], []
    for batch, bad in _loader(_TwoTensorDS(), 128, workers=4):
        bad_all += bad
        if batch is not None:
            assert batch["clip"].shape[0] == len(batch["idx"])
            assert all(batch["clip"][k, 0, 0, 0].item() == i for k, i in enumerate(batch["idx"]))
            seen += batch["idx"]
    assert sorted(seen + bad_all) == list(range(600)) and len(bad_all) == 7


def test_style_labels_have_no_toy_and_several_photo_prompts():
    from curation.models import STYLE_PROMPTS
    assert not any("toy" in text.lower() for _, _, text in STYLE_PROMPTS), "'toy' is a breed group"
    assert sum(is_photo for _, is_photo, _ in STYLE_PROMPTS) >= 2
    assert len({n for n, _, _ in STYLE_PROMPTS}) == len(STYLE_PROMPTS)


def test_select_rejects_only_confident_non_photo_labels():
    from curation.common import read_jsonl, write_jsonl_atomic
    from curation.run import build_ctx
    from curation.stages import run_stages
    with tempfile.TemporaryDirectory() as d:
        cfg = make_config(d)
        cfg["select"].update(aesthetic_drop_pct=0, blur_drop_pct=0)
        ctx = build_ctx(cfg, work_dir=Path(d) / "work")
        base = {"source": "x", "aesthetic": 5.0, "blur": 100.0, "dog_score": 0.8, "status": "ok"}
        rows = [
            {**base, "id": "photo_low_p", "style": "photo_small", "p_photo": 0.30, "nonphoto_prob": 0.0},
            {**base, "id": "drawing_sure", "style": "drawing", "p_photo": 0.10, "nonphoto_prob": 0.70},
            {**base, "id": "drawing_unsure", "style": "drawing", "p_photo": 0.35, "nonphoto_prob": 0.40},
        ]
        write_jsonl_atomic(ctx.manifest("50_score"), rows)
        (ctx.work / "emb").mkdir(parents=True)
        (ctx.work / "emb" / "ids.json").write_text(json.dumps([r["id"] for r in rows]))
        np.save(ctx.work / "emb" / "sscd.npy", np.eye(3, 512, dtype=np.float16))
        run_stages(ctx, ["select"])
        kept = {r["id"] for r in read_jsonl(ctx.manifest("60_select"))}
        assert kept == {"photo_low_p", "drawing_unsure"}, kept
        assert {r["id"]: r["reason"] for r in read_jsonl(ctx.rejects("select"))} == {"drawing_sure": "not_photo"}


def test_oom_safe_splits_batches():
    calls = []

    def fn(s, e):
        calls.append(e - s)
        if e - s > 2:
            raise torch.cuda.OutOfMemoryError("fake OOM")
        return list(range(s, e))
    assert oom_safe(fn, 8, log=lambda m: None) == list(range(8))
    assert max(calls) == 8 and 2 in calls


# --------------------------------------------------
# Captions
# --------------------------------------------------
def test_parse_caption_json_variants():
    assert parse_caption_json(GOOD_JSON)["short"][0] == "a brown dog sitting on a bench"
    fenced = "Here you go:\n```json\n" + GOOD_JSON + "\n```\nHope this helps!"
    assert parse_caption_json(fenced) is not None
    trailing = GOOD_JSON[:-1] + ",}"
    assert parse_caption_json(trailing) is not None
    as_string = json.dumps({"short_captions": "A dog on the grass."})
    p = parse_caption_json(as_string)
    assert p["short"] == ["a dog on the grass"] and p["medium"] == "" and p["num_dogs"] is None
    braces_in_text = json.dumps({"short_captions": ["a dog {happy} on a bench"]})
    assert parse_caption_json(braces_in_text)["short"] == ["a dog {happy} on a bench"]
    for bad in ["", "no json here", "{broken", '{"short_captions": []}', "[1, 2]",
                '{"short_captions": ["ok"]}', None]:
        assert parse_caption_json(bad) is None, bad


def test_normalize_caption():
    assert normalize_caption("The image shows a dog sitting on a bench.") == "a dog sitting on a bench"
    assert normalize_caption("A photo of 2 dogs running") == "two dogs running"
    assert normalize_caption("a dog that appears to be sleeping on a couch") == "a dog that is sleeping on a couch"
    assert normalize_caption("  'A   Dog   On grass'  ") == "a dog on grass"
    assert normalize_caption("dog") == ""
    assert len(normalize_caption("a dog " * 50, max_words=12).split()) == 12


def test_template_caption_and_prompt():
    assert template_caption({"dog_description": "brown dog", "action": "running", "setting": "on a beach"}) \
        == "a brown dog running on a beach"
    assert template_caption({}) == ""  # "a dog" alone is too short to be a caption
    assert "golden retriever" in build_prompt("golden retriever")
    assert "breed" not in build_prompt(None).split("Example")[0].lower()
    assert "{" in build_prompt(None) and "{breed_hint}" not in build_prompt(None)


# --------------------------------------------------
# Export
# --------------------------------------------------
def _row(i, source="tsinghua_dogs", action="sitting"):
    return {"id": f"x{i}", "source": source, "fields": {"action": action},
            "captions": {"short": ["a dog sitting on a bench", "a dog on a bench"], "medium": "a brown dog on a wooden bench",
                         "long": "", "template": "a dog sitting on a bench", "human": []},
            "caption_scores": [30.0 + i % 7, 25.0 + i % 5, 28.0, 27.0]}


def test_splits_stratified_deterministic_disjoint():
    rows = [_row(i, source=("coco" if i % 4 == 0 else "tsinghua_dogs"),
                 action=("running" if i % 3 == 0 else "sitting")) for i in range(400)]
    a = assign_splits(rows, 0.1, seed=0)
    b = assign_splits(rows, 0.1, seed=0)
    assert [r["split"] for r in a] == [r["split"] for r in b]
    val = [r for r in a if r["split"] == "val"]
    assert 30 <= len(val) <= 50
    assert any(r["source"] == "coco" for r in val) and any(r["fields"]["action"] == "running" for r in val)
    assert len({r["id"] for r in a}) == 400


def test_filter_captions_by_score():
    rows = [_row(i) for i in range(50)]
    kept, rejects, thr = filter_captions(rows, 10)
    assert set(thr) == {"short", "medium", "template"}
    assert len(kept) + len(rejects) == 50
    assert all(r["captions"]["short"] for r in kept)


def test_prompt_coverage_and_action_bucket():
    vocab = vocabulary([_row(i) for i in range(10)])
    cov = prompt_coverage(["a dog sitting on a bench", "a dog surfing on a wave"], vocab, 5)
    assert "surfing" in cov["rare_or_missing"] and "bench" not in cov["rare_or_missing"]
    assert action_bucket("catching a frisbee") == "catching" and action_bucket("") == "other"


if __name__ == "__main__":
    sys.exit(run_all(dict(globals())))
