"""End-to-end pipeline tests with fake GPU models (no GPU, no network).

Checks that the full chain ingest -> export runs, that every candidate image is
accounted for (final dataset or a rejects file with a reason), that a crash in
the middle of captioning resumes without redoing work, that finished stages are
skipped, and that a systemically broken captioner stops the run early.

    python tests/test_curation_pipeline.py
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from curation_helpers import (FakeCaptioner, build_fake_sources, fake_factories,  # noqa: E402
                              make_config, run_all)

from curation.common import read_jsonl  # noqa: E402
from curation.run import GROUPS, build_ctx  # noqa: E402
from curation.stages import run_stages  # noqa: E402

PROCESS = GROUPS["process"]


def _ctx(d, factories, workers=1, force=False, cfg=None):
    cfg = cfg or make_config(d, workers=workers)
    return build_ctx(cfg, work_dir=Path(d) / "work", force=force, factories=factories)


def _accounting(ctx, n_candidates):
    final = read_jsonl(ctx.dataset_dir / "metadata.jsonl")
    rejected = []
    for p in (ctx.work / "rejects").glob("*.jsonl"):
        rejected += [(p.stem, r["id"], r["reason"]) for r in read_jsonl(p)]
    final_ids = {m["id"] for m in final}
    rej_ids = [r[1] for r in rejected]
    assert len(rej_ids) == len(set(rej_ids)), "an image was rejected twice"
    assert not final_ids & set(rej_ids), "an image is both kept and rejected"
    assert len(final_ids) + len(rej_ids) == n_candidates, (len(final_ids), len(rej_ids), n_candidates)
    assert all(reason for _, _, reason in rejected)
    return final, rejected


def test_full_pipeline_with_fakes():
    with tempfile.TemporaryDirectory() as d:
        exp = build_fake_sources(d)
        ctx = _ctx(d, fake_factories(FakeCaptioner(garbage_every=3)), workers=2)
        run_stages(ctx, PROCESS)
        final, rejected = _accounting(ctx, exp["n_candidates"])
        reasons = {(stage, reason.split(":")[0]) for stage, _, reason in rejected}
        assert ("ingest", "too_small") in reasons and ("ingest", "grayscale") in reasons
        assert ("ingest", "error") in reasons and ("dedup_hash", "duplicate_hash") in reasons
        assert len(final) >= 8, len(final)
        m = final[0]
        img = ctx.dataset_dir / m["file"]
        assert img.exists()
        from PIL import Image
        assert Image.open(img).size == (256, 256)
        assert m["captions"]["short"] and m["split"] in ("train", "val")
        coco = [x for x in final if x["source"] == "coco"]
        assert coco and all(x["captions"]["human"] for x in coco), "COCO human captions kept for large crops"
        stats = json.loads((ctx.dataset_dir / "stats.json").read_text(encoding="utf-8"))
        assert stats["n_images"] == len(final) and "prompt_coverage" in stats
        assert (ctx.dataset_dir / "datasheet.md").exists()
        assert len(read_jsonl(ctx.dataset_dir / "train.jsonl")) + len(read_jsonl(ctx.dataset_dir / "val.jsonl")) == len(final)


def test_inspection_report_on_pipeline_output():
    from curation.inspect_dataset import inspect, integrity_issues
    with tempfile.TemporaryDirectory() as d:
        build_fake_sources(d)
        ctx = _ctx(d, fake_factories())
        run_stages(ctx, PROCESS)
        text, issues, out = inspect(ctx, per_group=4, per_reason=3)
        assert issues == [], issues
        assert "INTEGRITY: OK" in text and "actions" in text
        page = (out / "report.html").read_text(encoding="utf-8")
        assert page.count("data:image/jpeg;base64,") >= 10, "thumbnails embedded"
        assert "ingest / too_small" in page and "Duplicate pairs" in page
        # a broken dataset is reported, not silently accepted
        meta = read_jsonl(ctx.dataset_dir / "metadata.jsonl")
        (ctx.dataset_dir / meta[0]["file"]).unlink()
        broken = integrity_issues(ctx.dataset_dir, meta + [dict(meta[1], split="val")])
        assert any("missing image files" in i for i in broken)
        assert any("more than once" in i for i in broken)


def test_sscd_catches_near_duplicate_when_phash_disabled():
    with tempfile.TemporaryDirectory() as d:
        exp = build_fake_sources(d)
        cfg = make_config(d)
        cfg["dedup_hash"]["phash_max_hamming"] = -1  # md5 only, so the re-encoded copy reaches SSCD
        cfg["select"]["blur_drop_pct"] = 0           # the q60 copy is softer and would be cut as blurry first
        cfg["select"]["aesthetic_drop_pct"] = 0
        ctx = _ctx(d, fake_factories(), cfg=cfg)
        run_stages(ctx, PROCESS)
        _, rejected = _accounting(ctx, exp["n_candidates"])
        assert ("select", "duplicate_sscd") in {(s, r) for s, _, r in rejected}, rejected


def test_rescore_then_resume_captions_only_new_images():
    """The cluster fix sequence: filters loosened -> `--stages score,select --force`,
    then caption,caption_score,export WITHOUT --force. Only newly admitted images
    may be captioned, and the re-export removes images of dropped items."""
    with tempfile.TemporaryDirectory() as d:
        exp = build_fake_sources(d)
        cfg = make_config(d)
        cfg["select"]["aesthetic_drop_pct"] = 50          # strict first run
        first = FakeCaptioner()
        ctx = _ctx(d, fake_factories(first), cfg=cfg)
        run_stages(ctx, PROCESS)
        n_first = len(read_jsonl(ctx.manifest("60_select")))
        assert first.items_seen == n_first
        stale = ctx.dataset_dir / "images" / "not_in_dataset.png"
        stale.write_bytes(b"x")

        cfg2 = make_config(d)
        cfg2["select"]["aesthetic_drop_pct"] = 0          # loosened filter
        run_stages(_ctx(d, fake_factories(), cfg=cfg2, force=True), ["score", "select"])
        second = FakeCaptioner()
        ctx2 = _ctx(d, fake_factories(second), cfg=cfg2)
        run_stages(ctx2, ["caption", "caption_score", "export"])
        n_second = len(read_jsonl(ctx2.manifest("60_select")))
        assert n_second > n_first
        assert second.items_seen == n_second - n_first, "already-captioned images must not be redone"
        assert not stale.exists(), "re-export must remove stale images"
        final, _ = _accounting(ctx2, exp["n_candidates"])
        assert len(list((ctx2.dataset_dir / "images").glob("*.png"))) == len(final)


def test_caption_crash_resumes_without_redoing_work():
    with tempfile.TemporaryDirectory() as d:
        exp = build_fake_sources(d)
        crashing = FakeCaptioner(crash_after=1)  # one chunk of 4 succeeds, then the "node dies"
        ctx = _ctx(d, fake_factories(crashing))
        try:
            run_stages(ctx, PROCESS)
            raise AssertionError("expected the simulated failure")
        except RuntimeError as e:
            assert "simulated node failure" in str(e)
        partial = read_jsonl(ctx.work / "manifests" / "70_caption.partial.jsonl")
        assert len(partial) == 4
        healthy = FakeCaptioner()
        ctx2 = _ctx(d, fake_factories(healthy))
        run_stages(ctx2, PROCESS)
        n_select = len(read_jsonl(ctx2.manifest("60_select")))
        assert healthy.items_seen == n_select - 4, "already-captioned images must not be redone"
        _accounting(ctx2, exp["n_candidates"])


def test_finished_stages_are_skipped():
    with tempfile.TemporaryDirectory() as d:
        build_fake_sources(d)
        run_stages(_ctx(d, fake_factories()), PROCESS)

        def boom(ctx):
            raise AssertionError("model factory called for an up-to-date stage")
        ctx = _ctx(d, {k: boom for k in ("detector", "scorer", "sscd", "text_scorer", "captioner")})
        run_stages(ctx, PROCESS[:-1])  # export always reruns; everything else must skip


def test_broken_captioner_fails_fast():
    with tempfile.TemporaryDirectory() as d:
        build_fake_sources(d)
        ctx = _ctx(d, fake_factories(FakeCaptioner(always_garbage=True)))
        try:
            run_stages(ctx, PROCESS)
            raise AssertionError("should stop on a systemic captioning failure")
        except RuntimeError as e:
            assert "systemic" in str(e)


def test_missing_input_manifest_gives_clear_error():
    with tempfile.TemporaryDirectory() as d:
        ctx = _ctx(d, fake_factories())
        try:
            run_stages(ctx, ["crop"])
            raise AssertionError("should complain about the missing detect manifest")
        except RuntimeError as e:
            assert "30_detect" in str(e)
        try:
            run_stages(ctx, ["ingest"])
            raise AssertionError("no images -> clear error")
        except RuntimeError as e:
            assert "fetch" in str(e)


if __name__ == "__main__":
    sys.exit(run_all(dict(globals())))
