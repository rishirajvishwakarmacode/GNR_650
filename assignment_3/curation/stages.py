"""Pipeline stages. Each stage reads the previous stage's manifest, writes its
own manifest of survivors plus a rejects file with a reason per dropped item.

GPU models are built through ctx.factories so tests can swap in fakes.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from collections import Counter
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .common import JsonlAppender, Logger, load_rgb, num_workers, read_jsonl, write_jsonl_atomic

# (stage name, input manifest, output manifest). fetch/models have no manifests.
PIPELINE = [
    ("fetch", None, None),
    ("models", None, None),
    ("ingest", None, "10_ingest"),
    ("dedup_hash", "10_ingest", "20_dedup"),
    ("detect", "20_dedup", "30_detect"),
    ("crop", "30_detect", "40_crop"),
    ("score", "40_crop", "50_score"),
    ("select", "50_score", "60_select"),
    ("caption", "60_select", "70_caption"),
    ("caption_score", "70_caption", "80_caption_score"),
    ("export", "80_caption_score", None),
]
STAGE_NAMES = [s[0] for s in PIPELINE]
GPU_STAGES = {"detect", "score", "caption", "caption_score"}


@dataclass
class Ctx:
    cfg: dict
    data_root: Path
    work: Path
    dataset_dir: Path
    log: Logger
    limit: int | None = None
    force: bool = False
    factories: dict = field(default_factory=dict)
    only_sources: list | None = None  # fetch: restrict to these sources

    def manifest(self, name):
        return self.work / "manifests" / f"{name}.jsonl"

    def rejects(self, stage):
        return self.work / "rejects" / f"{stage}.jsonl"

    def model_file(self, name):
        return self.data_root / "models" / name

    @property
    def workers(self):
        return num_workers(self.cfg.get("num_workers", 0))


def _split_status(ctx, stage, rows):
    ok = [r for r in rows if r.get("status") == "ok"]
    bad = [{"id": r["id"], "source": r.get("source"), "reason": r.get("status"), **_keep_debug(r)}
           for r in rows if r.get("status") != "ok"]
    write_jsonl_atomic(ctx.rejects(stage), bad)
    counts = Counter(_reason_key(b["reason"]) for b in bad)
    ctx.log.info(f"[{stage}] kept {len(ok)} / {len(rows)}; rejected: {dict(counts.most_common())}")
    return ok


def _keep_debug(r):
    return {k: r[k] for k in ("path", "dup_of", "dog_score", "dog_area_frac", "cut_frac", "person_frac",
                              "p_photo", "style", "nonphoto_prob", "aesthetic", "blur", "raw") if k in r}


def _reason_key(reason):
    return reason.split(":")[0] + (":" + reason.split(":")[1] if reason.startswith("error:") else "")


def _loader(dataset, batch_size, workers):
    from torch.utils.data import DataLoader
    n = 0 if workers <= 1 else min(workers, 16)
    if n:
        _raise_open_file_limit()
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=n,
                      collate_fn=collate_skip_bad, persistent_workers=False)


def collate_skip_bad(items):
    """Batch the items that loaded, list the indices of those that did not.

    Returns (batch, bad): batch is None or {"idx": [...], key: stacked tensor or
    list}. Tensors are stacked HERE, in the worker: each tensor sent back from a
    worker costs one open file descriptor, so per-item tensors (128 images x 2
    tensors x prefetch x workers) exhausted the 1024-descriptor limit on the
    cluster ("received 0 items of ancdata")."""
    import torch
    good = [b for b in items if b["ok"]]
    bad = [b["idx"] for b in items if not b["ok"]]
    if not good:
        return None, bad
    batch = {"idx": [b["idx"] for b in good]}
    for key in good[0]:
        if key in ("ok", "idx"):
            continue
        vals = [b[key] for b in good]
        batch[key] = torch.stack(vals) if isinstance(vals[0], torch.Tensor) else vals
    return batch, bad


def _raise_open_file_limit():
    """Lift the soft open-files limit to the hard limit (Linux), for headroom."""
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if hard == resource.RLIM_INFINITY or soft < hard:
            resource.setrlimit(resource.RLIMIT_NOFILE, (hard if hard != resource.RLIM_INFINITY else 65536, hard))
    except (ImportError, ValueError, OSError):
        pass  # Windows, or not permitted: stacking alone keeps descriptor use low


# --------------------------------------------------
# fetch / models (need internet)
# --------------------------------------------------
def stage_fetch(ctx):
    from .sources import SOURCES
    failed = []
    for name, (fetch_fn, _) in SOURCES.items():
        scfg = ctx.cfg["sources"].get(name, {})
        if not scfg.get("enabled", False) or (ctx.only_sources and name not in ctx.only_sources):
            continue
        ctx.log.info(f"[fetch] {name}")
        try:
            fetch_fn(ctx.data_root, scfg, ctx.log.info)
        except Exception as e:  # noqa: BLE001 - keep fetching the other sources
            ctx.log.warn(f"[fetch] {name} FAILED: {type(e).__name__}: {e}")
            failed.append(name)
    if failed:
        raise RuntimeError(f"fetch failed for {failed}; rerun to resume (finished files are skipped)")


def stage_models(ctx):
    from huggingface_hub import list_repo_files, snapshot_download
    from .download import http_download
    from .models import download_ignore_patterns, resolve_model
    c = ctx.cfg
    for repo in (c["detect"]["model"], c["score"]["clip_model"], c["caption"]["model"]):
        ctx.log.info(f"[models] {repo}")
        snapshot_download(repo_id=repo, ignore_patterns=download_ignore_patterns(list_repo_files(repo)))
        ctx.log.info(f"[models] {repo} usable offline at {resolve_model(repo)}")
    if c["score"].get("aesthetic_url"):
        http_download(c["score"]["aesthetic_url"], ctx.model_file("aesthetic_l14_linearMSE.pth"), log=ctx.log.info)
    http_download(c["score"]["sscd_url"], ctx.model_file("sscd_disc_mixup.torchscript.pt"), log=ctx.log.info)


# --------------------------------------------------
# ingest / dedup (CPU)
# --------------------------------------------------
def stage_ingest(ctx):
    from .imagefilters import ingest_one
    from .sources import enumerate_all
    rows = enumerate_all(ctx.data_root, ctx.cfg["sources"], limit=ctx.limit, seed=ctx.cfg.get("seed", 0))
    if not rows:
        raise RuntimeError("no source images found under data_root/raw; did the fetch stage finish?")
    ctx.log.info(f"[ingest] {len(rows)} candidates: {dict(Counter(r['source'] for r in rows))}")
    args = [(r, str(ctx.data_root), ctx.cfg["ingest"]) for r in rows]
    out = _pool_map(ingest_one, args, ctx.workers, ctx.log, "ingest")
    write_jsonl_atomic(ctx.manifest("10_ingest"), _split_status(ctx, "ingest", out))


def _pool_map(fn, args, workers, log, name):
    if workers <= 1:
        return [fn(a) for a in args]
    out = []
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(fn, args, chunksize=32), 1):
            out.append(r)
            if i % 5000 == 0:
                log.info(f"[{name}] {i}/{len(args)}")
    return out


def stage_dedup_hash(ctx):
    from .dedup import cluster_keep, exact_groups, phash_pairs
    rows = read_jsonl(ctx.manifest("10_ingest"))
    pairs = exact_groups([r["md5"] for r in rows])
    n_exact = len(pairs)
    pairs += phash_pairs([r["phash"] for r in rows], ctx.cfg["dedup_hash"]["phash_max_hamming"])
    keep, dup_of = cluster_keep(len(rows), pairs, [r["width"] * r["height"] for r in rows])
    for i, r in enumerate(rows):
        r["status"] = "ok" if i not in dup_of else "duplicate_hash"
        if i in dup_of:
            r["dup_of"] = rows[dup_of[i]]["id"]
    ctx.log.info(f"[dedup_hash] {n_exact} exact + {len(pairs) - n_exact} pHash pairs")
    write_jsonl_atomic(ctx.manifest("20_dedup"), _split_status(ctx, "dedup_hash", rows))


# --------------------------------------------------
# detect (GPU)
# --------------------------------------------------
class _DetectDataset:
    def __init__(self, rows, data_root, size):
        self.rows, self.data_root, self.size = rows, data_root, size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        from .models import owl_preprocess
        try:
            img = load_rgb(Path(self.data_root) / self.rows[i]["path"])
            return {"ok": True, "idx": i, "px": owl_preprocess(img, self.size), "size": img.size}
        except Exception:  # noqa: BLE001
            return {"ok": False, "idx": i}


def default_detector(ctx):
    import torch
    from .models import OwlDetector, resolve_model
    c = ctx.cfg["detect"]
    return OwlDetector(resolve_model(c["model"]), c["queries"], dtype=getattr(torch, c.get("dtype", "bfloat16")))


def stage_detect(ctx):
    import torch
    from .models import oom_safe
    c = ctx.cfg["detect"]
    rows = read_jsonl(ctx.manifest("20_dedup"))
    partial = ctx.work / "manifests" / "30_detect.partial.jsonl"
    done = {r["id"]: r for r in read_jsonl(partial)}
    todo = [r for r in rows if r["id"] not in done]
    ctx.log.info(f"[detect] {len(done)} already done, {len(todo)} to go")
    if todo:
        detector = ctx.factories.get("detector", default_detector)(ctx)
        loader = _loader(_DetectDataset(todo, ctx.data_root, c["image_size"]), c["batch_size"], ctx.workers)
        t0, n = time.time(), 0
        with JsonlAppender(partial) as app:
            for step, (batch, bad) in enumerate(loader, 1):
                for i in bad:
                    app.write({**todo[i], "status": "load_error"})
                n += len(bad)
                if batch is None:
                    continue
                px, sizes = batch["px"], batch["size"]
                dets = oom_safe(lambda s, e: detector(px[s:e], sizes[s:e], c["score_threshold"], c["nms_iou"]),
                                len(sizes), log=ctx.log.info)
                for i, d in zip(batch["idx"], dets):
                    app.write({**todo[i], "dets": d, "status": "ok"})
                n += len(sizes)
                if step % 100 == 0:
                    ctx.log.info(f"[detect] {n}/{len(todo)} ({n / (time.time() - t0):.1f} img/s)")
        done = {r["id"]: r for r in read_jsonl(partial)}
    ordered = [done[r["id"]] for r in rows if r["id"] in done]
    write_jsonl_atomic(ctx.manifest("30_detect"), _split_status(ctx, "detect", ordered))


# --------------------------------------------------
# crop (CPU)
# --------------------------------------------------
def stage_crop(ctx):
    from .crop import crop_one
    rows = read_jsonl(ctx.manifest("30_detect"))
    args = [(r, str(ctx.data_root), str(ctx.work), ctx.cfg["crop"]) for r in rows]
    out = _pool_map(crop_one, args, ctx.workers, ctx.log, "crop")
    order = {r["id"]: i for i, r in enumerate(rows)}
    out.sort(key=lambda r: order[r["id"]])
    write_jsonl_atomic(ctx.manifest("40_crop"), _split_status(ctx, "crop", out))


# --------------------------------------------------
# score (GPU): style zero-shot, aesthetic, CLIP + SSCD embeddings
# --------------------------------------------------
class _CropDataset:
    def __init__(self, rows, work):
        self.rows, self.work = rows, work

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        from .models import CLIP_MEAN, CLIP_STD, IMAGENET_MEAN, IMAGENET_STD, to_tensor
        try:
            img = load_rgb(Path(self.work) / self.rows[i]["crop_path"])
            return {"ok": True, "idx": i, "clip": to_tensor(img, 224, CLIP_MEAN, CLIP_STD),
                    "sscd": to_tensor(img, 288, IMAGENET_MEAN, IMAGENET_STD)}
        except Exception:  # noqa: BLE001
            return {"ok": False, "idx": i}


def default_scorer(ctx, with_aesthetic=True):
    from .models import ClipScorer, resolve_model
    aes = ctx.model_file("aesthetic_l14_linearMSE.pth") if (with_aesthetic and ctx.cfg["score"].get("aesthetic_url")) else None
    return ClipScorer(resolve_model(ctx.cfg["score"]["clip_model"]), aes)


def default_sscd(ctx):
    from .models import SscdEmbedder
    return SscdEmbedder(ctx.model_file("sscd_disc_mixup.torchscript.pt"))


def stage_score(ctx):
    import torch
    from .models import oom_safe
    c = ctx.cfg["score"]
    rows = read_jsonl(ctx.manifest("40_crop"))
    scorer = ctx.factories.get("scorer", default_scorer)(ctx)
    sscd = ctx.factories.get("sscd", default_sscd)(ctx)
    clip_emb, sscd_emb, ids, out = [], [], [], []
    for batch, bad in _loader(_CropDataset(rows, ctx.work), c["batch_size"], ctx.workers):
        for i in bad:
            out.append({**rows[i], "status": "load_error"})
        if batch is None:
            continue
        cpx, spx = batch["clip"], batch["sscd"]

        def run(s, e):
            emb, p, style, nonphoto, aes = scorer.score_images(cpx[s:e])
            se = sscd(spx[s:e])
            return [(emb[k].cpu(), p[k].item(), style[k], nonphoto[k].item(),
                     None if aes is None else aes[k].item(), se[k].cpu()) for k in range(e - s)]
        for i, (emb, p, style, nonphoto, aes, se) in zip(batch["idx"], oom_safe(run, len(batch["idx"]), log=ctx.log.info)):
            r = {**rows[i], "p_photo": round(p, 4), "style": style, "nonphoto_prob": round(nonphoto, 4),
                 "aesthetic": None if aes is None else round(aes, 3), "status": "ok"}
            out.append(r)
            ids.append(r["id"])
            clip_emb.append(emb.numpy().astype(np.float16))
            sscd_emb.append(se.numpy().astype(np.float16))
    emb_dir = ctx.work / "emb"
    emb_dir.mkdir(parents=True, exist_ok=True)
    np.save(emb_dir / "clip_image.npy", np.stack(clip_emb) if clip_emb else np.zeros((0, 768), np.float16))
    np.save(emb_dir / "sscd.npy", np.stack(sscd_emb) if sscd_emb else np.zeros((0, 512), np.float16))
    (emb_dir / "ids.json").write_text(json.dumps(ids), encoding="utf-8")
    write_jsonl_atomic(ctx.manifest("50_score"), _split_status(ctx, "score", out))


def _load_emb(ctx, name):
    ids = json.loads((ctx.work / "emb" / "ids.json").read_text(encoding="utf-8"))
    return {i: k for k, i in enumerate(ids)}, np.load(ctx.work / "emb" / f"{name}.npy")


# --------------------------------------------------
# select (CPU): thresholds + SSCD near-duplicate removal
# --------------------------------------------------
def stage_select(ctx):
    from .dedup import cluster_keep, similar_pairs
    c = ctx.cfg["select"]
    rows = read_jsonl(ctx.manifest("50_score"))
    aes = [r["aesthetic"] for r in rows if r.get("aesthetic") is not None]
    aes_thr = float(np.percentile(aes, c["aesthetic_drop_pct"])) if aes else None
    blur_thr = float(np.percentile([r["blur"] for r in rows], c["blur_drop_pct"])) if rows else 0.0
    ctx.log.info(f"[select] thresholds: non-photo label wins with p<{c['max_nonphoto_prob']}, "
                 f"aesthetic>={aes_thr}, blur>={blur_thr:.1f}")
    for r in rows:
        if r["nonphoto_prob"] >= c["max_nonphoto_prob"]:
            r["status"] = "not_photo"
        elif aes_thr is not None and r["aesthetic"] < aes_thr:
            r["status"] = "low_aesthetic"
        elif r["blur"] < blur_thr:
            r["status"] = "blurry"
    alive = [r for r in rows if r["status"] == "ok"]
    if len(alive) > 1:
        index, emb = _load_emb(ctx, "sscd")
        x = emb[[index[r["id"]] for r in alive]].astype(np.float32)
        pairs = similar_pairs(x, c["sscd_threshold"])
        rank = [((r.get("aesthetic") or 0.0), r["dog_score"]) for r in alive]
        _, dup_of = cluster_keep(len(alive), pairs, rank)
        for i, j in dup_of.items():
            alive[i]["status"] = "duplicate_sscd"
            alive[i]["dup_of"] = alive[j]["id"]
        ctx.log.info(f"[select] SSCD near-duplicate pairs: {len(pairs)}")
    write_jsonl_atomic(ctx.manifest("60_select"), _split_status(ctx, "select", rows))


# --------------------------------------------------
# caption (GPU, VLM)
# --------------------------------------------------
class _CaptionDataset:
    def __init__(self, rows, data_root, size):
        self.rows, self.data_root, self.size = rows, data_root, size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        from PIL import Image
        r = self.rows[i]
        try:
            img = load_rgb(Path(self.data_root) / r["path"]).crop(tuple(r["crop_box"]))
            return {"ok": True, "idx": i, "img": img.resize((self.size, self.size), Image.LANCZOS)}
        except Exception:  # noqa: BLE001
            return {"ok": False, "idx": i}


def default_captioner(ctx):
    from .captioning import HFBackend, VLLMBackend
    from .models import resolve_model
    c = ctx.cfg["caption"]
    path = resolve_model(c["model"])
    if c["backend"] == "vllm":
        return VLLMBackend(path, c["image_size"], c["max_new_tokens"], c["gpu_memory_utilization"])
    return HFBackend(path, c["image_size"], c["max_new_tokens"], c.get("hf_batch_size", 16))


def stage_caption(ctx):
    from .captioning import build_prompt, normalize_caption, parse_caption_json, template_caption
    c = ctx.cfg["caption"]
    min_crop = ctx.cfg["export"]["coco_caption_min_crop_frac"]
    rows = read_jsonl(ctx.manifest("60_select"))
    partial = ctx.work / "manifests" / "70_caption.partial.jsonl"
    done = {r["id"] for r in read_jsonl(partial)}
    todo = [r for r in rows if r["id"] not in done]
    ctx.log.info(f"[caption] {len(done)} already done, {len(todo)} to go")
    if todo:
        backend = ctx.factories.get("captioner", default_captioner)(ctx)
        n, t0 = 0, time.time()
        with JsonlAppender(partial) as app:
            for s in range(0, len(todo), c["chunk_size"]):
                chunk = todo[s:s + c["chunk_size"]]
                good = []  # (index in chunk, PIL image)
                for batch, bad in _loader(_CaptionDataset(chunk, ctx.data_root, c["image_size"]), 32, ctx.workers):
                    if batch is not None:
                        good.extend(zip(batch["idx"], batch["img"]))
                    for i in bad:
                        app.write({"id": chunk[i]["id"], "status": "load_error"})
                prompts = [build_prompt(chunk[i].get("breed"), c["use_breed_hint"]) for i, _ in good]
                items = [(img, p) for (_, img), p in zip(good, prompts)]
                texts = backend.generate(items)
                parsed = [parse_caption_json(t) for t in texts]
                retry = [k for k, p in enumerate(parsed) if p is None]
                if retry:
                    again = backend.generate([items[k] for k in retry], temperature=0.7)
                    for k, t in zip(retry, again):
                        parsed[k] = parse_caption_json(t)
                n_fail = sum(p is None for p in parsed)
                if good and n_fail / len(good) > c["max_fail_rate"]:
                    sample = texts[retry[0]][:500] if retry else ""
                    raise RuntimeError(f"[caption] {n_fail}/{len(good)} outputs unparseable in one chunk; "
                                       f"systemic problem (prompt/model). Example output: {sample!r}")
                for (i, _), p, raw in zip(good, parsed, texts):
                    r = chunk[i]
                    if p is None:
                        app.write({"id": r["id"], "status": "caption_failed", "raw": raw[:300]})
                        continue
                    human = []
                    if r.get("human_captions") and r.get("crop_area_frac", 0) >= min_crop:
                        human = [h for h in (normalize_caption(x, 30) for x in r["human_captions"]) if h]
                    app.write({"id": r["id"], "status": "ok",
                               "fields": {k: p[k] for k in ("num_dogs", "dog_description", "action", "setting", "objects")},
                               "captions": {"short": p["short"], "medium": p["medium"], "long": p["long"],
                                            "template": template_caption(p), "human": human}})
                n += len(chunk)
                ctx.log.info(f"[caption] {n}/{len(todo)} ({n / (time.time() - t0):.2f} img/s, {n_fail} failed in chunk)")
    results = {r["id"]: r for r in read_jsonl(partial)}
    out = []
    for r in rows:
        res = results.get(r["id"])
        if res is None:
            continue
        merged = {**r, **{k: v for k, v in res.items() if k != "id"}}
        out.append(merged)
    write_jsonl_atomic(ctx.manifest("70_caption"), _split_status(ctx, "caption", out))


# --------------------------------------------------
# caption_score (GPU, CLIP text tower)
# --------------------------------------------------
def stage_caption_score(ctx):
    import torch
    from .export import caption_list
    rows = read_jsonl(ctx.manifest("70_caption"))
    scorer = ctx.factories.get("text_scorer", lambda cx: default_scorer(cx, with_aesthetic=False))(ctx)
    index, emb = _load_emb(ctx, "clip_image")
    flat = [(ri, text) for ri, r in enumerate(rows) for _, text in caption_list(r)]
    bs = ctx.cfg["caption_score"]["batch_size"]
    scores = []
    for s in range(0, len(flat), bs):
        part = flat[s:s + bs]
        t = scorer.embed_text([text for _, text in part]).float().cpu()
        im = torch.from_numpy(emb[[index[rows[ri]["id"]] for ri, _ in part]].astype(np.float32))
        scores.extend((100.0 * (t * im).sum(-1)).tolist())
    per_row = [[] for _ in rows]
    for (ri, _), sc in zip(flat, scores):
        per_row[ri].append(round(sc, 3))
    for r, sc in zip(rows, per_row):
        r["caption_scores"] = sc
        r["status"] = "ok"
    write_jsonl_atomic(ctx.manifest("80_caption_score"), rows)
    ctx.log.info(f"[caption_score] scored {len(flat)} captions for {len(rows)} images")


# --------------------------------------------------
# export (CPU): final dataset folder + stats + datasheet
# --------------------------------------------------
def stage_export(ctx):
    from .export import assign_splits, caption_stats, filter_captions, prompt_coverage, vocabulary
    c = ctx.cfg["export"]
    rows = read_jsonl(ctx.manifest("80_caption_score"))
    if not rows:
        raise RuntimeError("[export] nothing to export")
    kept, rejects, thr = filter_captions(rows, ctx.cfg["caption_score"]["drop_pct"])
    write_jsonl_atomic(ctx.rejects("export"), [{"id": r["id"], "source": r["source"], "reason": r["status"]} for r in rejects])
    rows = assign_splits(kept, c["val_frac"], ctx.cfg.get("seed", 0))

    out_dir = ctx.dataset_dir
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    meta = []
    for r in rows:
        dest = img_dir / f"{r['id']}.png"
        if not dest.exists():
            shutil.copy2(ctx.work / r["crop_path"], dest)
        meta.append({"id": r["id"], "file": f"images/{r['id']}.png", "split": r["split"],
                     "source": r["source"], "breed": r.get("breed"), "license": r.get("license"),
                     "captions": r["captions"], "fields": r.get("fields", {}),
                     "scores": {k: r.get(k) for k in ("dog_score", "dog_area_frac", "p_photo", "aesthetic", "blur")},
                     "n_dogs_detected": r.get("n_dogs")})
    write_jsonl_atomic(out_dir / "metadata.jsonl", meta)
    # a re-export after changed filters must not leave images of dropped items behind
    keep = {Path(m["file"]).name for m in meta}
    stale = [p for p in img_dir.glob("*.png") if p.name not in keep]
    for p in stale:
        p.unlink()
    if stale:
        ctx.log.info(f"[export] removed {len(stale)} images of items no longer in the dataset")
    for split in ("train", "val"):
        write_jsonl_atomic(out_dir / f"{split}.jsonl", [m for m in meta if m["split"] == split])

    vocab = vocabulary(rows)
    prompts_file = Path(__file__).resolve().parent.parent / c["prompts_file"]
    prompts = [p.strip() for p in prompts_file.read_text(encoding="utf-8").splitlines()
               if p.strip() and not p.startswith("#")] if prompts_file.exists() else []
    # a word seen 5 times is not learnable; flag prompt words in < coverage_min_freq captions
    coverage = prompt_coverage(prompts, vocab, c.get("coverage_min_freq", c["min_word_freq"]))
    stats = {
        "name": ctx.cfg["name"],
        "n_images": len(meta),
        "splits": dict(Counter(m["split"] for m in meta)),
        "by_source": dict(Counter(m["source"] for m in meta)),
        "top_breeds": dict(Counter(m["breed"] for m in meta if m["breed"]).most_common(30)),
        "n_breeds": len({m["breed"] for m in meta if m["breed"]}),
        "actions": dict(Counter(_bucket(m) for m in meta).most_common()),
        "captions": caption_stats(rows),
        "caption_score_thresholds": thr,
        "vocab_size": len(vocab),
        "vocab_size_freq_ge_min": sum(1 for v in vocab.values() if v >= c["min_word_freq"]),
        "rejects_by_stage": _reject_summary(ctx),
        "prompt_coverage": coverage,
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (out_dir / "datasheet.md").write_text(_datasheet(stats), encoding="utf-8")
    ctx.log.info(f"[export] {len(meta)} images -> {out_dir} (train {stats['splits'].get('train', 0)}, "
                 f"val {stats['splits'].get('val', 0)}); prompt-word coverage {coverage['coverage']}")
    if coverage["rare_or_missing"]:
        ctx.log.warn(f"[export] prompt words rare/missing in captions: {list(coverage['rare_or_missing'])[:30]}")


def _bucket(m):
    from .export import action_bucket
    return action_bucket(m["fields"].get("action"))


def _reject_summary(ctx):
    out = {}
    for name in STAGE_NAMES:
        p = ctx.rejects(name)
        if p.exists():
            out[name] = dict(Counter(_reason_key(r["reason"]) for r in read_jsonl(p)).most_common())
    return out


def _datasheet(s):
    lines = [f"# Datasheet: {s['name']}", "",
             f"- Images: **{s['n_images']}** (train {s['splits'].get('train', 0)}, val {s['splits'].get('val', 0)})",
             f"- Sources: {s['by_source']}",
             f"- Breeds (from source labels): {s['n_breeds']}",
             f"- Action buckets (from VLM `action` field): {s['actions']}",
             f"- Caption vocabulary: {s['vocab_size']} words ({s['vocab_size_freq_ge_min']} seen at least the minimum number of times)",
             f"- TA-style prompt word coverage: {s['prompt_coverage']['coverage']}", "",
             "## Captions per type", "", "| type | count | mean words | p5 | p95 |", "|---|---|---|---|---|"]
    for t, v in s["captions"].items():
        lines.append(f"| {t} | {v['count']} | {v['mean_words']} | {v['p5']} | {v['p95']} |")
    lines += ["", "## Items removed per stage", ""]
    for stage, reasons in s["rejects_by_stage"].items():
        lines.append(f"- **{stage}**: {reasons}")
    lines += ["", "## Prompt words that are rare or missing in captions", "",
              str(s["prompt_coverage"]["rare_or_missing"] or "none"), ""]
    return "\n".join(lines)


STAGES = {
    "fetch": stage_fetch, "models": stage_models, "ingest": stage_ingest,
    "dedup_hash": stage_dedup_hash, "detect": stage_detect, "crop": stage_crop,
    "score": stage_score, "select": stage_select, "caption": stage_caption,
    "caption_score": stage_caption_score, "export": stage_export,
}


def is_up_to_date(ctx, name):
    """A manifest stage is skipped when its output is newer than its input."""
    _, inp, out = next(s for s in PIPELINE if s[0] == name)
    if ctx.force or out is None:
        return False
    out_p = ctx.manifest(out)
    if not out_p.exists():
        return False
    return inp is None or out_p.stat().st_mtime >= ctx.manifest(inp).stat().st_mtime


def run_stages(ctx, names):
    for name in names:
        if is_up_to_date(ctx, name):
            ctx.log.info(f"[{name}] up to date, skipping (use --force to rerun)")
            continue
        _, inp, out = next(s for s in PIPELINE if s[0] == name)
        if inp and not ctx.manifest(inp).exists():
            raise RuntimeError(f"[{name}] needs {ctx.manifest(inp)}; run the earlier stages first")
        partial = ctx.work / "manifests" / f"{out}.partial.jsonl" if out else None
        if ctx.force and partial is not None and partial.exists():
            ctx.log.info(f"[{name}] --force: discarding partial progress {partial.name}")
            partial.unlink()
        t0 = time.time()
        ctx.log.info(f"===== stage {name} =====")
        STAGES[name](ctx)
        ctx.log.info(f"[{name}] finished in {time.time() - t0:.1f} s")
        if name in GPU_STAGES:
            _release_gpu()


def _release_gpu():
    """Free cached GPU memory between stages: vLLM reserves a fraction of the
    card at start-up and fails if OWLv2/CLIP memory is still held."""
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
