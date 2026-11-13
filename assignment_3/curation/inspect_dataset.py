"""Inspect the exported dataset: integrity checks, statistics, and a
self-contained HTML report with image grids (random sample with captions,
per action, per source, rejected examples per stage/reason, duplicate pairs).

    python -m curation.inspect_dataset --config configs/curation_dogs.json
    # -> <dataset_dir>/inspect/report.html  (open in a browser; images embedded)
    # -> <dataset_dir>/inspect/summary.txt  (also printed; paste it back)

CPU only, no internet: run it on the login node. A few minutes for ~60k images.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

if __package__ in (None, ""):  # started as `python curation/inspect_dataset.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "curation"

from .common import read_jsonl
from .export import action_bucket, caption_list, prompt_coverage, vocabulary

FRAMING = re.compile(r"\b(image|photo|picture|photograph|depicts|shows)\b")
SUBJECT = re.compile(r"\b(dog|dogs|puppy|puppies|pup|pups)\b")


# --------------------------------------------------
# Checks and statistics (pure, unit-tested)
# --------------------------------------------------
def integrity_issues(dataset_dir, meta, expected_size=256, check_images=True, progress=None):
    """Problems that would break or bias training. Empty list = clean."""
    dataset_dir = Path(dataset_dir)
    issues = []
    ids = [m["id"] for m in meta]
    dups = [i for i, c in Counter(ids).items() if c > 1]
    if dups:
        issues.append(f"{len(dups)} ids appear more than once in metadata.jsonl, e.g. {dups[:3]}")
    by_split = defaultdict(set)
    for m in meta:
        by_split[m.get("split")].add(m["id"])
    if set(by_split) - {"train", "val"}:
        issues.append(f"unexpected split values: {sorted(map(str, set(by_split) - {'train', 'val'}))}")
    if by_split["train"] & by_split["val"]:
        issues.append(f"{len(by_split['train'] & by_split['val'])} ids in both train and val")
    for split in ("train", "val"):
        p = dataset_dir / f"{split}.jsonl"
        if not p.exists():
            issues.append(f"missing {p.name}")
        elif {r["id"] for r in read_jsonl(p)} != by_split[split]:
            issues.append(f"{p.name} does not match the '{split}' rows of metadata.jsonl")
    no_short = [m["id"] for m in meta if not m.get("captions", {}).get("short")]
    if no_short:
        issues.append(f"{len(no_short)} images without a short caption, e.g. {no_short[:3]}")
    if check_images:
        from concurrent.futures import ThreadPoolExecutor

        def check(m):  # reads only the PNG header; threads hide network-filesystem latency
            p = dataset_dir / m["file"]
            if not p.exists():
                return "missing", m["id"]
            try:
                with Image.open(p) as im:
                    if im.size != (expected_size, expected_size):
                        return "bad_size", (m["id"], im.size)
            except Exception:  # noqa: BLE001
                return "unreadable", m["id"]
            return None
        found = defaultdict(list)
        with ThreadPoolExecutor(max_workers=32) as ex:
            for k, res in enumerate(ex.map(check, meta, chunksize=64), 1):
                if res:
                    found[res[0]].append(res[1])
                if progress and k % 10000 == 0:
                    progress(f"checked {k}/{len(meta)} images")
        bad_size, missing, unreadable = found["bad_size"], found["missing"], found["unreadable"]
        for name, lst in (("missing image files", missing), ("unreadable images", unreadable),
                          (f"images not {expected_size}x{expected_size}", bad_size)):
            if lst:
                issues.append(f"{len(lst)} {name}, e.g. {lst[:3]}")
        on_disk = {p.name for p in (dataset_dir / "images").glob("*.png")}
        extra = on_disk - {Path(m["file"]).name for m in meta}
        if extra:
            issues.append(f"{len(extra)} image files not listed in metadata.jsonl")
    return issues


def summarize(meta, prompts=(), coverage_min_freq=100):
    rows = [{"captions": m["captions"]} for m in meta]
    vocab = vocabulary(rows)
    shorts = [s for m in meta for s in m["captions"].get("short", [])]
    by_type = defaultdict(list)
    for m in meta:
        for t, text in caption_list(m):
            by_type[t].append(len(text.split()))
    action_src = defaultdict(Counter)
    for m in meta:
        action_src[action_bucket(m.get("fields", {}).get("action"))][m["source"]] += 1
    lic = defaultdict(Counter)
    for m in meta:
        lic[m["source"]][(m.get("license") or "")[:60]] += 1
    return {
        "n_images": len(meta),
        "splits": dict(Counter(m["split"] for m in meta)),
        "by_source": dict(Counter(m["source"] for m in meta).most_common()),
        "actions": {a: sum(c.values()) for a, c in sorted(action_src.items(), key=lambda kv: -sum(kv[1].values()))},
        "action_by_source": {a: dict(c.most_common()) for a, c in action_src.items()},
        "num_dogs_vlm": dict(Counter(m.get("fields", {}).get("num_dogs") for m in meta).most_common()),
        "breed_known_frac": round(sum(1 for m in meta if m.get("breed")) / max(len(meta), 1), 3),
        "top_breeds": dict(Counter(m["breed"] for m in meta if m.get("breed")).most_common(15)),
        "top_settings": dict(Counter(m.get("fields", {}).get("setting") for m in meta).most_common(15)),
        "captions_per_image_mean": round(sum(len(caption_list(m)) for m in meta) / max(len(meta), 1), 2),
        "caption_words": {t: {"n": len(v), "mean": round(sum(v) / len(v), 1), "max": max(v)}
                          for t, v in by_type.items() if v},
        "short_with_framing_words": round(sum(bool(FRAMING.search(s)) for s in shorts) / max(len(shorts), 1), 4),
        "short_mentioning_dog": round(sum(bool(SUBJECT.search(s)) for s in shorts) / max(len(shorts), 1), 4),
        "vocab_size": len(vocab),
        "vocab_ge_5": sum(1 for v in vocab.values() if v >= 5),
        "prompt_coverage": prompt_coverage(list(prompts), vocab, coverage_min_freq) if prompts else None,
        "licenses": {s: dict(c.most_common(3)) for s, c in lic.items()},
    }


def format_summary(s, issues, rejects):
    out = [f"images {s['n_images']}  splits {s['splits']}",
           f"by source {s['by_source']}",
           "actions (bucket: total | by source):"]
    for a, n in s["actions"].items():
        out.append(f"  {a:9s} {n:6d} ({100 * n / max(s['n_images'], 1):4.1f}%) | {s['action_by_source'][a]}")
    out += [f"num_dogs (VLM) {s['num_dogs_vlm']}",
            f"breed label known for {100 * s['breed_known_frac']:.0f}% | top {list(s['top_breeds'].items())[:8]}",
            f"top settings {list(s['top_settings'].items())[:10]}",
            f"captions/image {s['captions_per_image_mean']} | words {s['caption_words']}",
            f"short captions with framing words {100 * s['short_with_framing_words']:.2f}% | "
            f"mentioning dog/puppy {100 * s['short_mentioning_dog']:.1f}%",
            f"vocab {s['vocab_size']} words, {s['vocab_ge_5']} seen >= 5 times"]
    cov = s["prompt_coverage"]
    if cov:
        out.append(f"prompt words seen in < threshold captions: {cov['rare_or_missing'] or 'none'}")
    out.append("rejected per stage: " + json.dumps(rejects))
    out.append("INTEGRITY: " + ("OK" if not issues else f"{len(issues)} problem(s)"))
    out += [f"  - {i}" for i in issues]
    return "\n".join(out)


# --------------------------------------------------
# HTML report
# --------------------------------------------------
def _thumb(path, size=160):
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((size, size))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=80)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:  # noqa: BLE001
        return ""


def _card(src, caption, title=""):
    img = f'<img src="{src}" alt="">' if src else '<div class="missing">no image</div>'
    return (f'<figure title="{html.escape(title)}">{img}'
            f'<figcaption>{html.escape(caption)}</figcaption></figure>')


def _grid(cards):
    return '<div class="grid">' + "".join(cards) + "</div>"


CSS = """
:root{--bg:#fafafa;--fg:#1d1d1f;--muted:#666;--card:#fff;--line:#e3e3e3}
@media (prefers-color-scheme:dark){:root{--bg:#161618;--fg:#ececec;--muted:#9a9a9a;--card:#222226;--line:#333}}
body{background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif;margin:0;padding:16px 24px;max-width:1500px}
h1{font-size:22px}h2{font-size:18px;margin-top:32px;border-bottom:1px solid var(--line);padding-bottom:4px}
h3{font-size:15px;margin:18px 0 6px}pre{background:var(--card);border:1px solid var(--line);padding:12px;overflow-x:auto;font-size:12px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:10px}
figure{margin:0;background:var(--card);border:1px solid var(--line);border-radius:6px;padding:6px}
figure img{width:100%;aspect-ratio:1;object-fit:cover;border-radius:4px;display:block}
figcaption{font-size:12px;color:var(--muted);margin-top:4px;word-wrap:break-word}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:6px}.missing{aspect-ratio:1;display:grid;place-items:center;color:var(--muted)}
.bad{color:#c0392b}.ok{color:#2e8b57}
"""


def build_report(ctx, meta, summary_text, issues, per_group=16, n_random=48, per_reason=12, seed=0):
    rng = random.Random(seed)
    ds = ctx.dataset_dir
    parts = [f"<h1>Dataset inspection: {html.escape(ctx.cfg['name'])}</h1>",
             f'<p class="{"ok" if not issues else "bad"}">Integrity: '
             f'{"no problems found" if not issues else f"{len(issues)} problem(s), see summary"}</p>',
             f"<pre>{html.escape(summary_text)}</pre>"]

    def caps(m):
        c = m["captions"]
        lines = [f"short: {s}" for s in c.get("short", [])] + [f"{t}: {c[t]}" for t in ("medium", "long", "template") if c.get(t)]
        lines += [f"human: {h}" for h in c.get("human", [])]
        return "\n".join(lines)

    parts.append("<h2>Random sample (hover a card for all captions)</h2>")
    sample = rng.sample(meta, min(n_random, len(meta)))
    parts.append(_grid(_card(_thumb(ds / m["file"]), f"[{m['source']}] {m['captions']['short'][0]}", caps(m))
                       for m in sample))

    parts.append("<h2>Per action bucket (do the images show the action?)</h2>")
    by_action = defaultdict(list)
    for m in meta:
        by_action[action_bucket(m.get("fields", {}).get("action"))].append(m)
    for a, ms in sorted(by_action.items(), key=lambda kv: -len(kv[1])):
        pick = rng.sample(ms, min(per_group, len(ms)))
        parts.append(f"<h3>{html.escape(a)} ({len(ms)})</h3>")
        parts.append(_grid(_card(_thumb(ds / m["file"]), m["captions"]["short"][0], caps(m)) for m in pick))

    parts.append("<h2>Per source</h2>")
    by_src = defaultdict(list)
    for m in meta:
        by_src[m["source"]].append(m)
    for s, ms in sorted(by_src.items()):
        pick = rng.sample(ms, min(per_group, len(ms)))
        parts.append(f"<h3>{html.escape(s)} ({len(ms)})</h3>")
        parts.append(_grid(_card(_thumb(ds / m["file"]), m["captions"]["short"][0], caps(m)) for m in pick))

    # rejected examples: the saved crop if the item got that far, else the original photo
    # Original-photo paths from the ingest manifest (every image that passed
    # ingest) and from reject rows that carry a path. No scan of the raw folders:
    # listing 200k+ files on the shared filesystem takes minutes.
    id_to_path = {r["id"]: ctx.data_root / r["path"] for r in read_jsonl(ctx.manifest("10_ingest"))}
    for p in (ctx.work / "rejects").glob("*.jsonl"):
        id_to_path.update({r["id"]: ctx.data_root / r["path"] for r in read_jsonl(p) if r.get("path")})

    def img_for(i):
        crop = ctx.work / "crops" / f"{i}.png"
        return crop if crop.exists() else id_to_path.get(i)

    parts.append("<h2>Rejected examples per stage and reason (are the filters right?)</h2>")
    pairs = []
    for stage_file in sorted((ctx.work / "rejects").glob("*.jsonl")):
        rows = read_jsonl(stage_file)
        by_reason = defaultdict(list)
        for r in rows:
            by_reason[str(r.get("reason", "")).split(":")[0]].append(r)
            if r.get("dup_of"):
                pairs.append((stage_file.stem, r))
        for reason, rs in sorted(by_reason.items(), key=lambda kv: -len(kv[1])):
            pick = rng.sample(rs, min(per_reason, len(rs)))
            parts.append(f"<h3>{html.escape(stage_file.stem)} / {html.escape(reason)} ({len(rs)})</h3>")
            cards = []
            for r in pick:
                p = img_for(r["id"])
                info = ", ".join(f"{k}={r[k]}" for k in ("dog_score", "dog_area_frac", "cut_frac", "person_frac",
                                                         "style", "nonphoto_prob", "aesthetic", "blur") if r.get(k) is not None)
                cards.append(_card(_thumb(p) if p else "", f"[{r.get('source')}] {info}", json.dumps(r)[:600]))
            parts.append(_grid(cards))

    parts.append("<h2>Duplicate pairs (left: dropped, right: kept)</h2>")
    for stage, r in rng.sample(pairs, min(24, len(pairs))):
        a, b = img_for(r["id"]), img_for(r["dup_of"])
        parts.append(f'<h3>{html.escape(stage)}: {html.escape(r["id"])} vs {html.escape(r["dup_of"])}</h3>'
                     f'<div class="pair" style="max-width:420px">{_card(_thumb(a) if a else "", "dropped")}'
                     f'{_card(_thumb(b) if b else "", "kept")}</div>')

    return (f'<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>Dataset inspection</title><style>{CSS}</style></head><body>{''.join(parts)}</body></html>")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--work-dir", default=None, help="same as for curation.run (smoke runs)")
    ap.add_argument("--per-group", type=int, default=16, help="images per action/source grid")
    ap.add_argument("--per-reason", type=int, default=12, help="images per rejection reason")
    ap.add_argument("--no-image-check", action="store_true", help="skip opening every image")
    args = ap.parse_args(argv)

    from .run import build_ctx, load_config
    ctx = build_ctx(load_config(args.config), args.work_dir)
    text, issues, out = inspect(ctx, args.per_group, args.per_reason, not args.no_image_check)
    print(text)
    print(f"\nreport: {out / 'report.html'}")
    return 1 if issues else 0


def inspect(ctx, per_group=16, per_reason=12, check_images=True):
    """Write summary.txt / summary.json / report.html under <dataset>/inspect.
    Returns (summary text, integrity issues, output dir)."""
    import time
    t0 = time.time()

    def step(msg):
        print(f"[inspect {time.time() - t0:6.1f}s] {msg}", flush=True)

    cfg = ctx.cfg
    step(f"reading {ctx.dataset_dir / 'metadata.jsonl'}")
    meta = read_jsonl(ctx.dataset_dir / "metadata.jsonl")
    if not meta:
        raise SystemExit(f"no metadata.jsonl under {ctx.dataset_dir}; run the export stage first")
    ex = cfg["export"]
    pfile = Path(__file__).resolve().parent.parent / ex["prompts_file"]
    prompts = [p.strip() for p in pfile.read_text(encoding="utf-8").splitlines()
               if p.strip() and not p.startswith("#")] if pfile.exists() else []
    step(f"{len(meta)} images; integrity checks" + (" (opening every image, 32 threads)" if check_images else ""))
    issues = integrity_issues(ctx.dataset_dir, meta, cfg["crop"]["out_size"], check_images, progress=step)
    step("statistics")
    summary = summarize(meta, prompts, ex.get("coverage_min_freq", 100))
    rejects = {p.stem: dict(Counter(str(r.get("reason", "")).split(":")[0] for r in read_jsonl(p)).most_common())
               for p in sorted((ctx.work / "rejects").glob("*.jsonl"))}
    text = format_summary(summary, issues, rejects)
    out = ctx.dataset_dir / "inspect"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    (out / "summary.json").write_text(json.dumps({**summary, "issues": issues, "rejects": rejects}, indent=1),
                                      encoding="utf-8")
    step("building report.html (thumbnails)")
    (out / "report.html").write_text(build_report(ctx, meta, text, issues, per_group, per_reason=per_reason),
                                     encoding="utf-8")
    step("done")
    return text, issues, out


if __name__ == "__main__":
    sys.exit(main())
