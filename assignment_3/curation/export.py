"""Final-stage helpers: caption filtering, stratified split, vocabulary coverage
of TA-style prompts, and dataset statistics. Pure functions (no GPU)."""

from __future__ import annotations

import hashlib
import re
from collections import Counter

import numpy as np

CAPTION_TYPES = ("short", "medium", "long", "template", "human")

ACTION_BUCKETS = [
    ("catching", ("catch", "catching", "fetch")),
    ("jumping", ("jump", "jumping", "leap", "leaping")),
    ("running", ("run", "running", "sprint", "chasing", "chase")),
    ("swimming", ("swim", "swimming", "wading")),
    ("playing", ("play", "playing", "tug")),
    ("walking", ("walk", "walking", "trotting")),
    ("eating", ("eat", "eating", "chewing", "drinking")),
    ("sleeping", ("sleep", "sleeping", "napping")),
    ("lying", ("lying", "laying", "resting", "lies")),
    ("sitting", ("sit", "sitting", "sits")),
    ("standing", ("stand", "standing", "stands")),
]

STOPWORDS = set("a an the of on in at to with and while its it is are by for from into near "
                "over under down up his her their some two three one this that".split())


def tokenize_words(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())


def action_bucket(action):
    words = set(tokenize_words(action or ""))
    for name, keys in ACTION_BUCKETS:
        if words & set(keys):
            return name
    return "other"


def caption_list(row):
    """[(type, text)] for every caption of a row, in a fixed order."""
    caps = row.get("captions", {})
    out = []
    for t in CAPTION_TYPES:
        v = caps.get(t)
        if isinstance(v, str):
            if v:
                out.append((t, v))
        elif v:
            out.extend((t, s) for s in v if s)
    return out


def filter_captions(rows, drop_pct):
    """Drop each caption type's bottom drop_pct % by CLIP alignment score
    (threshold computed per type over the whole dataset). Rows left without a
    short caption are returned as rejects."""
    per_type = {}
    for r in rows:
        for (t, _), s in zip(caption_list(r), r["caption_scores"]):
            per_type.setdefault(t, []).append(s)
    thr = {t: float(np.percentile(v, drop_pct)) for t, v in per_type.items() if v}
    kept, rejects = [], []
    for r in rows:
        caps = {"short": [], "human": []}
        for (t, text), s in zip(caption_list(r), r["caption_scores"]):
            if s < thr[t]:
                continue
            if t in ("short", "human"):
                caps[t].append(text)
            else:
                caps[t] = text
        if not caps["short"]:
            rejects.append({**r, "status": "captions_misaligned"})
            continue
        kept.append({**r, "captions": caps})
    return kept, rejects, thr


def assign_splits(rows, val_frac, seed=0):
    """Deterministic split stratified by (source, action bucket): within each
    stratum, items are ordered by a seeded hash and the first val_frac go to val."""
    strata = {}
    for r in rows:
        key = (r["source"], action_bucket(r.get("fields", {}).get("action")))
        strata.setdefault(key, []).append(r)
    out = []
    for members in strata.values():
        members = sorted(members, key=lambda r: hashlib.sha1(f"{seed}-{r['id']}".encode()).hexdigest())
        n_val = int(round(len(members) * val_frac))
        for i, r in enumerate(members):
            out.append({**r, "split": "val" if i < n_val else "train"})
    return sorted(out, key=lambda r: r["id"])


def vocabulary(rows):
    c = Counter()
    for r in rows:
        for _, text in caption_list(r):
            c.update(tokenize_words(text))
    return c


def prompt_coverage(prompts, vocab, min_freq):
    """For each content word in the prompts: how often it appears in training
    captions. Words below min_freq are what the text encoder cannot learn."""
    words = Counter()
    for p in prompts:
        words.update(w for w in tokenize_words(p) if w not in STOPWORDS)
    rare = {w: vocab.get(w, 0) for w in words if vocab.get(w, 0) < min_freq}
    return {
        "n_prompts": len(prompts),
        "n_content_words": len(words),
        "rare_or_missing": dict(sorted(rare.items(), key=lambda kv: kv[1])),
        "coverage": round(1 - len(rare) / max(len(words), 1), 4),
        "word_freq_in_captions": {w: vocab.get(w, 0) for w in sorted(words)},
    }


def caption_stats(rows):
    lens = {}
    for r in rows:
        for t, text in caption_list(r):
            lens.setdefault(t, []).append(len(text.split()))
    return {t: {"count": len(v), "mean_words": round(float(np.mean(v)), 2),
                "p5": int(np.percentile(v, 5)), "p95": int(np.percentile(v, 95))}
            for t, v in lens.items()}
