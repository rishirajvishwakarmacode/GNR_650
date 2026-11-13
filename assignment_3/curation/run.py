"""CLI for the curation pipeline.

    python -m curation.run --config configs/curation_dogs.json --stages fetch,models
    python -m curation.run --config configs/curation_dogs.json --stages ingest,dedup_hash,crop
    python -m curation.run --config configs/curation_dogs.json --stages all
    python -m curation.run --config configs/curation_dogs.json --stages process --limit 100 --work-dir /tmp/smoke

Stage groups: network = fetch,models; cpu_pre = ingest,dedup_hash; gpu = detect..caption_score;
process = everything after models; all = everything.

fetch/models need internet (login node). Every other stage runs offline: when
no download stage is requested the HF/transformers/vLLM offline variables are set.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if __package__ in (None, ""):  # started as `python curation/run.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "curation"

GROUPS = {
    "network": ["fetch", "models"],
    "cpu_pre": ["ingest", "dedup_hash"],
    "process": ["ingest", "dedup_hash", "detect", "crop", "score", "select", "caption", "caption_score", "export"],
}


def parse_stages(spec, all_names):
    names = []
    for part in spec.split(","):
        part = part.strip()
        if part == "all":
            names += all_names
        elif part in GROUPS:
            names += GROUPS[part]
        elif part in all_names:
            names.append(part)
        else:
            raise SystemExit(f"unknown stage '{part}'. Stages: {all_names}; groups: {list(GROUPS)} or all")
    return [n for n in all_names if n in names]  # always pipeline order, no repeats


NETWORK_STAGES = {"fetch", "models"}

# Processing runs on SLURM nodes without internet. These make HF, transformers
# and vLLM work purely from the local cache and skip usage-stats calls and the
# FlashInfer sampler (which can try to fetch kernels).
OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "VLLM_NO_USAGE_STATS": "1",
    "VLLM_DO_NOT_TRACK": "1",
    "DO_NOT_TRACK": "1",
    "VLLM_USE_FLASHINFER_SAMPLER": "0",
}


def apply_offline_env(stage_names, environ=os.environ):
    """Force offline mode unless a download stage is requested. Returns True if
    offline. Refuses a download stage when the shell already forced offline."""
    wants_network = bool(NETWORK_STAGES & set(stage_names))
    if wants_network:
        if environ.get("HF_HUB_OFFLINE") == "1":
            raise SystemExit(f"stages {sorted(NETWORK_STAGES & set(stage_names))} need internet but "
                             "HF_HUB_OFFLINE=1; run them on the login node in a clean shell")
        return False
    for k, v in OFFLINE_ENV.items():
        environ.setdefault(k, v)
    return True


def apply_hf_home(cfg, environ=os.environ):
    """The config's hf_home always wins over an HF_HOME set in the shell, so
    the login-node download and the offline jobs use the same cache."""
    want = cfg.get("hf_home")
    if not want:
        return None
    old = environ.get("HF_HOME")
    environ["HF_HOME"] = str(want)
    if old and old != str(want):
        print(f"[curation] note: HF_HOME={old} from the shell replaced by config hf_home={want}", flush=True)
    return want


def load_config(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("name", "data_root", "sources", "ingest", "dedup_hash", "detect", "crop", "score",
                "select", "caption", "caption_score", "export"):
        if key not in cfg:
            raise SystemExit(f"config {path} is missing '{key}'")
    return cfg


def build_ctx(cfg, work_dir=None, limit=None, force=False, factories=None, only_sources=None):
    from .common import Logger
    from .stages import Ctx
    data_root = Path(cfg["data_root"])
    work = Path(work_dir) if work_dir else data_root / "work" / cfg["name"]
    dataset_dir = work / "dataset" if work_dir else data_root / "dataset" / cfg["name"]
    log = Logger(work / "logs" / f"curation_{time.strftime('%Y%m%d_%H%M%S')}.log")
    return Ctx(cfg=cfg, data_root=data_root, work=work, dataset_dir=dataset_dir, log=log,
               limit=limit, force=force, factories=factories or {}, only_sources=only_sources)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--stages", required=True, help="comma list of stages / groups")
    ap.add_argument("--limit", type=int, default=None, help="max images per source (smoke runs)")
    ap.add_argument("--work-dir", default=None, help="override work dir (smoke runs); dataset goes inside it")
    ap.add_argument("--force", action="store_true", help="rerun stages even if up to date")
    ap.add_argument("--sources", default=None, help="fetch only these sources (comma list), e.g. open_images")
    args = ap.parse_args(argv)
    only_sources = [s.strip() for s in args.sources.split(",")] if args.sources else None

    cfg = load_config(args.config)
    # HF cache on the big shared disk and offline mode, both set before
    # transformers / huggingface_hub / vllm are imported
    apply_hf_home(cfg)
    from .stages import STAGE_NAMES
    names = parse_stages(args.stages, STAGE_NAMES)
    if only_sources:
        from .sources import SOURCES
        unknown = [s for s in only_sources if s not in SOURCES]
        if unknown:
            raise SystemExit(f"unknown source(s) {unknown}; known: {list(SOURCES)}")
    apply_offline_env(names)
    from .stages import run_stages
    ctx = build_ctx(cfg, args.work_dir, args.limit, args.force, only_sources=only_sources)
    ctx.log.info(f"config={args.config} stages={names} limit={args.limit} work={ctx.work} "
                 f"HF_HOME={os.environ.get('HF_HOME')} HF_HUB_OFFLINE={os.environ.get('HF_HUB_OFFLINE', '0')}")
    (ctx.work / "config_used.json").parent.mkdir(parents=True, exist_ok=True)
    (ctx.work / "config_used.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    try:
        run_stages(ctx, names)
    except Exception as e:
        ctx.log.info(f"FAILED: {type(e).__name__}: {e}")
        raise
    finally:
        ctx.log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
