"""Preflight: find everything that would stop the pipeline BEFORE the long run.

    python -m curation.preflight --config configs/curation_dogs.json --network  # login node, before fetch
    python -m curation.preflight --config configs/curation_dogs.json --cached   # login node, after fetch/models
    python -m curation.preflight --config configs/curation_dogs.json --gpu      # offline GPU node (in the job)

Checks every item and prints a table; exits 1 if any FAIL. Nothing is downloaded
or modified except a small temporary file in data_root.
"""

from __future__ import annotations

import argparse
import importlib
import os
import shutil
import sys
import tempfile
from pathlib import Path

RESULTS = []


def check(name, critical=True):
    def deco(fn):
        def run(*a, **k):
            try:
                msg = fn(*a, **k)
                RESULTS.append(("PASS", name, msg or ""))
            except Exception as e:  # noqa: BLE001
                RESULTS.append(("FAIL" if critical else "WARN", name, f"{type(e).__name__}: {e}"))
        return run
    return deco


@check("python >= 3.10")
def c_python():
    assert sys.version_info >= (3, 10), sys.version
    return sys.version.split()[0]


def c_packages(gpu):
    for mod in ["numpy", "PIL", "imagehash", "requests", "huggingface_hub"] + (["torch", "transformers"] if gpu else []):
        check(f"import {mod}")(lambda m=mod: getattr(importlib.import_module(m), "__version__", "ok"))()


@check("data_root writable + free disk")
def c_disk(cfg):
    root = Path(cfg["data_root"])
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=root, delete=True) as f:
        f.write(b"x")
    free = shutil.disk_usage(root).free / 1e9
    need = cfg.get("min_free_disk_gb", 80)
    assert free >= need, f"only {free:.0f} GB free at {root}, want >= {need} GB"
    return f"{free:.0f} GB free at {root}"


@check("PIL decodes JPEG + PNG")
def c_pil():
    from PIL import Image
    import io
    for fmt in ("JPEG", "PNG"):
        buf = io.BytesIO()
        Image.new("RGB", (32, 32), (10, 200, 30)).save(buf, fmt)
        buf.seek(0)
        assert Image.open(buf).convert("RGB").getpixel((5, 5))[1] > 150
    return "ok"


def _square(x):
    return x * x


@check("multiprocessing pool")
def c_pool():
    from multiprocessing import Pool
    with Pool(2) as p:
        assert p.map(_square, [1, 2, 3]) == [1, 4, 9]
    from curation.common import num_workers
    return f"workers={num_workers()} (SLURM_CPUS_PER_TASK={os.environ.get('SLURM_CPUS_PER_TASK')})"


def c_network(cfg):
    import requests
    from curation import sources
    @check("HF token (faster, fewer rate limits on the HF mirror)", critical=False)
    def token():
        from huggingface_hub import get_token
        assert get_token(), "none found; optional: export HF_TOKEN=... before running"
        return "found (value not shown)"
    token()

    urls = {"oxford_pets": sources.OXFORD_PETS, "tsinghua_dogs": sources.TSINGHUA_LOWRES,
            "coco": sources.COCO_ANNOTATIONS,
            "stanford_dogs(HF mirror)": f"https://huggingface.co/datasets/{sources.STANFORD_HF_REPO}/resolve/main/samples.json",
            "aesthetic weights": cfg["score"]["aesthetic_url"], "sscd weights": cfg["score"]["sscd_url"],
            "huggingface.co": f"https://huggingface.co/{cfg['caption']['model']}/resolve/main/config.json"}
    if cfg["sources"].get("stanford_dogs", {}).get("use_official"):
        urls["stanford_dogs(official)"] = sources.STANFORD_OFFICIAL
    if cfg["sources"].get("open_images", {}).get("enabled"):
        urls["open_images annotations"] = sources.OI_FILES["validation"][0]
        urls["open_images image bucket"] = sources.OI_IMAGE_URL.format(split="validation", image_id="0007cebe1b2ba653")
    for name, url in urls.items():
        critical = not name.startswith("stanford_dogs(official)")  # HF mirror is the fallback

        @check(f"reach {name}", critical=critical)
        def one(u=url):
            r = requests.head(u, allow_redirects=True, timeout=30)
            assert r.status_code == 200, f"HTTP {r.status_code}"
            size = r.headers.get("Content-Length")
            return f"200, {int(size) / 1e6:.0f} MB" if size and size.isdigit() else "200"
        one()


def c_models(cfg, data_root):
    from curation.models import resolve_model  # the exact lookup the GPU stages use
    for repo in (cfg["detect"]["model"], cfg["score"]["clip_model"], cfg["caption"]["model"]):
        check(f"model cached: {repo}")(lambda r=repo: resolve_model(r))()
    files = ["sscd_disc_mixup.torchscript.pt"] + (["aesthetic_l14_linearMSE.pth"] if cfg["score"].get("aesthetic_url") else [])
    for f in files:
        check(f"weights file: {f}")(lambda p=data_root / "models" / f: (_exists(p), str(p))[1])()

    @check("SSCD TorchScript loads with this torch")
    def sscd():
        import torch
        from curation.models import load_sscd
        m = load_sscd(data_root / "models" / "sscd_disc_mixup.torchscript.pt", "cpu")
        out = m(torch.zeros(1, 3, 288, 288))
        assert out.shape[-1] == 512, out.shape
        return "ok, 512-d"
    sscd()


def c_raw(cfg, data_root):
    """Every enabled source has images on disk (fetch finished)."""
    from curation.sources import SOURCES
    for name, (_, enum_fn) in SOURCES.items():
        scfg = cfg["sources"].get(name, {})
        if not scfg.get("enabled", False):
            continue

        @check(f"raw data present: {name}")
        def one(fn=enum_fn, s=scfg):
            n = sum(1 for _ in fn(data_root, s))
            assert n > 0, "no images found; run --stages fetch on the login node"
            return f"{n} images"
        one()


def _exists(p):
    assert p.exists(), f"missing {p}; run --stages models on the login node"


def c_gpu(cfg):
    @check("torch built for CUDA 13.x")
    def cuda13():
        import torch
        assert (torch.version.cuda or "").startswith("13."), f"torch {torch.__version__} uses CUDA {torch.version.cuda}"
        return f"torch {torch.__version__}, CUDA {torch.version.cuda}"
    cuda13()

    @check("CUDA available")
    def cuda():
        import torch
        assert torch.cuda.is_available(), ("torch.cuda.is_available() is False; CUDA 13 wheels need "
                                           "NVIDIA driver >= 580 (check nvidia-smi)")
        p = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info()
        return f"{p.name}, cc {p.major}.{p.minor}, {free / 1e9:.1f}/{total / 1e9:.1f} GB free, torch {torch.__version__} cuda {torch.version.cuda}"
    cuda()

    @check("bf16 matmul on GPU")
    def mm():
        import torch
        a = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
        assert torch.isfinite((a @ a).float()).all()
        return "ok"
    mm()

    backend = cfg["caption"]["backend"]
    check(f"caption backend '{backend}' importable", critical=True)(
        lambda: importlib.import_module("vllm" if backend == "vllm" else "transformers").__version__)()
    check("torch DataLoader with workers")(_dataloader_ok)()


class _DS:
    def __len__(self):
        return 8

    def __getitem__(self, i):
        return i


def _dataloader_ok():
    from torch.utils.data import DataLoader
    assert sum(DataLoader(_DS(), batch_size=4, num_workers=2)).sum().item() == 28
    return "ok"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--network", action="store_true", help="login node: source/model URLs reachable")
    ap.add_argument("--cached", action="store_true", help="models in HF cache + raw data on disk (works offline)")
    ap.add_argument("--gpu", action="store_true", help="GPU node: CUDA 13, caption backend; implies --cached")
    args = ap.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from curation.run import apply_hf_home, apply_offline_env, load_config
    cfg = load_config(args.config)
    apply_hf_home(cfg)
    if not args.network:
        apply_offline_env([])  # check exactly what the offline jobs will see

    c_python()
    c_packages(args.gpu)
    c_disk(cfg)
    c_pil()
    c_pool()
    if args.network:
        c_network(cfg)
    if args.cached or args.gpu:
        c_models(cfg, Path(cfg["data_root"]))
        c_raw(cfg, Path(cfg["data_root"]))
    if args.gpu:
        c_gpu(cfg)

    width = max(len(n) for _, n, _ in RESULTS)
    for status, name, msg in RESULTS:
        print(f"{status:4}  {name:<{width}}  {msg}")
    n_fail = sum(s == "FAIL" for s, _, _ in RESULTS)
    print(f"\n{len(RESULTS)} checks, {n_fail} failed, {sum(s == 'WARN' for s, _, _ in RESULTS)} warnings")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
