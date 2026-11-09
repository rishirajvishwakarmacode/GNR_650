"""Resumable HTTP downloads and safe archive extraction."""

from __future__ import annotations

import os
import tarfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

import requests

USER_AGENT = "gnr650-a3-curation/1.0 (academic dataset build)"


class DownloadError(RuntimeError):
    pass


def http_download(url, dest, *, retries=6, timeout=60, chunk=1 << 20,
                  backoff=5.0, log=print, session=None):
    """Download url to dest, resuming from dest.part after interruptions.

    Skips the download if dest already exists. Verifies the final size against
    Content-Length when the server sends one. If the server ignores Range, the
    partial file is discarded and the download restarts.
    """
    dest = Path(dest)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    sess = session or requests.Session()
    last_err = None
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": USER_AGENT}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with sess.get(url, headers=headers, stream=True, timeout=timeout,
                          allow_redirects=True) as r:
                if r.status_code == 416:  # range past end: part is already complete
                    os.replace(part, dest)
                    return dest
                if r.status_code not in (200, 206):
                    raise DownloadError(f"HTTP {r.status_code} for {url}")
                if have and r.status_code == 200:
                    have = 0  # server ignored Range; start over
                total = _expected_total(r, have)
                with open(part, "ab" if have else "wb") as f:
                    for block in r.iter_content(chunk_size=chunk):
                        if block:
                            f.write(block)
            size = part.stat().st_size
            if total is not None and size != total:
                raise DownloadError(f"incomplete: {size}/{total} bytes")
            os.replace(part, dest)
            return dest
        except (requests.RequestException, DownloadError, OSError) as e:
            last_err = e
            log(f"[download] attempt {attempt}/{retries} failed for {url}: {e}")
            if attempt < retries:
                time.sleep(backoff * attempt)
    raise DownloadError(f"giving up on {url}: {last_err}")


def _expected_total(response, have):
    if response.status_code == 206:
        cr = response.headers.get("Content-Range", "")  # bytes a-b/total
        if "/" in cr and cr.rsplit("/", 1)[1].isdigit():
            return int(cr.rsplit("/", 1)[1])
    cl = response.headers.get("Content-Length")
    if cl and cl.isdigit():
        return int(cl) + (have if response.status_code == 206 else 0)
    return None


def download_many(items, *, workers=16, log=print, retries=4, timeout=30, post=None):
    """Download many small files concurrently. items: iterable of (url, dest).
    post(downloaded_path, dest), if given, turns the raw download into dest
    (e.g. shrink a full-size photo); the raw file is then deleted.
    Returns the list of (url, error) that failed; never raises per item."""
    failures = []
    sess = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=workers, pool_maxsize=workers)
    sess.mount("http://", adapter)
    sess.mount("https://", adapter)
    todo = [(u, Path(d)) for u, d in items if not Path(d).exists()]

    def one(url, dest):
        if post is None:
            return http_download(url, dest, retries=retries, timeout=timeout,
                                 backoff=1.0, log=lambda m: None, session=sess)
        raw = dest.with_name(dest.name + ".orig")
        http_download(url, raw, retries=retries, timeout=timeout, backoff=1.0, log=lambda m: None, session=sess)
        try:
            post(raw, dest)
        finally:
            raw.unlink(missing_ok=True)
        return dest

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, u, d): u for u, d in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001 - one bad URL must not stop the batch
                failures.append((futs[fut], str(e)))
            if i % 1000 == 0:
                log(f"[download] {i}/{len(todo)} files, {len(failures)} failed")
    return failures


# --------------------------------------------------
# Archives (downloaded archives are untrusted: no absolute paths, no "..",
# no links, nothing that would land outside out_dir)
# --------------------------------------------------
def _is_safe_member(name):
    p = PurePosixPath(name.replace("\\", "/"))
    return not p.is_absolute() and ".." not in p.parts and not (p.parts and ":" in p.parts[0])


def safe_extract(archive, out_dir, log=print):
    """Extract a .zip / .tar / .tar.gz into out_dir. Idempotent via a marker."""
    archive, out_dir = Path(archive), Path(out_dir)
    marker = out_dir / f".extracted_{archive.name}"
    if marker.exists():
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    name = archive.name.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            bad = [m for m in z.namelist() if not _is_safe_member(m)]
            if bad:
                raise DownloadError(f"{archive}: unsafe member paths, e.g. {bad[:3]}")
            z.extractall(out_dir)
    elif name.endswith((".tar", ".tar.gz", ".tgz")):
        with tarfile.open(archive) as t:
            members = t.getmembers()
            bad = [m.name for m in members
                   if not _is_safe_member(m.name) or m.issym() or m.islnk() or m.isdev()]
            if bad:
                raise DownloadError(f"{archive}: unsafe tar members, e.g. {bad[:3]}")
            if hasattr(tarfile, "data_filter"):  # Python >= 3.11.4 / 3.12
                t.extractall(out_dir, members=members, filter="data")
            else:
                t.extractall(out_dir, members=members)
    else:
        raise DownloadError(f"unknown archive type: {archive}")
    marker.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    log(f"[extract] {archive.name} -> {out_dir}")
    return out_dir
