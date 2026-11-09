"""Tests for curation/common.py and curation/download.py (no network: a local
HTTP server with Range support simulates dropped connections).

    python tests/test_curation_common.py
"""

import io
import sys
import tarfile
import tempfile
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from curation_helpers import rand_image, run_all  # noqa: E402

from curation.common import (JsonlAppender, image_id, load_rgb, read_jsonl,  # noqa: E402
                             write_jsonl_atomic)
from curation.download import DownloadError, http_download, safe_extract  # noqa: E402


# --------------------------------------------------
# JSONL
# --------------------------------------------------
def test_jsonl_roundtrip_and_truncated_tail():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "m.jsonl"
        write_jsonl_atomic(p, [{"id": "a", "x": 1}, {"id": "b", "txt": "dog é"}])
        assert [r["id"] for r in read_jsonl(p)] == ["a", "b"]
        with open(p, "a", encoding="utf-8") as f:
            f.write('{"id": "c", "x"')  # job killed mid-write
        assert [r["id"] for r in read_jsonl(p)] == ["a", "b"]
        # appending after a crash must not glue onto the broken line
        with JsonlAppender(p) as app:
            app.write({"id": "d"})
        assert [r["id"] for r in read_jsonl(p)] == ["a", "b", "d"]


def test_jsonl_corrupt_middle_line_raises():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "m.jsonl"
        p.write_text('{"id": "a"}\nGARBAGE\n{"id": "b"}\n', encoding="utf-8")
        try:
            read_jsonl(p)
        except ValueError:
            return
        raise AssertionError("corrupt middle line should raise")


def test_image_id_stable_and_separator_independent():
    assert image_id("coco", "raw/coco/x.jpg") == image_id("coco", "raw\\coco\\x.jpg")
    assert image_id("coco", "a.jpg") != image_id("oxford_pets", "a.jpg")


# --------------------------------------------------
# Image loading
# --------------------------------------------------
def test_load_rgb_exif_rotation_and_modes():
    with tempfile.TemporaryDirectory() as d:
        img = rand_image(320, 200, seed=1)
        exif = Image.Exif()
        exif[0x0112] = 6  # rotate 90 CW on display
        p = Path(d) / "rot.jpg"
        img.save(p, exif=exif)
        assert load_rgb(p).size == (200, 320), "EXIF orientation must be applied"
        rgba = Image.new("RGBA", (50, 40), (255, 0, 0, 0))
        rgba.save(Path(d) / "t.png")
        out = load_rgb(Path(d) / "t.png")
        assert out.mode == "RGB" and out.getpixel((0, 0)) == (255, 255, 255), "transparent -> white"
        Image.new("L", (30, 30), 80).save(Path(d) / "g.png")
        assert load_rgb(Path(d) / "g.png").mode == "RGB"
        Image.new("CMYK", (30, 30)).save(Path(d) / "c.jpg")
        assert load_rgb(Path(d) / "c.jpg").mode == "RGB"
        (Path(d) / "bad.jpg").write_bytes(b"\xff\xd8 truncated")
        try:
            load_rgb(Path(d) / "bad.jpg")
            raise AssertionError("corrupt file should raise")
        except AssertionError:
            raise
        except Exception:
            pass


# --------------------------------------------------
# HTTP download with resume
# --------------------------------------------------
PAYLOAD = bytes(range(256)) * 4000  # ~1 MB


class _Handler(BaseHTTPRequestHandler):
    state = {"drop_first": False, "ignore_range": False, "requests": 0, "fail_n": 0}

    def log_message(self, *a):
        pass

    def do_GET(self):
        st = self.state
        st["requests"] += 1
        if st["fail_n"] > 0:
            st["fail_n"] -= 1
            self.send_response(503)
            self.end_headers()
            return
        start = 0
        rng = self.headers.get("Range")
        if rng and not st["ignore_range"]:
            start = int(rng.split("=")[1].split("-")[0])
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(PAYLOAD) - 1}/{len(PAYLOAD)}")
        else:
            self.send_response(200)
        body = PAYLOAD[start:]
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if st["drop_first"]:
            st["drop_first"] = False
            self.wfile.write(body[: len(body) // 3])  # connection drops mid-transfer
            self.wfile.flush()
            self.close_connection = True
            return
        self.wfile.write(body)


def _serve(**state):
    _Handler.state = {"drop_first": False, "ignore_range": False, "requests": 0, "fail_n": 0, **state}
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/file.bin"


def _quiet(*a):
    pass


def test_download_resumes_after_dropped_connection():
    srv, url = _serve(drop_first=True)
    try:
        with tempfile.TemporaryDirectory() as d:
            out = http_download(url, Path(d) / "f.bin", backoff=0.01, timeout=10, log=_quiet)
            assert out.read_bytes() == PAYLOAD
            assert _Handler.state["requests"] >= 2
            assert not (Path(d) / "f.bin.part").exists()
    finally:
        srv.shutdown()


def test_download_server_ignoring_range_restarts_cleanly():
    srv, url = _serve(ignore_range=True)
    try:
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "f.bin.part").write_bytes(PAYLOAD[:1000])  # stale partial
            out = http_download(url, Path(d) / "f.bin", backoff=0.01, timeout=10, log=_quiet)
            assert out.read_bytes() == PAYLOAD, "must not append a full body to a partial file"
    finally:
        srv.shutdown()


def test_download_retries_on_503_then_gives_up():
    srv, url = _serve(fail_n=2)
    try:
        with tempfile.TemporaryDirectory() as d:
            assert http_download(url, Path(d) / "a.bin", backoff=0.01, log=_quiet).read_bytes() == PAYLOAD
        _Handler.state["fail_n"] = 100
        with tempfile.TemporaryDirectory() as d:
            try:
                http_download(url, Path(d) / "b.bin", retries=2, backoff=0.01, log=_quiet)
                raise AssertionError("should give up")
            except DownloadError:
                pass
    finally:
        srv.shutdown()


def test_download_many_with_post_processing():
    import io as _io
    from curation.download import download_many
    from curation.sources import shrink_image
    global PAYLOAD
    buf = _io.BytesIO()
    rand_image(1600, 1200, seed=9).save(buf, "JPEG")
    old, PAYLOAD = PAYLOAD, buf.getvalue()
    srv, url = _serve()
    try:
        with tempfile.TemporaryDirectory() as d:
            items = [(url, Path(d) / "a" / f"{i}.jpg") for i in range(5)] + [("http://127.0.0.1:9/dead", Path(d) / "a" / "dead.jpg")]
            fails = download_many(items, workers=4, log=_quiet, retries=1,
                                  post=lambda s, t: shrink_image(s, t, 800))
            assert [u for u, _ in fails] == ["http://127.0.0.1:9/dead"], "one bad URL fails alone"
            assert all(Image.open(Path(d) / "a" / f"{i}.jpg").size == (800, 600) for i in range(5))
            assert not list(Path(d).rglob("*.orig")), "raw downloads are deleted after post-processing"
    finally:
        PAYLOAD = old
        srv.shutdown()


def test_download_skips_existing_file():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "done.bin"
        p.write_bytes(b"x")
        assert http_download("http://127.0.0.1:9/never", p, log=_quiet) == p


# --------------------------------------------------
# Archive extraction
# --------------------------------------------------
def test_safe_extract_zip_tar_and_rejects_traversal():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        with zipfile.ZipFile(d / "ok.zip", "w") as z:
            z.writestr("imgs/a.txt", "hello")
        safe_extract(d / "ok.zip", d / "out")
        assert (d / "out" / "imgs" / "a.txt").read_text() == "hello"
        safe_extract(d / "ok.zip", d / "out")  # second call is a no-op (marker)

        with tarfile.open(d / "ok.tar.gz", "w:gz") as t:
            data = b"dog"
            info = tarfile.TarInfo("x/b.txt")
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
        safe_extract(d / "ok.tar.gz", d / "out2")
        assert (d / "out2" / "x" / "b.txt").read_bytes() == b"dog"

        with zipfile.ZipFile(d / "evil.zip", "w") as z:
            z.writestr("../escape.txt", "boom")
        try:
            safe_extract(d / "evil.zip", d / "out3")
            raise AssertionError("path traversal must be rejected")
        except DownloadError:
            assert not (d / "escape.txt").exists()

        with tarfile.open(d / "evil.tar", "w") as t:
            info = tarfile.TarInfo("link")
            info.type = tarfile.SYMTYPE
            info.linkname = "/etc/passwd"
            t.addfile(info)
        try:
            safe_extract(d / "evil.tar", d / "out4")
            raise AssertionError("symlinks must be rejected")
        except DownloadError:
            pass


if __name__ == "__main__":
    sys.exit(run_all(dict(globals())))
