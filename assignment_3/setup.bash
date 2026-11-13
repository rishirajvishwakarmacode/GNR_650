#!/usr/bin/env bash
# Prepares this repo for:   python test.py --test-prompts <csv> --output-dir <dir>
#
# Installs the test-time packages into the SAME Python that `python` runs,
# because the grader calls `python test.py` right after this script in the same
# shell; a new conda/virtual env created here would not be active there.
# Then makes sure the model checkpoint is present (downloads it if the repo
# ships only a link) and loads it once as a check.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

echo "[setup] python: $(command -v python) ($(python --version 2>&1))"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

CKPT=checkpoints/final
if [ ! -f "${CKPT}/model.pt" ] && [ -f "${CKPT}/DOWNLOAD_URL" ]; then
    echo "[setup] downloading checkpoint"
    python - "${CKPT}" <<'PY'
import sys, time, urllib.request
from pathlib import Path
ckpt = Path(sys.argv[1])
url = (ckpt / "DOWNLOAD_URL").read_text().strip()
tmp = ckpt / "model.pt.part"
for attempt in range(1, 6):
    try:
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(ckpt / "model.pt")
        break
    except Exception as e:
        print(f"[setup] download attempt {attempt} failed: {e}")
        time.sleep(5 * attempt)
else:
    sys.exit("[setup] could not download the checkpoint")
PY
fi

python - <<'PY'
import torch
from t2i.inference import Generator
print("[setup] torch", torch.__version__, "| CUDA build", torch.version.cuda, "| GPU available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("[setup] device:", torch.cuda.get_device_name(0))
else:
    print("[setup] WARNING: no CUDA GPU visible; generation will run on CPU and be slow")
g = Generator("checkpoints/final")
print(f"[setup] checkpoint OK: {g.params()['total'] / 1e6:.2f}M parameters")
PY
echo "[setup] done"
