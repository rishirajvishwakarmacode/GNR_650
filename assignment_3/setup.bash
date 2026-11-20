#!/usr/bin/env bash
# Builds a fresh conda environment "gnr_assignment_env" and installs all
# dependencies into it. The grader activates this env before running test.py:
#
#     bash setup.bash
#     conda activate gnr_assignment_env
#     python test.py --test-csv <...> --output-path <...>
#
# Any pre-existing env with this name is deleted and rebuilt from scratch so a
# stale environment with a different configuration is never reused.
set -euo pipefail

ENV_NAME="gnr_assignment_env"
PY_VERSION="3.12"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Make `conda activate` usable inside this non-interactive shell.
CONDA_BASE="$(conda info --base)"
# shellcheck disable=SC1091
source "${CONDA_BASE}/etc/profile.d/conda.sh"

# Move to the base env so the target env can be removed even if it was active.
conda activate base

# Delete any existing env with this name, then create it fresh.
if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    echo "[setup] removing existing conda env '${ENV_NAME}'..."
    conda env remove -y -n "${ENV_NAME}"
fi

echo "[setup] creating conda env '${ENV_NAME}' (python ${PY_VERSION})..."
conda create -y -n "${ENV_NAME}" "python=${PY_VERSION}"

conda activate "${ENV_NAME}"

echo "[setup] installing dependencies..."
python -m pip install --upgrade pip
python -m pip install -r "${SCRIPT_DIR}/requirements.txt"

echo "[setup] verifying installation..."
python - <<'PY'
import torch
print("torch    :", torch.__version__)
print("cuda     :", torch.version.cuda)
print("available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device   :", torch.cuda.get_device_name(0))
import numpy, PIL
print("numpy    :", numpy.__version__)
print("pillow   :", PIL.__version__)
PY

echo "[setup] done. Activate with: conda activate ${ENV_NAME}"
