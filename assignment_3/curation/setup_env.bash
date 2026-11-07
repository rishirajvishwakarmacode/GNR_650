#!/usr/bin/env bash
# Creates the conda env "gnr_assignment_env" for the data-curation pipeline:
# conda provides the env and Python, pip installs the packages inside it
# (latest versions; PyPI torch wheels are CUDA 13 builds).
# Same name as the env the assignment-2 setup.bash built: an existing env of
# that name is upgraded in place unless --fresh is given.
# Run on the login node (needs internet).
#
#     bash curation/setup_env.bash          # create if missing
#     bash curation/setup_env.bash --fresh  # delete and rebuild
set -euo pipefail

# ignore packages in ~/.local so only what is installed in this env is used
export PYTHONNOUSERSITE=1

ENV_NAME="gnr_assignment_env"
PY_VERSION="3.12"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "${SCRIPT_DIR}")"

CONDA_BASE="$(conda info --base)"
# shellcheck disable=SC1091
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate base

if [ "${1:-}" = "--fresh" ] && conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    echo "[setup] removing existing env ${ENV_NAME}"
    conda env remove -y -n "${ENV_NAME}"
fi
if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    # Python from conda-forge: the defaults channel can stop a non-interactive
    # create with a terms-of-service prompt
    conda create -y -n "${ENV_NAME}" --override-channels -c conda-forge "python=${PY_VERSION}" pip
fi
conda activate "${ENV_NAME}"

# make sure pip installs into this env, not a system/user Python
PY_PREFIX="$(python -c 'import sys; print(sys.prefix)')"
if [ "${PY_PREFIX}" != "${CONDA_PREFIX}" ]; then
    echo "[setup] ERROR: python prefix ${PY_PREFIX} is not the env ${CONDA_PREFIX}"; exit 1
fi
echo "[setup] installing with pip into ${CONDA_PREFIX}"

# --no-cache-dir: torch + vllm wheels would otherwise leave several GB in ~/.cache/pip
python -m pip install --no-cache-dir --upgrade pip
python -m pip install --no-cache-dir --upgrade -r "${REPO_DIR}/requirements-curation.txt"

python - <<'PY'
import sys
import torch, transformers, vllm, huggingface_hub, imagehash, PIL, numpy
print("torch          :", torch.__version__, "| cuda", torch.version.cuda)
print("transformers   :", transformers.__version__)
print("vllm           :", vllm.__version__)
print("huggingface_hub:", huggingface_hub.__version__)
print("numpy          :", numpy.__version__, "| pillow", PIL.__version__)
if not (torch.version.cuda or "").startswith("13."):
    sys.exit(f"[setup] ERROR: torch was built for CUDA {torch.version.cuda}, expected 13.x")
PY
echo "[setup] done. conda activate ${ENV_NAME}"
