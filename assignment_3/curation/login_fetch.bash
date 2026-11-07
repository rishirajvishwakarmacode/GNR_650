#!/usr/bin/env bash
# Everything that needs internet, run on the LOGIN node (SLURM compute nodes are
# offline). Safe to rerun: finished downloads are skipped and partial ones resume.
#
# Run it inside tmux (or with nohup) so it survives a dropped SSH session:
#     tmux new -s fetch
#     bash curation/login_fetch.bash 2>&1 | tee logs/curation/login_fetch_$(date +%Y%m%d_%H%M).log
#
# Peak RAM is ~4 GB while the COCO instances JSON is parsed once.
#
# Optional HF token (higher rate limits for the 20k-file Stanford Dogs mirror):
#     read -rs HF_TOKEN && export HF_TOKEN    # paste the token; nothing is echoed or saved
# The token stays in this shell only. Never put it in the config or the repo.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "${SCRIPT_DIR}")"
CFG="${1:-configs/curation_dogs.json}"
cd "${REPO_DIR}"
mkdir -p logs/curation

CONDA_BASE="$(conda info --base)"
# shellcheck disable=SC1091
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate gnr_assignment_env
export PYTHONNOUSERSITE=1
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE

echo "host $(hostname) | $(date)"
python -m curation.preflight --config "${CFG}" --network
python -m curation.run --config "${CFG}" --stages fetch
python -m curation.run --config "${CFG}" --stages models
# confirm the offline jobs will find everything they need
python -m curation.preflight --config "${CFG}" --cached
echo "[login_fetch] done. Next: sbatch jobs/curate_smoke.sh"
