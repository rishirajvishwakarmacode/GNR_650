#!/usr/bin/env bash
#SBATCH --job-name=a3_t2i_minsnr
#SBATCH --account=itl_proj1
#SBATCH --partition=cn4_mangala
#SBATCH --qos=mangala
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=23:59:59
#SBATCH --output=/users/student/pg/pg25/yashs/gnr/GNR_650/assignment_3/logs/t2i/%x_%j.out
#SBATCH --error=/users/student/pg/pg25/yashs/gnr/GNR_650/assignment_3/logs/t2i/%x_%j.err

set -euo pipefail
umask 002

PROJECT_DIR=/users/student/pg/pg25/yashs/gnr/GNR_650/assignment_3
CONFIG=${PROJECT_DIR}/configs/t2i_unet128.json
RUN_ROOT=/janaki/common/rishiraj/gnr650_assignment3/runs
MAMBA=/users/student/pg/pg25/yashs/.local/bin/micromamba

# A fresh submission gets a fresh directory. A Slurm requeue keeps the same
# job ID and therefore safely resumes the same checkpoint. To resume from a
# later submission, explicitly export RUN_ID=<job ID of the original run>.
JOB_TAG=${SLURM_JOB_ID:?This script must be launched with sbatch}
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    JOB_TAG="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
fi
RUN_ID=${RUN_ID:-${JOB_TAG}}
if [[ ! ${RUN_ID} =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "Invalid RUN_ID: ${RUN_ID}" >&2
    exit 2
fi

RUN_DIR=${RUN_ROOT}/unet128_minsnr_job${RUN_ID}
mkdir -p "${RUN_DIR}"
cd "${PROJECT_DIR}"

echo "job_id=${SLURM_JOB_ID}"
echo "run_id=${RUN_ID}"
echo "run_dir=${RUN_DIR}"
echo "host=$(hostname)"
echo "started=$(date --iso-8601=seconds)"
echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

exec "${MAMBA}" run --no-capture-output -n gnr_assignment_env \
    python -u -m t2i.train \
    --config "${CONFIG}" \
    --out-dir "${RUN_DIR}"
