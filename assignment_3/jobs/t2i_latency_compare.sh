#!/bin/bash
#SBATCH --job-name=a3_t2i_latency_cmp
#SBATCH --account=cminds_anandi
#SBATCH --partition=cn3_anandi
#SBATCH --qos=anandi
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/t2i/%x_%j.out
#SBATCH --error=logs/t2i/%x_%j.err

# Batch-1 latency: baseline (28 Euler x CFG 4, and 4 steps without CFG) against iSM at 1 / 2 / 4 steps.
# Submit from the assignment_3 folder:  mkdir -p logs/t2i && sbatch jobs/t2i_latency_compare.sh
# iSM rows need t2i/shortcut.py (branch iSM with main merged in). Scratch and warm iSM share the
# architecture, so only the warm run is timed.

export MAMBA_ROOT_PREFIX=/users/student/pg/pg25/yashs/micromamba
eval "$(/users/student/pg/pg25/yashs/.local/bin/micromamba shell hook --shell bash)"
micromamba activate gnr_assignment_env
export PYTHONNOUSERSITE=1
cd "${SLURM_SUBMIT_DIR}"

RUNS=/janaki/common/rishiraj/gnr650_assignment3/runs
OUT=/janaki/common/rishiraj/gnr650_assignment3/eval/latency.jsonl

echo "host $(hostname) | gpus ${CUDA_VISIBLE_DEVICES} | $(date) | $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

python -u tools/latency_compare.py --model ${RUNS}/unet128_v1 --ema 0.9999 --name unet128_v1 --out ${OUT} \
    --setting steps=28,cfg=4 --setting steps=4,cfg=1

if [ -f t2i/shortcut.py ]; then
    python -u tools/latency_compare.py --model ${RUNS}/ism128_warm_v2 --ema 0.9999 --name ism128_warm_v2 --out ${OUT} \
        --setting steps=1 --setting steps=2 --setting steps=4
else
    echo "t2i/shortcut.py not in this checkout: skipping iSM"
fi
