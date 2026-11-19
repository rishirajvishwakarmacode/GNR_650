#!/bin/bash
#SBATCH --job-name=a3_ism_warm
#SBATCH --account=cminds_anandi
#SBATCH --partition=cn3_anandi
#SBATCH --qos=anandi
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=23:59:59
#SBATCH --output=/users/student/pg/pg25/yashs/gnr/GNR_650/assignment_3/logs/t2i/%x_%j.out
#SBATCH --error=/users/student/pg/pg25/yashs/gnr/GNR_650/assignment_3/logs/t2i/%x_%j.err

# Warm start: iSM initialised from the rectified-flow baseline (unet128_v1 EMA 0.9999), 100k steps.
# Stops itself after train.max_hours (23.4 h) with a checkpoint; resubmit this
# same script to continue from ckpt_last.pt.
# Watch: <out_dir>/train.log, metrics.jsonl, samples/step_*_n{1,2,4,8,128}.png
# Run from the repo root once: mkdir -p assignment_3/logs/t2i   (SLURM will not create it)

export MAMBA_ROOT_PREFIX=/users/student/pg/pg25/yashs/micromamba
eval "$(/users/student/pg/pg25/yashs/.local/bin/micromamba shell hook --shell bash)"
micromamba activate gnr_assignment_env
export PYTHONNOUSERSITE=1
cd /users/student/pg/pg25/yashs/gnr/GNR_650/assignment_3

echo "host $(hostname) | gpus ${CUDA_VISIBLE_DEVICES} | cpus $(nproc) | $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -u -m t2i.train --config configs/t2i_ism128_warm.json
