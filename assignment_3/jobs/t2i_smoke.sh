#!/bin/bash
#SBATCH --job-name=a3_t2i_smoke
#SBATCH --account=cminds_anandi
#SBATCH --partition=cn3_anandi
#SBATCH --qos=anandi
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/users/student/pg/pg25/rishiraj/GNR_650/assignment_3/logs/t2i/%x_%j.out
#SBATCH --error=/users/student/pg/pg25/rishiraj/GNR_650/assignment_3/logs/t2i/%x_%j.err

# Before the long run: all tests, latency of the real-size model (random
# weights), then ~300 training steps with the real model on the real data
# (checks throughput, memory, torch.compile, sample grids, checkpoint/resume).
# Needs `python -m t2i.prepare` to have run (login node, CPU).

source /users/student/pg/pg25/rishiraj/miniconda3/etc/profile.d/conda.sh
conda activate gnr_assignment_env
export PYTHONNOUSERSITE=1
cd /users/student/pg/pg25/rishiraj/GNR_650/assignment_3
CFG=configs/t2i_unet128.json

echo "host $(hostname) | gpus ${CUDA_VISIBLE_DEVICES} | cpus $(nproc) | $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python tests/run_tests.py || { echo "tests failed"; exit 1; }
python tools/benchmark_latency.py --config ${CFG}
python -m t2i.train --config ${CFG} --smoke
