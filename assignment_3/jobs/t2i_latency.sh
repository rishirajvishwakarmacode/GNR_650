#!/bin/bash
#SBATCH --job-name=a3_t2i_latency
#SBATCH --account=cminds_anandi
#SBATCH --partition=cn3_anandi
#SBATCH --qos=anandi
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/users/student/pg/pg25/rishiraj/GNR_650/assignment_3/logs/t2i/%x_%j.out
#SBATCH --error=/users/student/pg/pg25/rishiraj/GNR_650/assignment_3/logs/t2i/%x_%j.err

# Per-image generation latency of the full-size model (weights do not affect
# speed, so random weights are fine before training ends). Tries a few step
# counts so the sampler can be chosen to stay well under 1 s on an RTX 5060.

source /users/student/pg/pg25/rishiraj/miniconda3/etc/profile.d/conda.sh
conda activate gnr_assignment_env
export PYTHONNOUSERSITE=1
cd /users/student/pg/pg25/rishiraj/GNR_650/assignment_3

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
for STEPS in 28 20 12; do
    python tools/benchmark_latency.py --config configs/t2i_unet128.json --steps ${STEPS}
done
