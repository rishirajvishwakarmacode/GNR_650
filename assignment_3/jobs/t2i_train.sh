#!/bin/bash
#SBATCH --job-name=a3_t2i_train
#SBATCH --account=cminds_anandi
#SBATCH --partition=cn3_anandi
#SBATCH --qos=anandi
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=23:59:59
#SBATCH --output=/users/student/pg/pg25/rishiraj/GNR_650/assignment_3/logs/t2i/%x_%j.out
#SBATCH --error=/users/student/pg/pg25/rishiraj/GNR_650/assignment_3/logs/t2i/%x_%j.err

# Main training run. Stops itself after train.max_hours (23.4 h) with a
# checkpoint; resubmit this same script to continue from ckpt_last.pt.
# Watch: <out_dir>/train.log, metrics.jsonl, samples/step_*.png

source /users/student/pg/pg25/rishiraj/miniconda3/etc/profile.d/conda.sh
conda activate gnr_assignment_env
export PYTHONNOUSERSITE=1
cd /users/student/pg/pg25/rishiraj/GNR_650/assignment_3

echo "host $(hostname) | gpus ${CUDA_VISIBLE_DEVICES} | cpus $(nproc) | $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -m t2i.train --config configs/t2i_unet128.json
