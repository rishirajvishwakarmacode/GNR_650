#!/bin/bash
#SBATCH --job-name=a3_curate_smoke
#SBATCH --account=cminds_anandi
#SBATCH --partition=cn3_anandi
#SBATCH --qos=anandi
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/users/student/pg/pg25/rishiraj/GNR_650/assignment_3/logs/curation/%x_%j.out
#SBATCH --error=/users/student/pg/pg25/rishiraj/GNR_650/assignment_3/logs/curation/%x_%j.err

# Smoke run: unit tests, GPU preflight, then the whole pipeline on 40 images per
# source with the REAL models, in a throwaway work dir. The node has no
# internet: run curation/login_fetch.bash on the login node first.

source /users/student/pg/pg25/rishiraj/miniconda3/etc/profile.d/conda.sh
conda activate gnr_assignment_env
export PYTHONNOUSERSITE=1  # only the env's packages, never ~/.local
cd /users/student/pg/pg25/rishiraj/GNR_650/assignment_3
CFG=configs/curation_dogs.json
SMOKE=/janaki/common/rishiraj/gnr650_a3/smoke_${SLURM_JOB_ID}
# offline node: never contact the Hub, skip vLLM usage stats / FlashInfer sampler
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_NO_USAGE_STATS=1 VLLM_DO_NOT_TRACK=1 DO_NOT_TRACK=1 VLLM_USE_FLASHINFER_SAMPLER=0

echo "host $(hostname) | gpus ${CUDA_VISIBLE_DEVICES} | cpus $(nproc) | $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python tests/run_curation_tests.py || { echo "unit tests failed"; exit 1; }
python -m curation.preflight --config ${CFG} --gpu || { echo "preflight failed"; exit 1; }
python -m curation.run --config ${CFG} --stages ingest,dedup_hash,detect,crop,score,select --limit 40 --work-dir ${SMOKE} || exit 1
python -m curation.run --config ${CFG} --stages caption,caption_score,export --limit 40 --work-dir ${SMOKE}
echo "smoke output: ${SMOKE}/dataset (check stats.json, datasheet.md, a few images + captions)"
