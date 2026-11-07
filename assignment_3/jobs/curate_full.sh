#!/bin/bash
#SBATCH --job-name=a3_curate_full
#SBATCH --account=cminds_anandi
#SBATCH --partition=cn3_anandi
#SBATCH --qos=anandi
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=23:59:59
#SBATCH --output=/users/student/pg/pg25/rishiraj/GNR_650/assignment_3/logs/curation/%x_%j.out
#SBATCH --error=/users/student/pg/pg25/rishiraj/GNR_650/assignment_3/logs/curation/%x_%j.err

# Full curation run (all processing stages). Resumable: if the job is killed,
# resubmit it; finished stages are skipped, and detect/caption continue from
# their .partial.jsonl progress files.

source /users/student/pg/pg25/rishiraj/miniconda3/etc/profile.d/conda.sh
conda activate gnr_assignment_env
export PYTHONNOUSERSITE=1  # only the env's packages, never ~/.local
cd /users/student/pg/pg25/rishiraj/GNR_650/assignment_3
CFG=configs/curation_dogs.json
# offline node: never contact the Hub, skip vLLM usage stats / FlashInfer sampler
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_NO_USAGE_STATS=1 VLLM_DO_NOT_TRACK=1 DO_NOT_TRACK=1 VLLM_USE_FLASHINFER_SAMPLER=0

echo "host $(hostname) | gpus ${CUDA_VISIBLE_DEVICES} | cpus $(nproc) | $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -m curation.preflight --config ${CFG} --gpu || { echo "preflight failed"; exit 1; }
# two processes so vLLM starts on a GPU with no memory held by OWLv2/CLIP
python -m curation.run --config ${CFG} --stages ingest,dedup_hash,detect,crop,score,select || exit 1
python -m curation.run --config ${CFG} --stages caption,caption_score,export
