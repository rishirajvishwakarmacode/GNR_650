#!/bin/bash
#SBATCH --job-name=a3_eval_minsnr_extra
#SBATCH --account=itl_proj1
#SBATCH --partition=cn4_mangala
#SBATCH --qos=mangala
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=01:30:00
#SBATCH --output=logs/t2i/%x_%j.out
#SBATCH --error=logs/t2i/%x_%j.err

# Quality eval of extra prajna_checkpoints/ema_<step>.pt (RF, min-SNR-5), appended to the same
# results.jsonl as jobs/eval_all.sh (same 5000 captions / seeds / reference stats / RF settings).
# Latency is not re-measured: same architecture as the 360k checkpoint, so identical.
# ~25 min per checkpoint on the RTX PRO 6000.
#
# Submit from assignment_3 (branch iSM):
#   sbatch jobs/eval_minsnr_extra.sh                   # ema_0400000.pt
#   sbatch jobs/eval_minsnr_extra.sh 0400000 0440000   # several

export MAMBA_ROOT_PREFIX=/users/student/pg/pg25/yashs/micromamba
eval "$(/users/student/pg/pg25/yashs/.local/bin/micromamba shell hook --shell bash)"
micromamba activate gnr_assignment_env
export PYTHONNOUSERSITE=1
cd "${SLURM_SUBMIT_DIR}"
set -e

ROOT=/janaki/common/rishiraj/gnr650_assignment3
EVAL=${ROOT}/eval
OUT=${EVAL}/metrics_final
PRAJNA_DIR=${ROOT}/prajna_checkpoints
WRAP=${EVAL}/wrapped/prajna_minsnr       # created by jobs/eval_all.sh (config.json + tokenizer.json)
STEPS=("$@")
[ ${#STEPS[@]} -eq 0 ] && STEPS=(0400000)
COMMON="--n 5000 --batch-size 64 --seed 0 --out-dir ${OUT}"
RF_SET="--setting steps=28,cfg=4 --setting steps=4,cfg=4 --setting steps=8,cfg=1 --setting steps=2,cfg=4 --setting steps=4,cfg=1"

echo "host $(hostname) | gpus ${CUDA_VISIBLE_DEVICES} | $(date) | $(git rev-parse --short HEAD) | steps ${STEPS[*]}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
[ -f ${WRAP}/config.json ] && [ -f ${WRAP}/tokenizer.json ] || { echo "missing ${WRAP}: run jobs/eval_all.sh first"; exit 1; }
[ -f ${OUT}/ref_val_n5000_seed0_short.npz ] || echo "WARNING: no cached reference stats in ${OUT}; they will be recomputed"

for S in "${STEPS[@]}"; do
    [ -f ${PRAJNA_DIR}/ema_${S}.pt ] || { echo "missing ${PRAJNA_DIR}/ema_${S}.pt"; exit 1; }
    ln -sf ${PRAJNA_DIR}/ema_${S}.pt ${WRAP}/ema_${S}.pt
    python -u tools/evaluate.py --model ${WRAP} --ckpt ema_${S}.pt --ema 0.9999 --name prajna_minsnr_${S#0} \
        ${COMMON} ${RF_SET}
done
echo "done $(date) | appended to ${OUT}/results.jsonl"
