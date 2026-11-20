#!/bin/bash
#SBATCH --job-name=a3_eval_all
#SBATCH --account=itl_proj1
#SBATCH --partition=cn4_mangala
#SBATCH --qos=mangala
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=04:00:00
#SBATCH --output=logs/t2i/%x_%j.out
#SBATCH --error=logs/t2i/%x_%j.err

# Final comparison of every model, latency + quality, in one job on one GPU:
#   unet128_v1        RF baseline (runs/unet128_v1, 200k, EMA 0.9999)
#   prajna_minsnr     RF with min-SNR-5 loss weighting (feat branch), prajna_checkpoints/, EMA 0.9999.
#                     Same architecture / tokenizer / data as unet128_v1. Scored at 200k (equal steps with
#                     unet128_v1, isolates the weighting) and 360k (its latest). PRAJNA_STEPS overrides.
#   ism128_scratch_v2 iSM from scratch at 200k (ema_0200000.pt, equal steps with the RF models)
#                     and latest (ckpt_last.pt; 300k once job 67794 has finished)
# Quality: FID / IS / CLIP on the same 5000 val captions + seeds as before (tools/evaluate.py).
# Latency: batch-1 time per image (tools/latency_compare.py).
# RF settings: default 56 NFE and equal-compute 4 / 8 NFE. iSM: 1/2/4/8 steps at omega 3.5
# (best in the scratch sweep, top of the trained range), plus omega 3.0 at 4/8 steps for reference.
# ~2 h on the L40S.
#
# Submit from assignment_3 (branch iSM), after the scratch run has finished:
#   sbatch --dependency=afterany:67794 jobs/eval_all.sh
# Results: ${EVAL}/metrics_final/results.jsonl + grids, ${EVAL}/latency_final.jsonl

export MAMBA_ROOT_PREFIX=/users/student/pg/pg25/yashs/micromamba
eval "$(/users/student/pg/pg25/yashs/.local/bin/micromamba shell hook --shell bash)"
micromamba activate gnr_assignment_env
export PYTHONNOUSERSITE=1
cd "${SLURM_SUBMIT_DIR}"
set -e

ROOT=/janaki/common/rishiraj/gnr650_assignment3
RUNS=${ROOT}/runs
EVAL=${ROOT}/eval
OUT=${EVAL}/metrics_final
LAT=${EVAL}/latency_final.jsonl
PRAJNA_DIR=${ROOT}/prajna_checkpoints
PRAJNA_STEPS=${PRAJNA_STEPS:-"0200000 0360000"}
COMMON="--n 5000 --batch-size 64 --seed 0 --out-dir ${OUT}"

echo "host $(hostname) | gpus ${CUDA_VISIBLE_DEVICES} | $(date) | $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
[ -f t2i/shortcut.py ] || { echo "t2i/shortcut.py missing: submit from the iSM branch"; exit 1; }
tail -n 1 ${RUNS}/ism128_scratch_v2/train.log | grep -q "finished at step" \
    || echo "WARNING: ism128_scratch_v2 has not finished training; evaluating its current ckpt_last.pt"

# prajna_checkpoints has only ema_*.pt: give it the run-dir layout the tools expect
# (config.json + tokenizer.json from unet128_v1: same architecture, vocab 4096, same packed data).
WRAP=${EVAL}/wrapped/prajna_minsnr
mkdir -p ${WRAP}
python - "${RUNS}/unet128_v1/config.json" "${WRAP}" <<'EOF'
import json, sys
cfg = json.load(open(sys.argv[1]))
cfg.update(name="prajna_minsnr", out_dir=sys.argv[2],
           note="wrapper for prajna_checkpoints/ema_*.pt (RF, min-SNR-5 weighting); "
                "config + tokenizer copied from unet128_v1 (same architecture, tokenizer and data)")
json.dump(cfg, open(f"{sys.argv[2]}/config.json", "w"), indent=1)
EOF
cp -f ${RUNS}/unet128_v1/tokenizer.json ${WRAP}/tokenizer.json
ln -sf ${PRAJNA_DIR}/ema_*.pt ${WRAP}/
for S in ${PRAJNA_STEPS}; do
    [ -f ${WRAP}/ema_${S}.pt ] || { echo "missing ${PRAJNA_DIR}/ema_${S}.pt"; exit 1; }
done
prajna() { echo "--model ${WRAP} --ckpt ema_$1.pt --ema 0.9999 --name prajna_minsnr_${1#0}"; }
PRAJNA_LAST=$(echo ${PRAJNA_STEPS} | awk '{print $NF}')
SCRATCH=${RUNS}/ism128_scratch_v2
[ -f ${SCRATCH}/ema_0200000.pt ] || { echo "missing ${SCRATCH}/ema_0200000.pt"; exit 1; }
SCRATCH_STEP=$(python -c "import torch; print(torch.load('${SCRATCH}/ckpt_last.pt', map_location='cpu', weights_only=False)['step'])")
echo "ism128_scratch_v2 latest checkpoint: step ${SCRATCH_STEP}"

RF_SET="--setting steps=28,cfg=4 --setting steps=4,cfg=4 --setting steps=8,cfg=1 --setting steps=2,cfg=4 --setting steps=4,cfg=1"
ISM_SET="--setting steps=1,omega=3.5 --setting steps=2,omega=3.5 --setting steps=4,omega=3.5 --setting steps=8,omega=3.5 --setting steps=4,omega=3 --setting steps=8,omega=3"

echo "===== latency ====="
python -u tools/latency_compare.py --model ${RUNS}/unet128_v1 --ema 0.9999 --name unet128_v1 --out ${LAT} \
    --setting steps=28,cfg=4 --setting steps=4,cfg=1
python -u tools/latency_compare.py $(prajna ${PRAJNA_LAST}) --out ${LAT} --setting steps=28,cfg=4 --setting steps=4,cfg=1
python -u tools/latency_compare.py --model ${SCRATCH} --ema 0.9999 --name ism128_scratch_v2_${SCRATCH_STEP} --out ${LAT} \
    --setting steps=1,omega=3.5 --setting steps=2,omega=3.5 --setting steps=4,omega=3.5 --setting steps=8,omega=3.5

echo "===== quality ====="
python -u tools/evaluate.py --model ${RUNS}/unet128_v1 --ema 0.9999 --name unet128_v1 --floor ${COMMON} ${RF_SET}
for S in ${PRAJNA_STEPS}; do
    python -u tools/evaluate.py $(prajna ${S}) ${COMMON} ${RF_SET}
done
python -u tools/evaluate.py --model ${SCRATCH} --ckpt ema_0200000.pt --ema 0.9999 --name ism128_scratch_v2_200000 \
    ${COMMON} ${ISM_SET}
python -u tools/evaluate.py --model ${SCRATCH} --ema 0.9999 --name ism128_scratch_v2_${SCRATCH_STEP} ${COMMON} ${ISM_SET}
echo "done $(date) | ${OUT}/results.jsonl | ${LAT}"
