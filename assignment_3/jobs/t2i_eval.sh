#!/bin/bash
#SBATCH --job-name=a3_t2i_eval
#SBATCH --account=cminds_anandi
#SBATCH --partition=cn3_anandi
#SBATCH --qos=anandi
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=06:00:00
#SBATCH --output=logs/t2i/%x_%j.out
#SBATCH --error=logs/t2i/%x_%j.err

# FID / IS / CLIP score on 5000 val captions, same prompts and seeds for every model.
# Equal-compute comparison: the baseline at its default (28 Euler x CFG 4 = 56 NFE) and at
# 4 / 8 NFE, against iSM at 1 / 2 / 4 / 8 steps (= NFE).
# Submit from the assignment_3 folder of the checkout to evaluate:
#   cd .../assignment_3 && mkdir -p logs/t2i && sbatch jobs/t2i_eval.sh
# iSM rows need t2i/shortcut.py (branch iSM with main merged in); on main they are skipped.
# Needs the FID Inception weights once (login node, see t2i/metrics.py):
#   mkdir -p /janaki/common/rishiraj/gnr650_assignment3/eval_weights && wget -O \
#     /janaki/common/rishiraj/gnr650_assignment3/eval_weights/pt_inception-2015-12-05-6726825d.pth \
#     https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/pt_inception-2015-12-05-6726825d.pth

export MAMBA_ROOT_PREFIX=/users/student/pg/pg25/yashs/micromamba
eval "$(/users/student/pg/pg25/yashs/.local/bin/micromamba shell hook --shell bash)"
micromamba activate gnr_assignment_env
export PYTHONNOUSERSITE=1
cd "${SLURM_SUBMIT_DIR}"

RUNS=/janaki/common/rishiraj/gnr650_assignment3/runs
OUT=/janaki/common/rishiraj/gnr650_assignment3/eval/metrics
COMMON="--n 5000 --batch-size 64 --seed 0 --out-dir ${OUT}"

echo "host $(hostname) | gpus ${CUDA_VISIBLE_DEVICES} | cpus $(nproc) | $(date) | $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

# Baseline rectified flow: 56 NFE default; 4 NFE (4 steps no CFG, 2 steps CFG 4); 8 NFE (8 steps no CFG, 4 steps CFG 4)
python -u tools/evaluate.py --model ${RUNS}/unet128_v1 --ema 0.9999 --name unet128_v1 --floor ${COMMON} \
    --setting steps=28,cfg=4 \
    --setting steps=4,cfg=1 --setting steps=2,cfg=4 \
    --setting steps=8,cfg=1 --setting steps=4,cfg=4

if [ -f t2i/shortcut.py ]; then
    for RUN in ism128_warm_v2 ism128_scratch_v2; do
        python -u tools/evaluate.py --model ${RUNS}/${RUN} --ema 0.9999 --name ${RUN} ${COMMON} \
            --setting steps=1 --setting steps=2 --setting steps=4 --setting steps=8
    done
else
    echo "t2i/shortcut.py not in this checkout: skipping the iSM runs"
fi
echo "results: ${OUT}/results.jsonl | grids: ${OUT}/grid_*.png | $(date)"
