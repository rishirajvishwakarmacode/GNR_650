#!/bin/bash
#SBATCH --job-name=a3_ism_omega_sweep
#SBATCH --account=itl_proj1
#SBATCH --partition=cn4_mangala
#SBATCH --qos=mangala
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=03:00:00
#SBATCH --output=logs/t2i/%x_%j.out
#SBATCH --error=logs/t2i/%x_%j.err

# Guidance-scale (omega) sweep for the iSM runs: FID / IS / CLIP on the same 5000 val captions
# and seeds as jobs/t2i_eval.sh, so the rows line up with results.jsonl from that job.
# No retraining: omega is a model input, trained on [0, 3.5] (step 0.25). Do not go above 3.5.
# ~110 s per setting at 4 steps and ~200 s at 8 steps on the L40S -> ~37 min per run, ~75 min for both.
#
# Submit from the assignment_3 folder (branch iSM), after ism128_scratch_v2 has finished:
#   cd .../assignment_3 && sbatch jobs/ism_omega_sweep.sh                    # warm + scratch
#   cd .../assignment_3 && sbatch jobs/ism_omega_sweep.sh ism128_warm_v2     # only the named run(s)
# A run whose train.log does not end in "finished at step" is skipped (still training);
# set FORCE=1 to evaluate it anyway:  FORCE=1 sbatch jobs/ism_omega_sweep.sh ism128_scratch_v2

export MAMBA_ROOT_PREFIX=/users/student/pg/pg25/yashs/micromamba
eval "$(/users/student/pg/pg25/yashs/.local/bin/micromamba shell hook --shell bash)"
micromamba activate gnr_assignment_env
export PYTHONNOUSERSITE=1
cd "${SLURM_SUBMIT_DIR}"

RUNS_DIR=/janaki/common/rishiraj/gnr650_assignment3/runs
OUT=/janaki/common/rishiraj/gnr650_assignment3/eval/metrics
RUNS=("$@")
[ ${#RUNS[@]} -eq 0 ] && RUNS=(ism128_warm_v2 ism128_scratch_v2)
STEPS="4 8"
OMEGAS="0 1 1.5 2 2.5 3 3.5"

echo "host $(hostname) | gpus ${CUDA_VISIBLE_DEVICES} | $(date) | $(git rev-parse --short HEAD) | runs ${RUNS[*]}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
[ -f t2i/shortcut.py ] || { echo "t2i/shortcut.py missing: submit from the iSM branch"; exit 1; }

SETTINGS=()
for S in ${STEPS}; do
    for W in ${OMEGAS}; do
        SETTINGS+=(--setting "steps=${S},omega=${W}")
    done
done

for RUN in "${RUNS[@]}"; do
    LOG="${RUNS_DIR}/${RUN}/train.log"
    if [ "${FORCE:-0}" != "1" ] && ! tail -n 1 "${LOG}" 2>/dev/null | grep -q "finished at step"; then
        echo "skip ${RUN}: training not finished (last line: $(tail -n 1 "${LOG}" 2>/dev/null)); FORCE=1 to override"
        continue
    fi
    python -u tools/evaluate.py --model "${RUNS_DIR}/${RUN}" --ema 0.9999 --name "${RUN}" \
        --n 5000 --batch-size 64 --seed 0 --out-dir "${OUT}" "${SETTINGS[@]}"
done
echo "results appended to ${OUT}/results.jsonl | $(date)"
