# BRIEF — GNR650 A3, few-step model work (read this first; details in CONTEXT.md)

**Task:** text→image model trained *from scratch* on our curated dog dataset (76.6k imgs).
Hard limits: **< 50M params**, **≤ 1 s/image on an RTX 5060 (8 GB VRAM, CUDA 13.x, Linux)**.
Grader runs `bash setup.bash` then `python test.py --test-prompts <abs csv> --output-dir <abs dir>`
→ must write `image_<id>.png`. Any failure means a grade of 0. Graded on image quality (FID, IS, CLIP score) and an 8-page CVPR-2027 report.

**State (2026-11-17):**
- Branch `iSM` == `main` @ 4ca4ec0. It does NOT include `feat/diffusion-training-improvements` (bd28881:
  min-SNR/EDM weighting, ODE solvers, 2→1 progressive distill, `verify_assignment_constraints.py`, `--out-dir`).
- Baseline is done: rectified-flow pixel U-Net at 128 px, **45.28M params** (text 5.80M + UNet 39.48M), 200k steps at bs 32
  on L40S, 145 img/s, 13.4 h, val loss EMA 0.0953. Run: `/janaki/common/rishiraj/gnr650_assignment3/runs/unet128_v1`.
  Sampler: 28 Euler steps × CFG 4 = 56 NFE × ~102 GFLOP = **~5.7 TFLOP/image (latency not yet measured on a 3060/5060)**.
- Param headroom: **4.72M**. Extra (d, ω) embedding MLPs cost ~0.13M each.
- No FID/IS/CLIP eval script exists yet. No `checkpoints/final` exported yet.

**Conventions (do not get these wrong):** `x_t = (1-t)·x0 + t·eps`, **t=1 is noise, t=0 is data**, the model predicts `v = eps - x0`,
sampling runs t: 1→0, and `x0_hat = x_t - t·v`. The shortcut-models paper uses the OPPOSITE time direction.

**Method (confirmed by user 2026-11-17): iSM, "Improved Training Technique for Shortcut Models".** ("iCM" was a typo.)
- iCT / consistency models were analysed and rejected as the main method. iCT needs batches of 1–4k and ~10^8 samples (we can do ~10^7),
  has no native CFG (hurts CLIP score), and ignores our converged RF model.
- Plan: **iSM warm-started from the RF EMA**. Add zero-initialised d (step size) and ω (guidance) embeddings, so at init it
  equals the RF model. Then train FM (d=0) plus self-consistency with intrinsic guidance and twin EMA (the code already keeps
  EMA 0.999 / 0.9999). Optional extras: wavelet loss, minibatch OT. One checkpoint gives 1/2/4/8-step sampling with no CFG doubling,
  ≈ 1–8 NFE ≈ 10–100 ms.
- Optional report comparison only: guided consistency distillation from our own RF teacher (LCM-like, ω-conditioned).
  It reuses the same d/ω and x0-parameterisation plumbing.
- Distilling from our own from-scratch teacher stays within the rules (no external weights). Say so explicitly in the report.

**Files to touch:** `t2i/model.py` (UNet.forward emb: add d/ω), `t2i/flow.py` (new loss + sampler),
`t2i/train.py` (loss dispatch, init-from-ckpt, val metric), `t2i/inference.py` + `t2i/export.py` (sample-family dispatch,
extra config keys), `test.py`/`tools/benchmark_latency.py` (overrides), `tests/test_t2i.py`, `configs/` (new json).

**Decisions (2026-11-17):**
- Do NOT rebase onto the feat branch; it is unverified.
- Train BOTH a warm-start and a from-scratch iSM run.
- Only anandi (L40S) and mangala (6000 Pro) are usable, NOT lilavati, so latency is measured there and argued by margin.
- **Never install packages** (the user said so). scipy was installed once and then uninstalled. OT uses a pure-torch auction solver.

**Implemented on branch `iSM` (uncommitted):** `t2i/shortcut.py` (new), model d/w conditioning, train/inference/export/test.py
dispatch, configs `t2i_ism128_{warm,scratch}.json`, 8 new tests (15/15 pass), `jobs/submit_ism.sh` + `jobs/ism_job.sbatch`
(each job runs from a frozen code snapshot in `<out_dir>/code/<ts>`). The CPU dry run on real data with the real warm start was OK.

**Jobs submitted 2026-11-17 (anandi, pending):** 65717 `ism128_warm` (100k steps), 65718 `ism128_scratch` (300k steps).
Runs live in `/janaki/common/rishiraj/gnr650_assignment3/runs/ism128_{warm,scratch}/` (`train.log`, `metrics.jsonl`, `samples/*_n{1,2,4,8,128}.png`, `slurm/`).
Resume after the 23.4 h cap: `bash jobs/submit_ism.sh configs/<cfg> anandi train --resume`.
SLURM caps per GPU: 8 CPUs; 62.9 GB memory on anandi.
The user's 65706/65707 (feat-branch min-SNR jobs) run `--out-dir` from the live checkout, which is now on iSM, so they will fail at start.

**Next:** FID/IS/CLIP eval script; latency benchmark on a trained checkpoint; omega/steps sweep; export the best run to `checkpoints/final`.
