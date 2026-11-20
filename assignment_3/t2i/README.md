# Text-to-image training improvements

The model is a from-scratch conditional flow-matching U-Net. Its trainable
parameter count and submission interface are unchanged.

## Implemented options

- **Min-SNR-gamma weighting**: enabled in the main config with gamma 5. The
  x0-prediction objective is converted exactly to the model's velocity
  parameterization.
- **VDM++ sigmoid weighting**: select with `--weighting sigmoid`. The default
  is `sigmoid(2 - logSNR)`, including the schedule derivative from the
  paper's weighted objective.
- **EDM weighting and noise sampling**: select with `--weighting edm
  --t-distribution edm_lognormal`. Defaults follow EDM: P_mean=-1.2,
  P_std=1.2, and sigma_data=0.5. The denoiser loss is converted to this
  model's velocity output. EDM network preconditioning is not enabled because
  it changes the model output contract.
- **Cosine probability path**: select with `--path cosine`. The main config
  retains the original linear rectified-flow path.
- **EMA**: the existing multi-decay EMA checkpoints remain the evaluation and
  export weights.
- **Classifier-free guidance**: the existing 10% unconditional-caption dropout
  and batched conditional/unconditional inference remain enabled.
- **Fast ODE solvers**: Euler, midpoint, Heun, and RK4 are selectable through
  `sample.method`, `t2i.export --method`, or `test.py --method`.
  The deterministic EDM rho schedule is available as
  `--time-schedule edm --method heun`.
- **Two-to-one trajectory distillation**: `t2i.distill` initializes a student
  from a trained teacher EMA and learns one student transition for every two
  deterministic teacher transitions. The supplied stage targets 16 to 8 steps.

## Training

From `assignment_3/`:

```bash
python -m t2i.train --config configs/t2i_unet128.json
```

On Slurm, submit the unique-run launcher from the repository root:

```bash
sbatch assignment_3/jobs/t2i_train_unique.sbatch
```

Each submission writes scheduler logs to `assignment_3/logs/t2i/` and training
artifacts to `unet128_minsnr_job<job-id>` under the configured shared runs
root. A scheduler requeue retains the job ID and resumes automatically. To
continue a run in a later allocation, reuse its original ID explicitly:

```bash
sbatch --export=ALL,RUN_ID=<original-job-id> assignment_3/jobs/t2i_train_unique.sbatch
```

Objective comparisons can use the same config:

```bash
python -m t2i.train --config configs/t2i_unet128.json --weighting none --out-dir /path/to/baseline
python -m t2i.train --config configs/t2i_unet128.json --weighting sigmoid --out-dir /path/to/sigmoid
python -m t2i.train --config configs/t2i_unet128.json --weighting edm --t-distribution edm_lognormal --t-shift 1 --out-dir /path/to/edm
```

Use distinct `out_dir` values when running comparisons so automatic resume
does not mix objectives.

The original data-efficient setup samples timesteps from a shifted logit-normal
distribution. For a paper-style uniform-timestep objective, add
`--t-distribution uniform`; this is an ablation because it also changes which
noise levels the model sees most often.

After the base run converges, perform the configured 16-to-8-step stage:

```bash
python -m t2i.distill --teacher-run /path/to/base_run --out-dir /path/to/distilled_run
```

Export either run using the existing exporter. For example:

```bash
python -m t2i.export --run-dir /path/to/distilled_run --out checkpoints/final --method euler
```

Verify the exported model against the assignment's strict limits:

```bash
python tests/verify_assignment_constraints.py --checkpoint-dir checkpoints/final
```

This fails unless total parameters are strictly below 50 million and every
timed batch-size-one generation is strictly below one second. It also checks
RGB output shape and peak allocated VRAM below 8 GiB.

## References

- Hang et al., *Efficient Diffusion Training via Min-SNR Weighting Strategy*,
  ICCV 2023.
- Kingma and Gao, *Understanding Diffusion Objectives as the ELBO with Simple
  Data Augmentation*, NeurIPS 2023.
- Karras et al., *Elucidating the Design Space of Diffusion-Based Generative
  Models*, NeurIPS 2022.
- Nichol and Dhariwal, *Improved Denoising Diffusion Probabilistic Models*,
  ICML 2021.
- Ho and Salimans, *Classifier-Free Diffusion Guidance*, 2022.
- Salimans and Ho, *Progressive Distillation for Fast Sampling of Diffusion
  Models*, ICLR 2022. The implementation here applies its two-to-one
  trajectory-matching idea to this repository's flow ODE.
