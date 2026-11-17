# CONTEXT — GNR650 Assignment 3: full working notes (few-step / iSM / iCM work)

Written 2026-11-17 after a full read of the assignment PDF, `assignment_3/` on branch `iSM`, the
`feat/diffusion-training-improvements` commit, and the shared run directories. Read `BRIEF.md` first.
Paths are relative to `assignment_3/` unless they are absolute.

---------------------------------------------------------------------------------------------------
## 1. Assignment (Assignment-3-2.pdf), essentials

- Pick one visual domain and build a dataset of ≥10,000 images plus an automated curation and labelling pipeline (any pretrained
  models or APIs are allowed *for curation*). Ours is **dogs**.
- Build a text→image model **implemented and trained from scratch**. "Loading pre-trained diffusion backbones or generative
  checkpoints is strictly prohibited." Our own from-scratch teacher used for distillation is fine; document it.
- **< 50M trainable params** (strict), **≤ 1 s per image** on the eval machine: Linux, 8 GB VRAM GPU (e.g. RTX 5060), CUDA 13.x.
  The latency must hold "while preserving visual fidelity and prompt alignment".
- Language: Python or C++.
- Evaluation: image quality on the TA's domain prompts, plus the report. The learning outcomes name **FID, Inception Score, CLIP Score**.
  The TA will "independently verify the reported accuracy, inference time" and other metrics.
- Grader commands, verbatim:
  ```
  bash setup.bash
  python test.py --test-prompts <absolute-path-to-csv> --output-dir <save-directory>
  ```
  The CSV has header `id,prompt`. Write `<output-dir>/image_<id>.png` (e.g. id 5 → `image_5.png`).
  Fails to run / cannot load CSV / needs source edits → **grade 0**.
- Example prompts: "a dog sitting on a bench", "a dog trying to catch a ball while in air", "a dog running down the street".
- Report: CVPR 2027 LaTeX template, ≤ 8 pages of main body (refs and appendix excluded). It must cite all resources, **including AI tools**.
  Missing methodology, architecture, experimental setup or results costs marks.
- Code goes to GitHub; report + link go on Moodle.

---------------------------------------------------------------------------------------------------
## 2. Repo, branches, environments, cluster

- Repo root: `/users/student/pg/pg25/yashs/gnr/GNR_650`. Remote: `github.com/rishirajvishwakarmacode/GNR_650`.
  Teammate: RishiRaj (`rishiraj`), who did the curation and the baseline run. Git user here: `yashs`.
- Branches:
  - `main` = `iSM` = `4ca4ec0` ("Increased the batchsize"). **We are on `iSM`.**
  - `feat/diffusion-training-improvements` = `bd28881` (by yashs, 2026-11-17), one commit on top of main:
    - `t2i/flow.py` refactor: `path_coefficients`, `make_noisy`, `loss_weights` (none/min_snr/sigmoid/elbo/edm), `sample_t`
      distributions (logit_normal/uniform/edm_lognormal), cosine path, `guided_velocity`, `ode_step` (euler/midpoint/heun/rk4),
      EDM time schedule.
    - `t2i/distill.py`: two-to-one progressive distillation (16→8 steps) from the teacher EMA.
    - `train.py` CLI overrides (`--weighting`, `--t-distribution`, `--path`, `--out-dir`, …). The config sets min_snr γ=5 as default.
    - `tests/verify_assignment_constraints.py`: strict <50M, every bs-1 sample <1 s, peak VRAM <8 GiB, RGB uint8.
    - `jobs/t2i_train_unique.sbatch`: per-job run dir `runs/unet128_minsnr_job<ID>`, account `itl_proj1`, partition `cn4_mangala`,
      micromamba env `gnr_assignment_env`.
    - `t2i/README.md` documenting all of the above.
  - That run has not appeared in `/janaki/.../runs` yet (only `unet128_v1`, `unet128_v1_smoke`).
  - **Decision pending:** rebase `iSM` onto the feat branch, or cherry-pick `verify_assignment_constraints.py`, `--out-dir` and the sbatch.
- `.gitignore` (repo root) ignores `*.sh` and `jobs/*`, but `!assignment_3/jobs/*` re-includes ours. `*.npz` and `*.zip` are ignored.
  `checkpoints/` does not exist yet.
- Envs:
  - yashs: `~/.local/bin/micromamba run -n gnr_assignment_env python ...`. It has torch **2.8.0+cu128**, which is NOT CUDA 13.
    That is fine for training, but test-time CUDA-13 behaviour must be checked separately. Login node has no `python` on PATH and no `nvidia-smi`.
  - rishiraj: conda `gnr_assignment_env` (CUDA-13 torch 2.14 per curation README). Not readable by us.
- Test-time deps (`requirements.txt`) are **unpinned**: torch, numpy, pillow, tokenizers. setup.bash pip-installs them into whatever
  `python` is active. Unpinned latest torch is a risk; consider pinning a known-good CUDA-13 wheel before submission.
- SLURM partitions (GRES):
  - `cn1_lilavati` rtx3060×2. **Best available latency proxy for the RTX 5060** (the 3060 is slower, so it gives a conservative number).
  - `cn2_madhava`, `cn4_mangala`, `cn5_water`: RTX PRO 6000 (96 GB, Blackwell).
  - `cn3_anandi`: L40S ×8 (48 GB).
  - rishiraj jobs use account `cminds_anandi`/qos `anandi`. yashs jobs use `itl_proj1`/`cn4_mangala`/qos `mangala`.
  - Compute nodes have **no internet**.

---------------------------------------------------------------------------------------------------
## 3. Data (already built; do not redo)

- Curated dataset: `/janaki/common/rishiraj/gnr650_assignment3/data/dataset/dogs_v1/`. Contents: `metadata.jsonl`, 256 px PNGs,
  `stats.json`, `datasheet.md`.
  - 76,615 images: train 70,486 / val 6,129.
  - Sources: tsinghua 38.8k, stanford 15.9k, open_images 15.8k, oxford_pets 4.0k, coco 2.2k. 150 breeds.
  - Actions are heavily imbalanced: standing 32.8k, sitting 17.6k, lying 12.6k, other 8.7k, running 2.1k, walking 0.9k, …,
    catching 151, swimming 149. `data.action_alpha=0.5` oversamples rare actions.
  - Captions per image (Qwen2.5-VL-7B): 3 short (~7.7 words), 1 medium (~19.6), 1 long (~31.7), 1 template (fields), plus COCO human captions
    when available. Bottom 5% per type by CLIP-L alignment were dropped.
- Curation pipeline: `curation/` (fetch → ingest → dedup → OWLv2 detect → crop → CLIP/aesthetic/SSCD score → select → caption →
  caption_score → export). See `curation/README.md`. CLIP ViT-L/14 is used in filtering, and it is likely the same family as the eval
  CLIP score. Report this as a bias.
- Packed for training: `/janaki/common/rishiraj/gnr650_assignment3/data/packed/dogs_v1_128/`.
  - `train_images.npy` uint8 (70486,128,128,3), 3.46 GB, plus `val_images.npy`, `*_meta.jsonl` (id, source, breed, action bucket, captions).
  - `tokenizer.json`: own BPE, vocab 4096, max_len 64, prompt UNK rate 0.
  - `prepare_report.json`: short captions ≈ 9.8 tokens.
- `t2i/data.py`:
  - `DeviceBatches` puts the WHOLE train split on the GPU (3.5 GB), samples indices with `torch.multinomial(weights)`, applies hflip on GPU,
    and picks captions on CPU via `pick_caption(type_probs)`. Probabilities: short .6, medium .15, long .1, template .1, human .05.
  - `next(batches)` → `(x0 in [-1,1] (B,3,128,128) on device, list[str] captions)`.
  - `PackedDataset` is used for val (memory-mapped).

---------------------------------------------------------------------------------------------------
## 4. Model (`t2i/model.py`), the current architecture

- `TextToImage(vocab, text_cfg, unet_cfg)` = `TextEncoder` + `UNet`.
  - `forward(x, t, ids=None, mask=None, text=None)` returns a **velocity**.
    `text=(tokens, pooled, mask)` lets you precompute text once (the sampler does this).
  - `encode_text(ids, mask)` → `(tokens (B,L,D), pooled (B,D))`. pooled is the masked mean.
- `TextEncoder`: token embedding (padding_idx 0) + learned position embedding + 6× pre-LN `nn.TransformerEncoderLayer`
  (dim 256, 4 heads, mlp 4×, GELU) + LayerNorm.
- `UNet(ch=80, mults=[1,2,3,4], num_res=2, attn_levels=[2,3], head_dim=64)`. Resolutions 128/64/32/16.
  - Self-attention + cross-attention (`AttnBlock`) at 32×32 and 16×16 and in the mid block. It uses `F.scaled_dot_product_attention`,
    with a cross-attention mask from text_mask.
  - `ResBlock`: GN-SiLU-conv, then scale/shift from emb (`norm2(h)*(1+scale)+shift`), then a zero-initialised conv2.
  - **Conditioning vector**: `emb = time_mlp(timestep_embedding(t, ch)) + text_pool(pooled)`, emb_dim = 4·ch = 320.
    `timestep_embedding` multiplies t by 1000 (sinusoidal, max_period 1e4).
    → **The place to add shortcut step size `d` and guidance `ω`** is extra MLPs added to `emb`. Zero-initialise their last Linear so
    a warm-started model is unchanged at init. Cost ≈ Linear(80,320)+Linear(320,320) ≈ 0.13M each.
  - Output conv is zero-initialised.
- Param count (vocab 4096): text **5,804,032** + unet **39,476,883** = **45,280,915**. Headroom to 50M: **4,719,085**.
  Both `train.py` and `tests/test_t2i.py::test_real_config_is_under_50M` enforce < 50M.
- FLOPs (torch FlopCounter, bs 1, 128 px): **~101.9 GFLOP per UNet forward**. The text encoder is negligible.

---------------------------------------------------------------------------------------------------
## 5. Flow / training / inference code paths (branch `iSM` = main)

### `t2i/flow.py` (main version, 77 lines)
- `shift_t(t,k) = k t / (1+(k-1)t)` is the SD3 shift toward noise (k=2).
- `sample_t`: logit-normal(mean 0, std 1) followed by shift, clamped to [1e-5, 1-1e-5].
- `flow_loss(model, x0, ids, mask, t_cfg)`: `xt=(1-t)x0+t·eps`, MSE(v, eps-x0). Unweighted.
- `schedule(steps, shift)` = `shift_t(linspace(1,0,steps+1))`.
- `sample(model, ids, mask, null_ids, null_mask, steps, cfg, shift, size, method, generator, noise, dtype=bf16)`:
  - Encodes text once and batches cond+uncond (2× batch) when cfg≠1.
  - Euler or Heun: `x = x + (t_next - t)·v` (t_next < t, so it steps toward data). Output is clamped to [-1,1].
- `to_uint8`.

### `t2i/train.py` (303 lines)
- `train(cfg)`:
  - Copies the tokenizer and writes config.json into out_dir. Uses `DeviceBatches`. Takes 512 val images with their first short caption.
  - Builds the model, then the EMAs `{0.999, 0.9999}` (deep copies), then fused AdamW.
  - `fit_batch_size` halves the batch until peak memory ≤ 85% of the GPU. On L40S, 64 → 32: peak 40.8 GB at bs 64, 22.5 GB at bs 32.
  - Auto-resumes from `ckpt_last.pt`. Uses `torch.compile` with a fallback to eager.
- Loop:
  - Caption dropout `p_uncond=0.1` → "" (the CFG null caption is the empty string, i.e. `[BOS][EOS]` tokens, not all-pad).
  - `lr_at` = linear warmup then constant 1e-4. grad clip 1.0. `_foreach_lerp_` EMA update.
  - Logs every 50 steps to `metrics.jsonl`.
  - `val_loss` (RF-specific, fixed noise and t) runs every 2000 steps.
  - Sample grid of 16 prompts from `prompts/ta_style_prompts.txt`, using the EMA picked by `ema_for` and `cfg["sample"]`.
  - `ckpt_last.pt` = {step, model, opt, ema{str(decay): sd}, rng_cpu, vocab_size}. `ema_<step>.pt` is written every 20k steps.
  - `max_hours` 23.4 → clean exit with a checkpoint.
- `smoke_overrides` (`--smoke`): 300 steps, bs ≤ 32, out_dir suffixed `_smoke`.
- **Hooks to change for a new objective:** the `flow_loss(fwd, ...)` call (two places: normal and compile fallback), `val_loss`,
  the `sample(...)` call in the grid, `_try_step` (memory probe; it must match the new step's memory: extra no-grad forwards),
  and optional init-from-teacher weights before the EMAs are copied.

### `t2i/export.py`
- Writes `checkpoints/final/{config.json, tokenizer.json, model.pt}`. config keeps **only** `res, text, unet, sample` plus `source`.
  model.pt is the EMA state dict in bf16 (~90 MB, under GitHub's 100 MB file limit).
  **Any new config section the model or sampler needs (e.g. `cond` for d/ω embeddings, `sample.family`) must be added to `keep`.**

### `t2i/inference.py`, `Generator`
- Loads config/tokenizer/model.pt. Per-image noise comes from `torch.Generator().manual_seed(seed)` on CPU, so the result does not depend on batching.
- `__call__(prompts, seeds, **overrides)` calls `flow.sample` with steps/cfg/shift/method. **Needs dispatch for a shortcut/CM sampler.**

### `test.py`
- Robust CSV parsing: BOM, quotes, commas inside prompts, missing header. Seed = int(id). Batches of 16.
  `--steps`, `--cfg` overrides. Prints s/image (excluding model load).
- Requires `checkpoints/final/model.pt` (setup.bash can download it via `checkpoints/final/DOWNLOAD_URL`).

### Tools / tests / jobs
- `tools/benchmark_latency.py`: bs-1 latency (median/p90/max), bs-16 per-image, peak VRAM. `--config` mode uses random weights.
- `tests/run_tests.py`: CPU tests. `tests/test_t2i.py` uses a tiny config (res 32), synthetic dataset, prepare/train/export/test.py end-to-end.
- `jobs/t2i_{smoke,train,latency}.sh` hard-code rishiraj paths and accounts. Copy and adapt rather than edit.

---------------------------------------------------------------------------------------------------
## 6. Baseline results (RF, `runs/unet128_v1`)

- 200,000 steps, bs 32 (auto-reduced from 64), L40S, **145 img/s**, ~13.4 h wall time. Final train loss ≈ 0.085.
  Val loss raw 0.0965 / **EMA 0.0953**, flat since ~170k (plateaued).
- EMA milestones `ema_0020000.pt … ema_0200000.pt` and `ckpt_last.pt` exist. These are the **teacher / warm-start source**.
  `ckpt["ema"]["0.9999"]` is the slow EMA.
- Sample grid at 200k (28 Euler steps, CFG 4, shift 2): clearly dogs with correct scenes (beach, snow, lake, grass, sofa).
  Weaknesses: limb and body distortion on action prompts (jumping, catching), some duplicate or merged bodies.
  The rare-action captions are the weakest.
- Latency: **not yet measured on a 3060/5060.** Estimate: 56 NFE × 102 GFLOP ≈ 5.7 TFLOP/image plus per-step launch overhead,
  plausibly 0.3–0.8 s on a 5060, which is a thin margin. Measure on `cn1_lilavati` with `tools/benchmark_latency.py`.
- **No FID / IS / CLIP-score evaluation script exists.** One is needed for the report regardless of method:
  generate for N val captions, FID against the val set (resize to 299), IS, CLIP score (ViT-L/14 or B/16, documented).
  Use a fixed seed list. This also shows which method actually wins.

---------------------------------------------------------------------------------------------------
## 7. Method notes (from memory of the papers. **Verify exact formulas against the PDFs before finalising**)

### 7.1 Shortcut models (Frans, Hafner, Levine, Abbeel, ICLR 2025, "One Step Diffusion via Shortcut Models")
- Network `s(x_t, t, d)` is conditioned on noise level AND step size d. Training is one network, one phase, from scratch.
- Loss on a minibatch split:
  - ~3/4 of the batch: **flow matching** at d=0, target `x1 - x0` (paper's direction).
  - ~1/4: **self-consistency**: `s(x_t, t, 2d) ≈ ½[s(x_t,t,d) + s(x'_{t+d}, t+d, d)]` with `x'_{t+d} = x_t + d·s(x_t,t,d)`
    and the target stop-gradded.
- d ∈ {1/128, …, 1} (powers of 2, M=128). t sampled on the d grid. At the finest level the targets come from the d=0 (flow) prediction.
- CFG: label dropout for FM. Guidance is applied when building bootstrap targets, so few-step inference needs no CFG pass.
  This is the "compounding guidance" issue that iSM addresses.
- Paper time direction: t=0 is noise, t=1 is data. **Ours is reversed.** In our convention: `x_{t-d} = x_t - d·s(x_t,t,d)`,
  `s(·,·,0) = v = eps - x0`.
- Generalisation that suits our shifted (non-uniform) schedule: any split d = d1 + d2 gives
  `s(x_t,t,d) = [d1·s(x_t,t,d1) + d2·s(x_t - d1·s(x_t,t,d1), t-d1, d2)] / d`
  (average-velocity identity, as in MeanFlow). This lets inference use `schedule(steps, shift=2)` with d_i = t_i - t_{i+1}.

### 7.2 iSM, "Improved Training Technique for Shortcut Models" (Nguyen et al., NeurIPS 2025, arXiv:2510.21250). VERIFIED against the paper HTML 2026-11-17
- Guidance loss (d=0, w>0): ‖s(x_t,t,c,0,w) − (v + w·sg(s(x_t,t,c,0,0) − s(x_t,t,∅,0,0)))‖². The guidance pass uses the online weights with stop-grad.
  w comes from {0, 0.25, …, w_max=3.5}. g^w = s + w(s − s_u), so our old CFG scale 4 corresponds to w=3.
- Consistency target: (1/2)[s⁻(x,t,c,d,w) + s⁻(x',t+d,c,d,w)], same w, θ⁻ = target EMA. The finest level queries d=0. α=β=γ=1.
- Interval guidance: t_interval=0.3. We apply it as guidance OFF near noise (our t > 0.7) in the guidance TARGET. The paper is internally
  inconsistent on its time direction; we followed the SiT/REPA convention (t=0 noise, guidance off near noise).
- Wavelet: Haar, L=5 recursive levels on all sub-bands, equal weights, averaged with the plain MSE.
  **With orthonormal Haar and equal weights this is mathematically identical to MSE** (proven in a test). Our `hf_weight` knob
  (configs use 1.0, i.e. faithful) is the only way to make it non-trivial. A possible ablation.
- sOT: pool K=32 batches, L2 OT plan over the pool, split back. ~4% overhead. Ours uses `auction_assignment` (torch, exact to 1e-3/n):
  0.5–0.8 s per pool of 1024–2048 on CPU.
- Twin EMA: target 0.95, inference 0.9999.
- Paper setup: SiT-XL bs 256, AdamW lr 1e-4, 800k iterations, label dropout 0.1, self-consistency fraction 0.25.
- Ablation (FID N=1/N=4 at 250k): base+IG 9.62/3.17 → +interval 8.49/2.81 → +wavelet 8.12/2.64 → +sOT 7.97/2.23 → +twinEMA 6.56/2.16.
- Final ImageNet-256: 5.27 (1 step), 2.44 (2), 2.05 (4), 1.93 (8), 1.88 (128).
- Not stated in the paper: p(t,d). We use: FM t ~ our shifted logit-normal; SC jump 2d=2^-k with k~U{0..6}, t on the d-grid with t ≥ 2d.

Original (pre-verification) notes:
- Problems identified: (1) compounding guidance, (2) inflexible fixed guidance, (3) frequency bias (blurry, low-frequency),
  (4) divergence from self-consistency (EMA lag), (5) curved trajectories.
- Fixes:
  - **Intrinsic guidance**: the guidance scale ω becomes a network input. ω is sampled during training and targets are built with ω.
    At test time, pick ω with no extra NFE.
  - **Multi-level wavelet loss**: Haar DWT of prediction and target, with weights on the high-frequency sub-bands. Parameter-free.
  - **Scaling optimal transport (sOT)**: minibatch OT pairing of noise↔data (Hungarian on flattened pixels). This straightens paths.
    Pairing must keep each image's caption.
  - **Twin EMA**: a fast EMA (or online weights) for bootstrap targets and a slow EMA for evaluation. Our code already keeps 0.999 and 0.9999.
- Exact target formula for intrinsic guidance and the wavelet weights: CHECK THE PAPER (Sec. 4).

### 7.3 iCT, "Improved Techniques for Training Consistency Models" (Song & Dhariwal, ICLR 2024). Considered and rejected
(The user's earlier mention of "iCM" was a typo for iSM. Kept here as background for the report's related-work and design-choice section.)
- Consistency training from scratch, no teacher. EDM parameterisation: σ∈[0.002, 80], ρ=7, c_skip/c_out boundary condition.
  In RF terms the boundary is free: `f(x_t,t) = x_t - t·v(x_t,t)`.
- Teacher = stop-grad of the current weights (EMA decay 0 for the target). A separate EMA is used for eval.
- Loss: pseudo-Huber `sqrt(‖a-b‖² + c²) - c`, `c = 0.00054·√dim`. For 128×128×3, c ≈ 0.12.
- Weighting λ(σ_i) = 1/(σ_{i+1} - σ_i).
- Discretisation curriculum N(k): 10 → 1280, doubling. Noise-index sampling is a discretised lognormal (P_mean -1.1, P_std 2.0).
- Fourier noise embedding scale 0.02. Dropout 0.3 (CIFAR).
- Reported scale: CIFAR batch 1024 × 400k iterations (~4×10^8 samples). ImageNet-64 batch 4096 × 800k.
  **Our budget ≈ 12.5M samples/day on L40S at 128 px**: 30–60× less. Known instability at small batch.
- No native CFG. 1-step guidance would need a 2-NFE extrapolation in x0 space, which is weak. That hurts the CLIP score.

### 7.4 CM variants that suit us better than iCT
- **Guided consistency distillation (LCM-style)** from our own RF EMA teacher:
  - Teacher ODE step with CFG ω (Euler/Heun on our flow). Student `f(x_t,t,ω) = x_t - t·v_θ`, target from the EMA/stop-grad student
    at the teacher's next point. Skipping-step solver (k-step jumps).
  - ω-conditioning via the same zero-init embedding as iSM. Proven for T2I at 1–4 steps.
- **ECT** ("Consistency Models Made Easy", Geng et al., ICLR 2025): continuous-time CT initialised from a pretrained diffusion model,
  i.e. our RF model, with Δt annealed to 0. Very cheap fine-tuning. Guidance is still an add-on.
- **sCM / sCD** (Lu & Song 2024, TrigFlow) and **MeanFlow** (Geng et al. 2025): continuous-time, need **JVP** through the U-Net.
  `F.scaled_dot_product_attention` flash/mem-efficient backends lack forward-mode AD, so they need a math fallback or a custom attention.
  `torch.compile` + `torch.func.jvp` is fragile. Higher engineering risk. MeanFlow has built-in CFG and 1-NFE results from scratch;
  it is the closest relative of shortcut models.
- The feat branch's `t2i/distill.py` (progressive 2→1) is a distillation precedent already in the repo, and a usable baseline row for the report.

### 7.5 Verdict and reasoning. **User confirmed iSM as the method (2026-11-17)**
1. **Latency is solvable by any few-step method.** 1–4 NFE without CFG doubling ≈ 0.1–0.4 TFLOP ≈ tens of ms on a 5060.
   Few-step therefore buys margin, not much else. Param headroom (4.7M) is the binding constraint, not FLOPs.
2. **Quality and text alignment decide the grade.** A 28-step RF with CFG 4 is a strong reference. 1-step models trained on ~10^7 samples
   will usually lose FID to it. Report a steps-vs-FID/CLIP/latency curve and pick the operating point (likely 2–4 steps).
3. **iCT from scratch:** worst fit (compute, batch-size variance, no CFG, discards the teacher).
   **CM distilled/tuned from our RF:** good fit.
   **iSM warm-started from our RF:** good fit. One checkpoint covers 1…N steps with intrinsic guidance. Discrete bootstrap means no JVP,
   so it works with SDPA flash + torch.compile. Its parameterisation (d=0 ≡ RF velocity) maps 1:1 onto the existing code.
4. Suggested plan: implement shared plumbing once (d/ω embeddings, x0 = x_t - t·v, `sample.family` dispatch in inference/export,
   eval script), then:
   - (A) iSM warm-start, the main method.
   - (B) Guided CD from the RF teacher, the CM comparison, only if time allows.
   - (C) Ablations for the report: vanilla shortcut → +intrinsic guidance → +twin EMA → +wavelet → +sOT.
   - Optionally (D): iSM from scratch at a reduced budget to show warm-start benefit.

---------------------------------------------------------------------------------------------------
## 8. Implementation (DONE 2026-11-17; the original sketch below is kept for reference)
- `t2i/shortcut.py`: `haar_dwt`, `wavelet_mse`, `ism_loss`, `auction_assignment`, `OTBatches`, `sample_shortcut`, `is_shortcut_steps`.
- `t2i/model.py`:
  - UNet kwargs `step_cond`, `guidance_cond`, `step_levels`=7, `guidance_max`=3.5.
  - `d_mlp`/`w_mlp` (last layer zero-init) added to emb. `step_code(d) = log2(1/d)/7`, with d=0 and d=1/128 both → 1.
  - None d/w → zeros. 45,538,195 params.
- `t2i/train.py`:
  - `method` ("flow"|"ism"); `init_from` {path, ema} (strict except d_/w_mlp keys, skipped when resuming);
  - target EMA = `emas[ism.target_ema]`, compiled separately;
  - `fit_batch_size` probes with the real iSM loss; OTBatches wraps DeviceBatches;
  - loss parts logged as `loss_fm`/`loss_guid`/`loss_sc`;
  - grids per step count in `sample.grid_steps`;
  - val loss is RF at d=0, w=0.
- Inference: `sample.family` "shortcut" → `sample_shortcut(steps, omega)`. Power-of-2 steps ≤ 128 use the uniform grid, otherwise flow Euler on the shifted schedule.
  `--omega` is exposed in test.py, export and the benchmark. Export drops `grid_steps` and records `method`.
- Cost per step ≈ 1 grad pass on B + no-grad 2·(0.75B) guidance + 2·(0.25B) targets ≈ 1.67× an RF step.

### Original sketch

- **model.py**:
  - `UNet.__init__` gets `self.d_mlp` and `self.w_mlp` (same shape as time_mlp, last Linear zero-init).
  - `forward(x, t, text, mask, pooled, d=None, w=None)`: `emb += d_mlp(timestep_embedding(d)) + w_mlp(embed(w))`.
    Skip when None, for backward compatibility with old checkpoints.
  - `TextToImage.forward(..., d=None, w=None)`.
  - Gate it via config `unet.cond = {"step": true, "guidance": true}` so build_model, export and inference agree.
  - Load the RF state dict with `strict=False` and assert that only the d_/w_ keys are missing.
- **flow.py**: `shortcut_loss(model, ema_target_model, x0, ids, mask, cfg)`:
  1. Split the batch: FM part (d=0) and SC part (fraction k≈0.25).
  2. FM: as `flow_loss`, with caption dropout. With intrinsic guidance the FM target for ω>1 is built from the stop-grad uncond
     prediction. Check the iSM formulation.
  3. SC:
     - sample d (log-uniform over {2^-7 … 2^0} or continuous), t ∈ [2d, 1];
     - `s1 = T(x_t,t,d)`, `x_mid = x_t - d·s1`, `s2 = T(x_mid, t-d, d)`, target `(s1+s2)/2` under no_grad,
       where T is the fast EMA (twin EMA) or the online model;
     - predict `s(x_t,t,2d)`.
  4. Optionally apply the wavelet loss on x0-preds (`x_t - t·s`) or on velocities.
  5. Optionally do minibatch OT on (eps, x0) before forming x_t.
  - Logit-normal t and shift=2 apply to FM. SC t must satisfy t ≥ 2d (or use the generalised d1+d2 split).
- **sampler** `sample_shortcut(model, ids, mask, steps, shift, w, noise)`: one forward per step with `d = t_i - t_{i+1}` and ω.
  No CFG batch doubling.
- **train.py**:
  - loss dispatch on `cfg["method"]`;
  - `--init-from <ckpt> --init-ema 0.9999`;
  - val metric: RF val loss at d=0 plus a few-step x0 MSE against a teacher target;
  - grid sampling with `sample_shortcut` at 1/2/4 steps;
  - update `_try_step` for the extra no-grad forwards.
- **export / inference / test.py / benchmark**:
  - export: add `method` and `unet.cond` to `keep`;
  - Generator: dispatch on `cfg["sample"]["family"]`;
  - test.py and benchmark: `--steps`, `--omega` overrides.
- **tests**: tiny-config shortcut train/export/test.py round trip; zero-init equivalence (warm-started model == RF at init);
  self-consistency identity sanity check; <50M check still passes.
- **Cost estimate per step:** 1 grad forward/backward + ~2 no-grad forwards on 1/4 of the batch (+1 uncond for guidance)
  ≈ 1.3–1.5× an RF step. Warm-start fine-tune of ~50–100k steps fits in one or two 23.4 h jobs.

---------------------------------------------------------------------------------------------------
## 9. Submission gotchas checklist

- [ ] `checkpoints/final/` committed (bf16 ~90 MB) or `DOWNLOAD_URL`. setup.bash test-loads it.
- [ ] Exported config contains everything inference needs (new keys!). test.py works with no flags.
- [ ] Latency measured with **bs 1** on an RTX 3060 (`cn1_lilavati`), strictly < 1 s with margin. VRAM < 8 GB.
- [ ] Params < 50M (text encoder included, including new d/ω MLPs).
- [ ] torch pinned or verified on a CUDA 13 wheel. `python` in the grader's shell is whatever is active.
- [ ] FID / IS / CLIP numbers reproducible (seeds), with the method, data and AI-tool citations in the CVPR report.
