# Data curation pipeline: dogs text-to-image dataset

Builds the training set for the from-scratch text-to-image model: real dog
photos, cropped square around the dog(s) with context, each with several captions.
Pretrained models are used **only here** (curation is allowed by the assignment);
none of them is part of the generator.

## Stages

| # | Stage | Where | What it does | Output |
|---|---|---|---|---|
| 0 | `fetch` | internet | Downloads Stanford Dogs (HF mirror `Voxel51/StanfordDogs`; the official server returns 503), Tsinghua Dogs low-res, Oxford-IIIT Pet (dog breeds only), COCO 2017 images containing a dog (+5 human captions each), and Open Images V7 images with a non-depiction Dog box (CC BY 2.0, shrunk to ≤1024 px on download, rotated images skipped). Resumable; `--sources a,b` fetches only those. | `data_root/raw/` |
| 0 | `models` | internet | Caches OWLv2, CLIP ViT-L/14, Qwen2.5-VL-7B in `hf_home`; downloads the LAION aesthetic head and SSCD weights. | `hf_home/`, `data_root/models/` |
| 1 | `ingest` | CPU | Opens every image (EXIF-rotated), drops corrupt / short side < 160 / aspect > 2.5 / grayscale; md5 + pHash. | `10_ingest` |
| 2 | `dedup_hash` | CPU | Exact (md5) and perceptual (pHash Hamming ≤ 4) duplicates; keeps the highest resolution. | `20_dedup` |
| 3 | `detect` | GPU | OWLv2 boxes for dog / person / cat on every image. Resumable. | `30_detect` |
| 4 | `crop` | CPU | Needs a dog with score ≥ 0.3 covering ≥ 5% of the image. Rejects cat-not-dog and person-dominated images. Square crop = dog box × 1.6 context, at least 0.6 × short side, saved at 256 px. | `40_crop`, `crops/` |
| 5 | `score` | GPU | CLIP-L zero-shot photo vs drawing/cartoon/render/text, LAION aesthetic score, CLIP + SSCD embeddings. | `50_score`, `emb/` |
| 6 | `select` | CPU | Drops non-photos, bottom 10% aesthetic, bottom 5% sharpness; SSCD near-duplicates (cosine ≥ 0.75). | `60_select` |
| 7 | `caption` | GPU | Qwen2.5-VL-7B (vLLM) on a 448 px re-crop. JSON output with 3 short captions, 1 medium, 1 long, plus action/setting fields. A template caption is built from the fields, and COCO human captions are kept when the crop covers ≥ 60% of the image. Bad JSON is retried once; stops if > 50% of a chunk fails. Resumable. | `70_caption` |
| 8 | `caption_score` | GPU | CLIP-L alignment score for every caption. | `80_caption_score` |
| 9 | `export` | CPU | Drops each caption type's bottom 5% by alignment; 92/8 train/val split stratified by source × action; vocabulary coverage of `prompts/ta_style_prompts.txt`; stats + datasheet. | `data_root/dataset/<name>/` |

Every dropped image is written to `work/<name>/rejects/<stage>.jsonl` with a
reason, so `kept + rejected = candidates`. The datasheet's per-stage removal
table comes from those files. The tests check this accounting.

## Running on the cluster

SLURM compute nodes have **no internet**. Everything that downloads runs on the
login node. Everything else runs in SLURM jobs fully offline, from the shared
`data_root` and `hf_home` on /janaki.

```bash
# --- login node (internet) ---
mkdir -p logs/curation                       # SLURM will not create the log dir
bash curation/setup_env.bash                 # conda env gnr_assignment_env (once): latest packages, CUDA 13 torch
conda activate gnr_assignment_env
python tests/run_curation_tests.py           # CPU only, ~1-2 min, no network needed
tmux new -s fetch
bash curation/login_fetch.bash               # preflight --network, fetch, models, preflight --cached

# --- SLURM (offline) ---
sbatch jobs/curate_smoke.sh                  # whole chain on 40 images/source, real models
sbatch jobs/curate_full.sh                   # full run; resubmit if killed (finished stages skip, detect/caption resume)
```

Adding a source to an existing dataset (e.g. Open Images):

```bash
# login node
python -m curation.preflight --config configs/curation_dogs.json --network
python -m curation.run --config configs/curation_dogs.json --stages fetch --sources open_images
python -m curation.preflight --config configs/curation_dogs.json --cached
# SLURM: forces only `ingest`; detect/caption process only the new images
sbatch jobs/curate_add_source.sh
```

Changing a filter after a full run: `sbatch jobs/curate_rescore.sh` (forces
score/select only; captions resume, so only newly admitted images are captioned).

How the offline jobs avoid the network:
- `curation.run` sets `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, `VLLM_NO_USAGE_STATS`,
  `VLLM_DO_NOT_TRACK` and `VLLM_USE_FLASHINFER_SAMPLER=0` whenever no download stage
  is requested. It refuses `fetch`/`models` if the shell has already forced offline mode.
- Models are loaded from their local snapshot folder (`resolve_model`), so a
  model missing from the cache fails at start-up with a message saying to run `--stages models`.
- `preflight --gpu` (first step of both jobs) runs with the same offline settings.
  It checks that every model is cached, the SSCD weights load, raw images exist
  for every source, torch is CUDA 13 and the GPU is visible.

Useful flags: `--stages detect` (single stage), `--force` (rerun even if up
to date, and discard partial progress), `--limit N --work-dir DIR` (subset into
a throwaway dir). Stage groups: `network`, `cpu_pre`, `process`, `all`.

Packages are unpinned (latest). The PyPI torch wheels are CUDA 13 builds,
which need an **NVIDIA driver ≥ 580** on the GPU node (`nvidia-smi`).
`setup_env.bash` and `preflight --gpu` both fail if torch is not built for
CUDA 13.x. Checked against vllm 0.33.0, transformers 5.20, torch 2.14,
huggingface_hub 2.4 on 2026-11-07.

`jobs/*.sh` are git-ignored by the repo's `*.sh` rule. Copy them to the cluster
or rename them if you want them tracked.

## What can stop a run, and what handles it

| Failure | Handling |
|---|---|
| Network drop / server 5xx during a download | Retries with backoff; resumes from `.part` with HTTP Range; restarts cleanly if the server ignores Range |
| Stanford server down (503 on 2026-11-07) | Falls back to the HF mirror; `snapshot_download` resumes |
| Corrupt / truncated / huge images | Recorded as `error:<type>` rejects, never raised |
| SLURM time limit / node failure mid-stage | `detect` and `caption` append each result to `.partial.jsonl` and continue from it; other stages are minutes long |
| Job killed while writing a manifest | Manifests are written to `.tmp` then renamed; a truncated last JSONL line is ignored |
| CUDA OOM | Batch is split in half recursively |
| VLM returns chatter / bad JSON | Robust parser, one retry with sampling, then `caption_failed` reject |
| Captioning systematically broken (wrong prompt format, wrong model) | Stops after the first chunk with an example of the raw output |
| GPU memory still held when vLLM starts | Job scripts run the VLM stages in a separate process; caches are emptied after each GPU stage |
| Compute node offline | Downloads only on the login node; processing stages force offline mode and load models from local paths; preflight `--gpu` checks the cache first |
| SSH drops during the login-node download | Run `login_fetch.bash` in tmux; rerunning resumes |
| Missing earlier stage | Clear error naming the missing manifest |

## Known limits

- Breed datasets are mostly posed dogs, so actions (running, catching, swimming)
  come mainly from COCO. `stats.json → actions` and `prompt_coverage` show the
  gaps. If they are large, the next step is a Flickr CC query grid (not built yet).
- The CLIP ViT-L/14 used for filtering and caption scoring is the same model
  the evaluation CLIP Score uses. Report this in the paper as a possible bias.
- Licences: Stanford Dogs follows ImageNet terms; Tsinghua is academic use;
  Oxford Pets is CC BY-SA 4.0; COCO images keep their Flickr licence (recorded per image).
