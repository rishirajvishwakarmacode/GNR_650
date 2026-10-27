"""
One command from an SSL checkpoint to the graded submission bundle, with every Component 3
choice frozen to the configuration selected on the hand-verified held-out tests:

    features        proj1 (encoder + projection-head layer 1)
    label cleaning  on (noise audit: CLEAN / RELABEL / AMBIGUOUS / OUTLIER)
    classifier      linear probe, GCE loss, auto epochs on CLEAN held-out, 5 seeds averaged
    unknowns        NCM (cosine distance to CLEAN class centroids), threshold at the 0.95
                    quantile of out-of-fold scores of trusted knowns

    python component_3/build_submission.py \
        --checkpoint /path/to/ckpt_ep300.pt \
        --data-root /path/to/dataset/labelled_data \
        [--test-csv /abs/path/test.csv [--truth /abs/path/truth.csv]]

The encoder is locked to the run every experiment used, configs/simclr_c_128_768_jit2_300ep.json
(ResNet-18, cifar stem, 128px, 2-layer 512-512-128 head): a checkpoint with a different
architecture is refused, a different training recipe or an unfinished run is reported.
--allow-other-encoder lifts the lock for side experiments only. For the ResNet-34 run use
component_3/build_submission_r34.py, which is this build locked to the ResNet-34 config and
writes the graded bundle (component_3/artifacts_r34/ood_bundle.pt, the path test.py loads).
This ResNet-18 build writes component_3/artifacts/ood_bundle.pt, kept for comparison.

Steps: check the checkpoint against that config -> fit (component_3/fit_submission.py with
the frozen flags) -> check the bundle (loads,
frozen settings recorded, under GitHub's 100 MB file limit) -> optional smoke test through
test.py exactly as the grader runs it (no --bundle flag when writing the default bundle) ->
optional scoring with scripts/eval_predictions.py. Logs go next to the bundle.

The checkpoint must contain projection-head weights (a ckpt_epNNN.pt, or an
encoder_final.pt saved with head_state).
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from component_3.infer import DEFAULT_BUNDLE as GRADER_BUNDLE

DEFAULT_OUTPUT = REPO_ROOT / "component_3" / "artifacts" / "ood_bundle.pt"
GITHUB_LIMIT_MB = 100.0
EXPECTED_CONFIG = REPO_ROOT / "configs" / "simclr_c_128_768_jit2_300ep.json"
ARCH_KEYS = ("encoder", "stem", "image_size", "proj_hidden_dim", "proj_out_dim", "proj_layers")
RECIPE_KEYS = ("batch_size", "epochs", "optimizer", "base_lr", "warmup_epochs", "weight_decay",
               "momentum", "lars_eta", "temperature", "crop_scale", "jitter_strength")
CONFIG_DEFAULTS = {"stem": "cifar", "proj_layers": 2}

FROZEN = {
    "--feature-layer": "proj1",
    "--clean-labels": None,
    "--cls-loss": "gce",
    "--probe-seeds": "5",
    "--probe-epochs": "auto",
    "--scorer": "ncm",
    "--quantile": "0.95",
    "--ood-probe-epochs": "500",
    "--seed": "0",
}


def frozen_args():
    out = []
    for flag, value in FROZEN.items():
        out.append(flag)
        if value is not None:
            out.append(value)
    return out


def run(cmd, log_path):
    print("$ " + " ".join(str(c) for c in cmd), flush=True)
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, cwd=REPO_ROOT)
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        proc.wait()
    if proc.returncode != 0:
        sys.exit(f"\nFAILED (exit {proc.returncode}); full log: {log_path}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_checkpoint(path, expected):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    config = ckpt.get("config", {})

    def get(cfg, key):
        return cfg.get(key, CONFIG_DEFAULTS.get(key))

    arch = [f"{k}: checkpoint {get(config, k)!r}, expected {get(expected, k)!r}"
            for k in ARCH_KEYS if get(config, k) != get(expected, k)]
    recipe = [f"{k}: checkpoint {get(config, k)!r}, expected {get(expected, k)!r}"
              for k in RECIPE_KEYS if get(config, k) != get(expected, k)]
    has_head = "head_state" in ckpt or any(
        k.startswith("projection_head.") for k in ckpt.get("model_state", {}))
    epochs_done = ckpt["epoch"] + 1 if "epoch" in ckpt else None
    return {"experiment": config.get("experiment"), "arch_mismatch": arch,
            "recipe_mismatch": recipe, "has_head": has_head, "epochs_done": epochs_done,
            "encoder": config.get("encoder"), "stem": get(config, "stem"),
            "image_size": config.get("image_size")}


def check_bundle(path):
    size_mb = path.stat().st_size / 1024 ** 2
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    extra = bundle.get("extra", {})
    problems = []
    if bundle.get("scorer") != FROZEN["--scorer"]:
        problems.append(f"scorer is {bundle.get('scorer')!r}, expected {FROZEN['--scorer']!r}")
    if bundle.get("feature_layer") != FROZEN["--feature-layer"]:
        problems.append(f"feature layer is {bundle.get('feature_layer')!r}")
    if not extra.get("classifier", {}).get("clean_labels"):
        problems.append("label cleaning is not recorded as on")
    if abs(float(bundle.get("quantile", -1)) - float(FROZEN["--quantile"])) > 1e-9:
        problems.append(f"quantile is {bundle.get('quantile')}")
    zero = int((bundle["centroids"].norm(dim=1) == 0).sum())
    if zero:
        problems.append(f"{zero} class centroid(s) are empty; NCM would flag those classes as unknown")
    if int(bundle.get("unknown_label", -1)) != int(bundle.get("num_classes", -2)):
        problems.append("unknown label is not num_classes")
    if size_mb >= GITHUB_LIMIT_MB:
        problems.append(f"bundle is {size_mb:.1f} MB; GitHub rejects files over "
                        f"{GITHUB_LIMIT_MB:.0f} MB")
    return bundle, size_mb, problems


def main(argv=None, locked_config=EXPECTED_CONFIG, default_output=DEFAULT_OUTPUT):
    parser = argparse.ArgumentParser(
        description=f"Checkpoint -> frozen Component 3 bundle (encoder locked to {locked_config.name}).")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True, help="labelled_data (class folders)")
    parser.add_argument("--output", default=str(default_output))
    parser.add_argument("--test-csv", default=None, help="optional smoke test: id,file_path (absolute)")
    parser.add_argument("--truth", default=None, help="optional id,label (50 = unknown) to score the smoke test")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--allow-other-encoder", action="store_true",
                        help="side experiments only: skip the lock to " + locked_config.name)
    args = parser.parse_args(argv)
    if args.truth and not args.test_csv:
        parser.error("--truth needs --test-csv")

    t0 = time.time()
    ckpt = Path(args.checkpoint).resolve()
    data_root = Path(args.data_root).resolve()
    out = Path(args.output).resolve()
    for p, what in ((ckpt, "checkpoint"), (data_root, "data root")):
        if not p.exists():
            sys.exit(f"{what} not found: {p}")
    out.parent.mkdir(parents=True, exist_ok=True)
    log_dir = out.parent
    print(f"checkpoint {ckpt}\ndata root  {data_root}\nbundle     {out}")
    print("frozen config: " + " ".join(frozen_args()) + "\n")

    expected = json.loads(locked_config.read_text())
    info = check_checkpoint(ckpt, expected)
    print(f"checkpoint check against {locked_config.name}: experiment {info['experiment']} | "
          f"{info['encoder']} stem {info['stem']} | {info['image_size']}px | "
          f"epochs trained {info['epochs_done']}")
    if not info["has_head"]:
        sys.exit("  REFUSED: no projection-head weights in this checkpoint; use a ckpt_epNNN.pt "
                 "(proj1 features need the head)")
    if info["arch_mismatch"]:
        msg = "  architecture differs from the locked config:\n    - " + "\n    - ".join(
            info["arch_mismatch"])
        if not args.allow_other_encoder:
            sys.exit(msg + f"\n  REFUSED: this build is locked to {locked_config.name}; pass "
                     "--allow-other-encoder only for side experiments.")
        print(msg + "\n  continuing because --allow-other-encoder was given")
    if info["recipe_mismatch"]:
        print("  WARNING, training recipe differs from the locked config:\n    - "
              + "\n    - ".join(info["recipe_mismatch"]))
    expected_epochs = expected.get("epochs")
    if info["epochs_done"] is not None and expected_epochs and info["epochs_done"] < expected_epochs:
        print(f"  WARNING: checkpoint is from epoch {info['epochs_done']} of {expected_epochs}; "
              f"the final encoder is the epoch-{expected_epochs} one")
    if not (info["arch_mismatch"] or info["recipe_mismatch"]):
        print("  ok: same architecture and training recipe as the locked config")
    print()

    run([sys.executable, REPO_ROOT / "component_3" / "fit_submission.py",
         "--encoder-checkpoint", ckpt, "--data-root", data_root, "--output", out,
         "--device", args.device, "--num-workers", str(args.num_workers), *frozen_args()],
        log_dir / f"{out.stem}_fit.log")

    bundle, size_mb, problems = check_bundle(out)
    extra = bundle.get("extra", {})
    print(f"\nbundle check: {size_mb:.1f} MB | scorer {bundle['scorer']} | quantile "
          f"{bundle['quantile']} | features {bundle['feature_layer']} | probe epochs "
          f"{extra.get('probe', {}).get('epochs')}")
    if problems:
        print("  PROBLEMS:\n  - " + "\n  - ".join(problems))
    else:
        print("  ok: loads, frozen settings recorded, under the GitHub size limit")

    summary = {"checkpoint": str(ckpt), "checkpoint_sha256": sha256(ckpt),
               "checkpoint_check": info, "locked_config": locked_config.name,
               "allow_other_encoder": args.allow_other_encoder,
               "data_root": str(data_root), "bundle": str(out),
               "size_mb": size_mb, "frozen": FROZEN, "problems": problems}
    if args.test_csv:
        test_csv = Path(args.test_csv).resolve()
        pred_dir = log_dir / f"{out.stem}_smoke"
        cmd = [sys.executable, REPO_ROOT / "test.py", "--test-csv", test_csv,
               "--output-path", pred_dir, "--device", args.device,
               "--num-workers", str(args.num_workers)]
        graded = out == GRADER_BUNDLE.resolve()
        if not graded:
            cmd += ["--bundle", out]
        print("\nsmoke test through test.py"
              + (" (grader form: the bundle test.py loads by default, no --bundle flag)" if graded
                 else " (not the graded path; test.py loads " + str(GRADER_BUNDLE) + ")"))
        run(cmd, log_dir / f"{out.stem}_smoke.log")
        summary["predictions"] = str(pred_dir / "predictions.csv")
        if args.truth:
            run([sys.executable, REPO_ROOT / "scripts" / "eval_predictions.py",
                 "--ground-truth", Path(args.truth).resolve(),
                 "--predictions", pred_dir / "predictions.csv"],
                log_dir / f"{out.stem}_eval.log")

    summary["elapsed_s"] = time.time() - t0
    (log_dir / f"{out.stem}_build.json").write_text(json.dumps(summary, indent=2))
    print(f"\ndone in {time.time() - t0:.0f}s | logs and summary in {log_dir}")
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
