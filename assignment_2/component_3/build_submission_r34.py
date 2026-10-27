"""
ResNet-34 variant of build_submission.py: the same frozen Component 3 build and checks, with
the encoder locked to configs/simclr_r34_half_128_1024_jit2_300ep.json (ResNet-34, half stem,
224px, 2-layer 512-512-128 head) instead of the ResNet-18 run.

    python component_3/build_submission_r34.py \
        --checkpoint /path/to/r34/ckpt_ep400.pt \
        --data-root /path/to/dataset/labelled_data \
        [--test-csv /abs/path/test.csv [--truth /abs/path/truth.csv]]

By default the bundle goes to component_3/artifacts_r34/ood_bundle.pt, so it never replaces
the ResNet-18 submission. To make it the graded bundle, pass
--output component_3/artifacts/ood_bundle.pt.

The Component 3 settings (label cleaning, GCE, 5 seeds, NCM at the 0.95 quantile) were chosen
on ResNet-18 features; check them on the held-out set before submitting this variant.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from component_3.build_submission import main

LOCKED_CONFIG = REPO_ROOT / "configs" / "simclr_r34_half_128_1024_jit2_300ep.json"
DEFAULT_OUTPUT = REPO_ROOT / "component_3" / "artifacts_r34" / "ood_bundle.pt"

if __name__ == "__main__":
    main(locked_config=LOCKED_CONFIG, default_output=DEFAULT_OUTPUT)
