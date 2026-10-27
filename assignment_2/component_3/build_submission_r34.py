"""
ResNet-34 build of the submission: the same frozen Component 3 build and checks as
build_submission.py, with the encoder locked to configs/simclr_r34_half_config.json
(ResNet-34, half stem, 224px, batch 512, base_lr 2.1, 400 epochs, 2-layer 512-512-128 head).

    python component_3/build_submission_r34.py \
        --checkpoint /path/to/r34/encoder_final.pt \
        --data-root /path/to/dataset/labelled_data \
        [--test-csv /abs/path/test.csv [--truth /abs/path/truth.csv]]

The bundle goes to component_3/artifacts_r34/ood_bundle.pt, which is the bundle test.py
loads by default (the graded submission). The ResNet-18 bundle stays in
component_3/artifacts/ for comparison and is not graded.

The Component 3 settings (label cleaning, GCE, 5 seeds, NCM at the 0.95 quantile) were chosen
on ResNet-18 features and re-checked on the hand-verified mixed test with this encoder.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from component_3.build_submission import main
from component_3.infer import DEFAULT_BUNDLE

LOCKED_CONFIG = REPO_ROOT / "configs" / "simclr_r34_half_config.json"

if __name__ == "__main__":
    main(locked_config=LOCKED_CONFIG, default_output=DEFAULT_BUNDLE)
