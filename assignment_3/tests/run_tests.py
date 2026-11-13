"""Run every test file (curation + t2i) with one summary. Exit code 1 on failure.

    python tests/run_tests.py
"""

import importlib
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from curation_helpers import run_all  # noqa: E402


def main():
    failed = 0
    for path in sorted(HERE.glob("test_*.py")):
        print(f"\n===== {path.name} =====")
        t0 = time.time()
        failed += run_all(vars(importlib.import_module(path.stem)))
        print(f"({time.time() - t0:.1f} s)")
    print(f"\n{'ALL TESTS PASSED' if not failed else f'{failed} TEST(S) FAILED'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
