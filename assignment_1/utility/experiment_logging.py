from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import json
import sys


def utc_timestamp():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=4)
        file.write("\n")
    return path


def append_jsonl(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as file:
        json.dump(payload, file)
        file.write("\n")


class _TeeStream:
    def __init__(self, terminal, log_file):
        self.terminal = terminal
        self.log_file = log_file

    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    def isatty(self):
        return False


@contextmanager
def tee_output(path):
    """Mirror stdout and stderr to a persistent UTF-8 log file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    original_stdout = sys.stdout
    original_stderr = sys.stderr

    with open(path, "w", encoding="utf-8", buffering=1) as log_file:
        sys.stdout = _TeeStream(original_stdout, log_file)
        sys.stderr = _TeeStream(original_stderr, log_file)
        try:
            yield path
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr
