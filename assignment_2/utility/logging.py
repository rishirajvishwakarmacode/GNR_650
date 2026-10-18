import json
import sys
import time
from pathlib import Path


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0
        self.avg = 0.0
        self.val = 0.0

    def update(self, value, n=1):
        self.val = value
        self.sum += value * n
        self.count += n
        self.avg = self.sum / max(1, self.count)


class RunLogger:
    def __init__(self, output_dir, metrics_name="metrics.jsonl",
                 log_name="train.log"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.output_dir / metrics_name
        self.log_path = self.output_dir / log_name
        self._log_file = open(self.log_path, "a", encoding="utf-8")

    def info(self, message):
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{stamp}] {message}"
        print(line, flush=True)
        self._log_file.write(line + "\n")
        self._log_file.flush()

    def log_metrics(self, record):
        record = dict(record)
        record.setdefault("time", time.time())
        with open(self.metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def save_config(self, config, name="config.json"):
        (self.output_dir / name).write_text(
            json.dumps(config, indent=2), encoding="utf-8")

    def close(self):
        self._log_file.close()
