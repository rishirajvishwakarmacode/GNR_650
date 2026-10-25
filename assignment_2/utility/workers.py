import os


def available_cpus():
    if hasattr(os, "sched_getaffinity"):
        try:
            return max(1, len(os.sched_getaffinity(0)))
        except OSError:
            pass
    return max(1, os.cpu_count() or 1)


def cap_workers(num_workers):
    return max(0, min(int(num_workers), available_cpus()))
