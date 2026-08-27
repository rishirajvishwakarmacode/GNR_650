import os
import numpy as np

from cuda_ops.matmul import to_host, to_device
from utility.optimizer import _iter_all_params, collect_modules


def save_checkpoint(path, model, optimizer, epoch, step, best_acc=None):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    modules = collect_modules(model)
    state = {
        "epoch": np.array(epoch),
        "step": np.array(step),
        "opt_t": np.array(optimizer.t),
        "opt_lr": np.array(optimizer.lr),
    }
    if best_acc is not None:
        state["best_acc"] = np.array(best_acc)

    for mod_idx, module in enumerate(modules):
        for name, param in _iter_all_params(module):
            state[f"p__{mod_idx}__{name}"] = to_host(param)

    for (mod_idx, name), m in optimizer.m.items():
        state[f"m__{mod_idx}__{name}"] = to_host(m)
    for (mod_idx, name), v in optimizer.v.items():
        state[f"v__{mod_idx}__{name}"] = to_host(v)

    np.savez(path, **state)


def load_checkpoint(path, model, optimizer):
    data = np.load(path, allow_pickle=False)

    modules = collect_modules(model)
    for mod_idx, module in enumerate(modules):
        for name, _ in _iter_all_params(module):
            key = f"p__{mod_idx}__{name}"
            if key in data.files:
                setattr(module, name, to_device(np.array(data[key])))

    for key in data.files:
        if key.startswith("m__"):
            _, mod_idx, name = key.split("__", 2)
            optimizer.m[(int(mod_idx), name)] = to_device(np.array(data[key]))
        elif key.startswith("v__"):
            _, mod_idx, name = key.split("__", 2)
            optimizer.v[(int(mod_idx), name)] = to_device(np.array(data[key]))

    optimizer.t = int(data["opt_t"])
    optimizer.lr = float(data["opt_lr"])
    epoch = int(data["epoch"])
    step = int(data["step"])
    best_acc = float(data["best_acc"]) if "best_acc" in data.files else None

    return epoch, step, best_acc
