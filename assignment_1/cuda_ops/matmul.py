import numpy as np

try:
    import cupy as cp
    _HAS_CUPY = True
except ImportError:
    cp = None
    _HAS_CUPY = False


def is_gpu_array(x):
    return _HAS_CUPY and isinstance(x, cp.ndarray)


def xp_of(x):
    if _HAS_CUPY and isinstance(x, cp.ndarray):
        return cp
    return np


def xp():
    return cp if _HAS_CUPY else np


def to_device(x):
    if _HAS_CUPY and isinstance(x, np.ndarray):
        return cp.asarray(x)
    return x


def to_host(x):
    if is_gpu_array(x):
        return cp.asnumpy(x)
    return x


def matmul(A, B):
    if not _HAS_CUPY:
        return A @ B

    return_host = isinstance(A, np.ndarray) and isinstance(B, np.ndarray)

    A_gpu = to_device(A)
    B_gpu = to_device(B)
    C_gpu = cp.matmul(A_gpu, B_gpu)

    return to_host(C_gpu) if return_host else C_gpu
