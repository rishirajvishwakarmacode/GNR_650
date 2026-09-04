import numpy as np

try:
    import cupy as cp
    _HAS_CUPY = True
except ImportError:
    cp = None
    _HAS_CUPY = False


_BLOCK_THREADS = 128


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return max(1, p)


def _pick_threads(n):
    return min(_BLOCK_THREADS, _next_pow2(n))


_SOFTMAX_FWD_SRC = r'''
extern "C" __global__
void softmax_fwd_kernel(const float* __restrict__ x,
                        float* __restrict__ y,
                        int N) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int bs = blockDim.x;
    extern __shared__ float shared[];

    const float* xr = x + row * N;
    float* yr = y + row * N;

    float thread_max = __int_as_float(0xff800000);
    for (int i = tid; i < N; i += bs) {
        thread_max = fmaxf(thread_max, xr[i]);
    }
    shared[tid] = thread_max;
    __syncthreads();
    for (int off = bs / 2; off > 0; off /= 2) {
        if (tid < off) shared[tid] = fmaxf(shared[tid], shared[tid + off]);
        __syncthreads();
    }
    float row_max = shared[0];
    __syncthreads();

    float thread_sum = 0.0f;
    for (int i = tid; i < N; i += bs) {
        float e = expf(xr[i] - row_max);
        yr[i] = e;
        thread_sum += e;
    }
    shared[tid] = thread_sum;
    __syncthreads();
    for (int off = bs / 2; off > 0; off /= 2) {
        if (tid < off) shared[tid] += shared[tid + off];
        __syncthreads();
    }
    float row_sum = shared[0];
    __syncthreads();

    float inv = 1.0f / row_sum;
    for (int i = tid; i < N; i += bs) {
        yr[i] *= inv;
    }
}
'''


_SOFTMAX_BWD_SRC = r'''
extern "C" __global__
void softmax_bwd_kernel(const float* __restrict__ s,
                        const float* __restrict__ dY,
                        float* __restrict__ dx,
                        int N) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int bs = blockDim.x;
    extern __shared__ float shared[];

    const float* sr = s + row * N;
    const float* dYr = dY + row * N;
    float* dxr = dx + row * N;

    float d = 0.0f;
    for (int i = tid; i < N; i += bs) {
        d += sr[i] * dYr[i];
    }
    shared[tid] = d;
    __syncthreads();
    for (int off = bs / 2; off > 0; off /= 2) {
        if (tid < off) shared[tid] += shared[tid + off];
        __syncthreads();
    }
    float dot = shared[0];
    __syncthreads();

    for (int i = tid; i < N; i += bs) {
        dxr[i] = sr[i] * (dYr[i] - dot);
    }
}
'''


_LAYERNORM_FWD_SRC = r'''
extern "C" __global__
void layernorm_fwd_kernel(const float* __restrict__ x,
                          const float* __restrict__ gamma,
                          const float* __restrict__ beta,
                          float* __restrict__ y,
                          float* __restrict__ mean_out,
                          float* __restrict__ rstd_out,
                          int N, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int bs = blockDim.x;
    extern __shared__ float shared[];

    const float* xr = x + row * N;
    float* yr = y + row * N;

    float sum = 0.0f;
    for (int i = tid; i < N; i += bs) sum += xr[i];
    shared[tid] = sum;
    __syncthreads();
    for (int off = bs / 2; off > 0; off /= 2) {
        if (tid < off) shared[tid] += shared[tid + off];
        __syncthreads();
    }
    float mean = shared[0] / (float)N;
    __syncthreads();

    float ss = 0.0f;
    for (int i = tid; i < N; i += bs) {
        float d = xr[i] - mean;
        ss += d * d;
    }
    shared[tid] = ss;
    __syncthreads();
    for (int off = bs / 2; off > 0; off /= 2) {
        if (tid < off) shared[tid] += shared[tid + off];
        __syncthreads();
    }
    float var = shared[0] / (float)N;
    float rstd = rsqrtf(var + eps);

    if (tid == 0) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
    }

    for (int i = tid; i < N; i += bs) {
        yr[i] = (xr[i] - mean) * rstd * gamma[i] + beta[i];
    }
}
'''


_LAYERNORM_BWD_DX_SRC = r'''
extern "C" __global__
void layernorm_bwd_dx_kernel(const float* __restrict__ dY,
                             const float* __restrict__ x,
                             const float* __restrict__ gamma,
                             const float* __restrict__ mean,
                             const float* __restrict__ rstd,
                             float* __restrict__ dx,
                             int N) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int bs = blockDim.x;
    extern __shared__ float shared[];
    float* sh_s1 = shared;
    float* sh_s2 = shared + bs;

    const float* dYr = dY + row * N;
    const float* xr = x + row * N;
    float* dxr = dx + row * N;

    float m = mean[row];
    float rs = rstd[row];

    float s1 = 0.0f, s2 = 0.0f;
    for (int i = tid; i < N; i += bs) {
        float xh = (xr[i] - m) * rs;
        float dxh = dYr[i] * gamma[i];
        s1 += dxh;
        s2 += dxh * xh;
    }
    sh_s1[tid] = s1;
    sh_s2[tid] = s2;
    __syncthreads();
    for (int off = bs / 2; off > 0; off /= 2) {
        if (tid < off) {
            sh_s1[tid] += sh_s1[tid + off];
            sh_s2[tid] += sh_s2[tid + off];
        }
        __syncthreads();
    }
    float sum1 = sh_s1[0];
    float sum2 = sh_s2[0];
    __syncthreads();

    float invN = 1.0f / (float)N;
    for (int i = tid; i < N; i += bs) {
        float xh = (xr[i] - m) * rs;
        float dxh = dYr[i] * gamma[i];
        dxr[i] = rs * invN * ((float)N * dxh - sum1 - xh * sum2);
    }
}
'''


if _HAS_CUPY:
    _softmax_fwd = cp.RawKernel(_SOFTMAX_FWD_SRC, "softmax_fwd_kernel")
    _softmax_bwd = cp.RawKernel(_SOFTMAX_BWD_SRC, "softmax_bwd_kernel")
    _layernorm_fwd = cp.RawKernel(_LAYERNORM_FWD_SRC, "layernorm_fwd_kernel")
    _layernorm_bwd_dx = cp.RawKernel(_LAYERNORM_BWD_DX_SRC, "layernorm_bwd_dx_kernel")

    _gelu_fwd_kernel = cp.ElementwiseKernel(
        "T x",
        "T y, T tanh_inner",
        """
        T c = (T)0.7978845608028654;
        T inner = c * (x + (T)0.044715 * x * x * x);
        tanh_inner = tanh(inner);
        y = (T)0.5 * x * ((T)1.0 + tanh_inner);
        """,
        "gelu_fwd_kernel",
    )
    _gelu_bwd_kernel = cp.ElementwiseKernel(
        "T pre, T tanh_inner, T dY",
        "T dx",
        """
        T c = (T)0.7978845608028654;
        T dinner_dx = c * ((T)1.0 + (T)3.0 * (T)0.044715 * pre * pre);
        T sech2 = (T)1.0 - tanh_inner * tanh_inner;
        T grad = (T)0.5 * ((T)1.0 + tanh_inner) + (T)0.5 * pre * sech2 * dinner_dx;
        dx = dY * grad;
        """,
        "gelu_bwd_kernel",
    )
else:
    _softmax_fwd = None
    _softmax_bwd = None
    _layernorm_fwd = None
    _layernorm_bwd_dx = None
    _gelu_fwd_kernel = None
    _gelu_bwd_kernel = None


def _flat_2d(x):
    N = x.shape[-1]
    M = int(x.size // N)
    return x.reshape(M, N), M, N


def softmax_forward(x):
    if _HAS_CUPY and isinstance(x, cp.ndarray):
        x_c = cp.ascontiguousarray(x, dtype=cp.float32)
        x_flat, M, N = _flat_2d(x_c)
        y_flat = cp.empty_like(x_flat)
        threads = _pick_threads(N)
        _softmax_fwd((M,), (threads,), (x_flat, y_flat, np.int32(N)), shared_mem=threads * 4)
        return y_flat.reshape(x.shape)
    x_shifted = x - x.max(axis=-1, keepdims=True)
    exp_x = np.exp(x_shifted)
    return exp_x / exp_x.sum(axis=-1, keepdims=True)


def softmax_backward(s, dY):
    if _HAS_CUPY and isinstance(s, cp.ndarray):
        s_c = cp.ascontiguousarray(s, dtype=cp.float32)
        dY_c = cp.ascontiguousarray(dY, dtype=cp.float32)
        s_flat, M, N = _flat_2d(s_c)
        dY_flat = dY_c.reshape(M, N)
        dx_flat = cp.empty_like(s_flat)
        threads = _pick_threads(N)
        _softmax_bwd((M,), (threads,), (s_flat, dY_flat, dx_flat, np.int32(N)), shared_mem=threads * 4)
        return dx_flat.reshape(s.shape)
    dot = (s * dY).sum(axis=-1, keepdims=True)
    return s * (dY - dot)


def layernorm_forward(x, gamma, beta, eps):
    if _HAS_CUPY and isinstance(x, cp.ndarray):
        x_c = cp.ascontiguousarray(x, dtype=cp.float32)
        x_flat, M, N = _flat_2d(x_c)
        y_flat = cp.empty_like(x_flat)
        mean_out = cp.empty((M,), dtype=cp.float32)
        rstd_out = cp.empty((M,), dtype=cp.float32)
        gamma_c = cp.ascontiguousarray(gamma, dtype=cp.float32)
        beta_c = cp.ascontiguousarray(beta, dtype=cp.float32)
        threads = _pick_threads(N)
        _layernorm_fwd(
            (M,),
            (threads,),
            (x_flat, gamma_c, beta_c, y_flat, mean_out, rstd_out, np.int32(N), np.float32(eps)),
            shared_mem=threads * 4,
        )
        return y_flat.reshape(x.shape), mean_out.reshape(x.shape[:-1]), rstd_out.reshape(x.shape[:-1])
    mean = x.mean(axis=-1)
    var = x.var(axis=-1)
    rstd = 1.0 / np.sqrt(var + eps)
    x_hat = (x - mean[..., None]) * rstd[..., None]
    y = gamma * x_hat + beta
    return y, mean, rstd


def layernorm_backward_dx(dY, x, gamma, mean, rstd):
    if _HAS_CUPY and isinstance(x, cp.ndarray):
        dY_c = cp.ascontiguousarray(dY, dtype=cp.float32)
        x_c = cp.ascontiguousarray(x, dtype=cp.float32)
        dY_flat, M, N = _flat_2d(dY_c)
        x_flat = x_c.reshape(M, N)
        mean_flat = cp.ascontiguousarray(mean.reshape(M), dtype=cp.float32)
        rstd_flat = cp.ascontiguousarray(rstd.reshape(M), dtype=cp.float32)
        gamma_c = cp.ascontiguousarray(gamma, dtype=cp.float32)
        dx_flat = cp.empty_like(dY_flat)
        threads = _pick_threads(N)
        _layernorm_bwd_dx(
            (M,),
            (threads,),
            (dY_flat, x_flat, gamma_c, mean_flat, rstd_flat, dx_flat, np.int32(N)),
            shared_mem=threads * 4 * 2,
        )
        return dx_flat.reshape(x.shape)
    D = x.shape[-1]
    x_hat = (x - mean[..., None]) * rstd[..., None]
    dxhat = dY * gamma
    sum1 = dxhat.sum(axis=-1, keepdims=True)
    sum2 = (dxhat * x_hat).sum(axis=-1, keepdims=True)
    return (1.0 / D) * rstd[..., None] * (D * dxhat - sum1 - x_hat * sum2)


def gelu_forward(x):
    if _HAS_CUPY and isinstance(x, cp.ndarray):
        y = cp.empty_like(x)
        tanh_inner = cp.empty_like(x)
        _gelu_fwd_kernel(x, y, tanh_inner)
        return y, tanh_inner
    c = float(np.sqrt(2.0 / np.pi))
    inner = c * (x + 0.044715 * x ** 3)
    tanh_inner = np.tanh(inner)
    y = 0.5 * x * (1.0 + tanh_inner)
    return y, tanh_inner


def gelu_backward(pre, tanh_inner, dY):
    if _HAS_CUPY and isinstance(pre, cp.ndarray):
        dx = cp.empty_like(pre)
        _gelu_bwd_kernel(pre, tanh_inner, dY, dx)
        return dx
    c = float(np.sqrt(2.0 / np.pi))
    dinner_dx = c * (1.0 + 3.0 * 0.044715 * pre ** 2)
    grad = 0.5 * (1.0 + tanh_inner) + 0.5 * pre * (1.0 - tanh_inner ** 2) * dinner_dx
    return dY * grad
