#include "common/cuda_helpers.cuh"

__global__ void transpose_direct(const float* x, float* y, int m, int n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < static_cast<int64_t>(m) * n) y[(i % n) * m + i / n] = x[i];
}

template<int Padding>
__global__ void transpose_shared(const float* x, float* y, int m, int n) {
    __shared__ float tile[32][32 + Padding];
    const int r0 = blockIdx.y * 32, c0 = blockIdx.x * 32;
    const int tx = threadIdx.x, ty = threadIdx.y;
    for (int j = 0; j < 32; j += 8)
        if (r0 + ty + j < m && c0 + tx < n)
            tile[ty + j][tx] = x[(r0 + ty + j) * n + c0 + tx];
    __syncthreads();
    for (int j = 0; j < 32; j += 8)
        if (c0 + ty + j < n && r0 + tx < m)
            y[(c0 + ty + j) * m + r0 + tx] = tile[tx][ty + j];
}

extern "C" int gkl_transpose(const float* x, float* y, int m, int n, int version, cudaStream_t s) {
    if (m < 0 || n < 0 || version < 0 || version > 2) return cudaErrorInvalidValue;
    if (!m || !n) return cudaSuccess;
    const dim3 grid((n + 31) / 32, (m + 31) / 32), threads(32, 8);
    if (version == 0) transpose_direct<<<blocks_for(static_cast<int64_t>(m)*n), 256, 0, s>>>(x, y, m, n);
    else if (version == 1) transpose_shared<0><<<grid, threads, 0, s>>>(x, y, m, n);
    else transpose_shared<1><<<grid, threads, 0, s>>>(x, y, m, n);
    return cudaGetLastError();
}

__global__ void row_sum(const float* x, float* y, int d, bool serial) {
    const int row = blockIdx.x;
    if (serial) {
        if (threadIdx.x == 0) {
            float total = 0;
            for (int j = 0; j < d; ++j) total += x[row*d+j];
            y[row] = total;
        }
    } else {
        float total = 0;
        for (int j = threadIdx.x; j < d; j += blockDim.x) total += x[row*d+j];
        total = block_sum(total);
        if (threadIdx.x == 0) y[row] = total;
    }
}

__global__ void row_softmax(const float* x, float* y, int d) {
    const int row = blockIdx.x;
    float peak = -CUDART_INF_F;
    for (int j = threadIdx.x; j < d; j += blockDim.x) peak = fmaxf(peak, x[row*d+j]);
    peak = block_max(peak);
    float total = 0;
    for (int j = threadIdx.x; j < d; j += blockDim.x)
        total += peak == -CUDART_INF_F ? 0.0f : expf(x[row*d+j] - peak);
    total = block_sum(total);
    for (int j = threadIdx.x; j < d; j += blockDim.x)
        y[row*d+j] = total == 0.0f ? 0.0f : expf(x[row*d+j] - peak) / total;
}

extern "C" int gkl_row(const float* x, float* y, int rows, int d, int kind, cudaStream_t s) {
    if (rows < 0 || d <= 0 || kind < 0 || kind > 2) return cudaErrorInvalidValue;
    if (!rows) return cudaSuccess;
    if (kind == 2) row_softmax<<<rows, 256, 0, s>>>(x, y, d);
    else row_sum<<<rows, 256, 0, s>>>(x, y, d, kind == 0);
    return cudaGetLastError();
}

template<bool RMS, bool Residual>
__global__ void normalize(const float* x, const float* r, const float* gamma,
                          const float* beta, float* y, int d, float eps) {
    const int row = blockIdx.x;
    float total = 0;
    for (int j = threadIdx.x; j < d; j += blockDim.x) {
        const float v = x[row*d+j] + (Residual ? r[row*d+j] : 0.0f);
        total += RMS ? v*v : v;
    }
    const float statistic = block_sum(total) / d;
    float variance = statistic;
    if (!RMS) {
        total = 0;
        for (int j = threadIdx.x; j < d; j += blockDim.x) {
            const float centered = x[row*d+j] - statistic;
            total += centered * centered;
        }
        variance = block_sum(total) / d;
    }
    const float inverse = rsqrtf(variance + eps);
    for (int j = threadIdx.x; j < d; j += blockDim.x) {
        const float v = x[row*d+j] + (Residual ? r[row*d+j] : 0.0f);
        y[row*d+j] = (RMS ? v : v-statistic) * inverse * gamma[j] + (RMS ? 0.0f : beta[j]);
    }
}

extern "C" int gkl_norm(const float* x, const float* residual, const float* gamma,
                        const float* beta, float* y, int rows, int d, float eps, int kind, cudaStream_t s) {
    if (rows < 0 || d <= 0 || !(eps > 0) || kind < 0 || kind > 2) return cudaErrorInvalidValue;
    if (!rows) return cudaSuccess;
    if (kind == 0) normalize<false, false><<<rows, 256, 0, s>>>(x, nullptr, gamma, beta, y, d, eps);
    else if (kind == 1) normalize<true, false><<<rows, 256, 0, s>>>(x, nullptr, gamma, nullptr, y, d, eps);
    else normalize<true, true><<<rows, 256, 0, s>>>(x, residual, gamma, nullptr, y, d, eps);
    return cudaGetLastError();
}

__global__ void bias_relu(const float* x, const float* bias, float* y, int64_t n, int d) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = fmaxf(x[i] + bias[i % d], 0.0f);
}

extern "C" int gkl_bias_relu(const float* x, const float* bias, float* y, int rows, int d, cudaStream_t s) {
    if (rows < 0 || d <= 0) return cudaErrorInvalidValue;
    const int64_t n = static_cast<int64_t>(rows) * d;
    if (n) bias_relu<<<blocks_for(n), 256, 0, s>>>(x, bias, y, n, d);
    return cudaGetLastError();
}

__global__ void scan_small(const float* x, float* y, int d) {
    __shared__ float tile[256];
    const int t = threadIdx.x, row = blockIdx.x;
    tile[t] = t < d ? x[row*d+t] : 0.0f;
    __syncthreads();
    for (int step = 1; step < d; step *= 2) {
        const float previous = t >= step ? tile[t-step] : 0.0f;
        __syncthreads();
        tile[t] += previous;
        __syncthreads();
    }
    if (t < d) y[row*d+t] = tile[t];
}

extern "C" int gkl_scan(const float* x, float* y, int rows, int d, cudaStream_t s) {
    if (rows < 0 || d < 1 || d > 256) return cudaErrorInvalidValue;
    if (rows) scan_small<<<rows, 256, 0, s>>>(x, y, d);
    return cudaGetLastError();
}

__global__ void rope(const float* x, const float* cosine, const float* sine, float* y,
                     int64_t pairs, int d, bool split) {
    const int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t < pairs) {
        const int row = t / (d/2), p = t % (d/2);
        const int a = row*d + (split ? p : 2*p), b = split ? a+d/2 : a+1;
        const float first = x[a], second = x[b], c = cosine[t], s = sine[t];
        y[a] = first*c - second*s;
        y[b] = first*s + second*c;
    }
}

extern "C" int gkl_rope(const float* x, const float* cosine, const float* sine,
                        float* y, int rows, int d, int split, cudaStream_t s) {
    if (rows < 0 || d <= 0 || d % 2) return cudaErrorInvalidValue;
    const int64_t pairs = static_cast<int64_t>(rows) * d/2;
    if (pairs) rope<<<blocks_for(pairs), 256, 0, s>>>(x, cosine, sine, y, pairs, d, split);
    return cudaGetLastError();
}

__global__ void quantize(const float* x, int8_t* q, float* scales, int d) {
    const int row = blockIdx.x;
    float peak = 0;
    for (int j = threadIdx.x; j < d; j += blockDim.x) peak = fmaxf(peak, fabsf(x[row*d+j]));
    peak = block_max(peak);
    const float scale = peak == 0.0f ? 1.0f : peak * (1.0f / 127.0f);
    if (threadIdx.x == 0) scales[row] = scale;
    for (int j = threadIdx.x; j < d; j += blockDim.x)
        q[row*d+j] = static_cast<int8_t>(fminf(127.0f, fmaxf(-127.0f, nearbyintf(x[row*d+j] / scale))));
}

extern "C" int gkl_quantize(const float* x, int8_t* q, float* scales, int rows, int d, cudaStream_t s) {
    if (rows < 0 || d <= 0) return cudaErrorInvalidValue;
    if (rows) quantize<<<rows, 256, 0, s>>>(x, q, scales, d);
    return cudaGetLastError();
}
