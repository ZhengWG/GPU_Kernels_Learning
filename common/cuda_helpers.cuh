#pragma once

#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>

inline int blocks_for(int64_t size, int threads = 256) {
    return static_cast<int>((size + threads - 1) / threads);
}

__device__ inline float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset /= 2)
        value += __shfl_down_sync(0xffffffff, value, offset);
    return value;
}

__device__ inline float block_sum(float value) {
    __shared__ float partials[32];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    value = warp_sum(value);
    if (lane == 0) partials[warp] = value;
    __syncthreads();
    value = (threadIdx.x < blockDim.x / 32) ? partials[lane] : 0.0f;
    if (warp == 0) value = warp_sum(value);
    if (threadIdx.x == 0) partials[0] = value;
    __syncthreads();
    value = partials[0];
    __syncthreads();
    return value;
}

__device__ inline float block_max(float value) {
    __shared__ float partials[32];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    for (int offset = 16; offset > 0; offset /= 2)
        value = fmaxf(value, __shfl_down_sync(0xffffffff, value, offset));
    if (lane == 0) partials[warp] = value;
    __syncthreads();
    value = threadIdx.x < blockDim.x / 32 ? partials[lane] : -CUDART_INF_F;
    if (warp == 0)
        for (int offset = 16; offset > 0; offset /= 2)
            value = fmaxf(value, __shfl_down_sync(0xffffffff, value, offset));
    if (threadIdx.x == 0) partials[0] = value;
    __syncthreads();
    value = partials[0];
    __syncthreads();
    return value;
}
