#include "common/cuda_helpers.cuh"
#include "common/philox.cuh"
#include <curand_kernel.h>

__global__ void words_kernel(uint32_t* out, int n, uint64_t seed,
                             uint64_t offset, bool reference) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (reference) {
        curandStatePhilox4_32_10_t state;
        curand_init(seed, 0, offset + i, &state);
        out[i] = curand(&state);
    } else {
        out[i] = philox_word(seed, offset + i);
    }
}

__global__ void mask_kernel(uint8_t* out, int n, uint64_t seed,
                            uint64_t offset, uint64_t threshold) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = threshold == 0 || uint64_t(philox_word(seed, offset+i)) >= threshold;
}

extern "C" int gkl_random(void* out, int n, uint64_t seed, uint64_t offset,
                          uint64_t threshold, int mode, cudaStream_t stream) {
    if (!n) return 0;
    if (mode == 2)
        mask_kernel<<<blocks_for(n),256,0,stream>>>(static_cast<uint8_t*>(out),n,seed,offset,threshold);
    else
        words_kernel<<<blocks_for(n),256,0,stream>>>(static_cast<uint32_t*>(out),n,seed,offset,mode==1);
    return cudaGetLastError();
}
