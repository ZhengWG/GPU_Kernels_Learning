#pragma once

#include <cuda_runtime.h>
#include <cstdint>

// Philox4x32-10: counter-based random access, independent of launch geometry.
__device__ inline uint32_t philox_word(uint64_t seed, uint64_t draw) {
    uint4 c = make_uint4(uint32_t(draw / 4), uint32_t((draw / 4) >> 32), 0, 0);
    uint32_t k0 = uint32_t(seed), k1 = uint32_t(seed >> 32);
    #pragma unroll
    for (int round = 0; round < 10; ++round) {
        const uint32_t hi0 = __umulhi(0xD2511F53u, c.x);
        const uint32_t hi1 = __umulhi(0xCD9E8D57u, c.z);
        c = make_uint4(hi1 ^ c.y ^ k0, 0xCD9E8D57u * c.z,
                       hi0 ^ c.w ^ k1, 0xD2511F53u * c.x);
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    switch (draw % 4) {
        case 0: return c.x;
        case 1: return c.y;
        case 2: return c.z;
        default: return c.w;
    }
}

__device__ inline float dropout_multiplier(
    uint64_t seed, uint64_t draw, uint64_t threshold, float inverse_keep) {
    return threshold == 0 || uint64_t(philox_word(seed, draw)) >= threshold
        ? inverse_keep : 0.0f;
}
