#include "common/cuda_helpers.cuh"
#include <cuda.h>
#include <cuda_fp16.h>
#include <cstring>

__device__ uint32_t shared_address(const void* p) {
    return uint32_t(__cvta_generic_to_shared(p));
}

__device__ uint64_t descriptor(const void* p, int leading_bytes) {
    return uint64_t(shared_address(p) >> 4)
        | (uint64_t(leading_bytes >> 4) << 16)
        | (uint64_t(128 >> 4) << 32);
}

__device__ void mma(float& d0, float& d1, float& d2, float& d3,
                     uint64_t a, uint64_t b) {
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, 1, 0; "
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 "
        "{%0,%1,%2,%3}, %4, %5, p, 1, 1, 0, 0; }"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "l"(a), "l"(b) : "memory");
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
}

__device__ void tma_copy(half* dest, const CUtensorMap* map, int k, int row,
                          uint64_t* barrier) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2,%3}], [%4];"
        :: "r"(shared_address(dest)), "l"(map), "r"(k), "r"(row),
           "r"(shared_address(barrier)) : "memory");
}

template<bool TMA>
__global__ void hopper_kernel(const half* a, const half* b, float* out, int n, int k,
    const __grid_constant__ CUtensorMap map_a, const __grid_constant__ CUtensorMap map_b) {
    __shared__ __align__(128) half sa[1024];
    __shared__ __align__(128) half sb[128];
    __shared__ __align__(8) uint64_t barrier;
    const int t = threadIdx.x, mi = blockIdx.y*64, ni = blockIdx.x*8;
    const uint32_t bar = shared_address(&barrier);
    if constexpr (TMA) {
        if (t == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
        // Publish generic shared writes to the asynchronous proxy before TMA.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
    }
    float d0=0, d1=0, d2=0, d3=0;
    const uint64_t da = descriptor(sa,1024), db = descriptor(sb,128);
    unsigned phase = 0;
    for (int kk=0; kk<k; kk+=16) {
        if constexpr (TMA) {
            if (t == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 2304;"
                             :: "r"(bar) : "memory");
                tma_copy(sa,&map_a,kk,mi,&barrier);
                tma_copy(sa+512,&map_a,kk+8,mi,&barrier);
                tma_copy(sb,&map_b,kk,ni,&barrier);
                tma_copy(sb+64,&map_b,kk+8,ni,&barrier);
            }
            unsigned done;
            do {
                asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; "
                             "selp.u32 %0, 1, 0, p; }"
                             : "=r"(done) : "r"(bar), "r"(phase) : "memory");
            } while (!done);
            phase ^= 1;
            __syncthreads();
        } else {
            // Physical shared layout [K/8, M-or-N, K%8], with no swizzle.
            for (int index=t; index<1024; index+=128) {
                const int m = (index/8)%64, c = (index/512)*8+index%8;
                sa[index] = a[(mi+m)*k+kk+c];
            }
            const int row = (t/8)%8, c = (t/64)*8+t%8;
            sb[t] = b[(ni+row)*k+kk+c];
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncthreads();
        }
        mma(d0,d1,d2,d3,da,db);
        // All WGMMA readers must finish before either producer overwrites shared.
        __syncthreads();
    }
    const int row = mi+(t/32)*16+(t%32)/4, col = ni+(t%4)*2;
    out[row*n+col] = d0; out[row*n+col+1] = d1;
    out[(row+8)*n+col] = d2; out[(row+8)*n+col+1] = d3;
    if constexpr (TMA)
        if (t==0) asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
}

extern "C" int gkl_hopper_maps(const void* a, const void* b, int m, int n, int k, void* maps) {
    alignas(64) CUtensorMap encoded[2];
    uint64_t dims[2] = {uint64_t(k),uint64_t(m)};
    uint64_t strides[1] = {uint64_t(k)*2};
    uint32_t box[2] = {8,64}, element[2] = {1,1};
    for (int i=0; i<2; ++i) {
        dims[1] = i ? n : m; box[1] = i ? 8 : 64;
        CUresult status = cuTensorMapEncodeTiled(&encoded[i],CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
            2,const_cast<void*>(i ? b : a),dims,strides,box,element,
            CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_NONE,
            CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (status != CUDA_SUCCESS) return int(status);
    }
    std::memcpy(maps,encoded,sizeof(encoded));
    return 0;
}

extern "C" int gkl_hopper(const half* a, const half* b, float* out,
                          int m, int n, int k, const void* maps, int tma, cudaStream_t stream) {
    alignas(64) CUtensorMap encoded[2]{};
    if (tma) std::memcpy(encoded,maps,sizeof(encoded));
    dim3 grid(n/8,m/64);
    if (tma) hopper_kernel<true><<<grid,128,0,stream>>>(a,b,out,n,k,encoded[0],encoded[1]);
    else hopper_kernel<false><<<grid,128,0,stream>>>(a,b,out,n,k,encoded[0],encoded[1]);
    return cudaGetLastError();
}
