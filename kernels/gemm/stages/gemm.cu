#include "common/cuda_helpers.cuh"
#include <cuda_fp16.h>
#include <cuda_pipeline.h>
#include <mma.h>

__global__ void gemm_direct(const float* a, const float* b, float* c, int m, int n, int k) {
    const int row = blockIdx.y*16+threadIdx.y, col = blockIdx.x*16+threadIdx.x;
    float total = 0;
    if (row < m && col < n) {
        for (int t = 0; t < k; ++t) total = fmaf(a[row*k+t], b[t*n+col], total);
        c[row*n+col] = total;
    }
}

__global__ void gemm_shared(const float* a, const float* b, float* c, int m, int n, int k) {
    __shared__ float sa[16][16], sb[16][16];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row = blockIdx.y*16+ty, col = blockIdx.x*16+tx;
    float total = 0;
    for (int start = 0; start < k; start += 16) {
        sa[ty][tx] = row < m && start+tx < k ? a[row*k+start+tx] : 0.0f;
        sb[ty][tx] = start+ty < k && col < n ? b[(start+ty)*n+col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < 16; ++t) total = fmaf(sa[ty][t], sb[t][tx], total);
        __syncthreads();
    }
    if (row < m && col < n) c[row*n+col] = total;
}

__global__ void gemm_register(const float* a, const float* b, float* c, int m, int n, int k) {
    __shared__ float sa[32][16], sb[16][32];
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty*16+tx;
    const int r0 = blockIdx.y*32, c0 = blockIdx.x*32;
    float acc[2][2] = {};
    for (int start = 0; start < k; start += 16) {
        for (int i = tid; i < 512; i += 256) {
            const int ar = i/16, ak = i%16, bk = i/32, bc = i%32;
            sa[ar][ak] = r0+ar < m && start+ak < k ? a[(r0+ar)*k+start+ak] : 0.0f;
            sb[bk][bc] = start+bk < k && c0+bc < n ? b[(start+bk)*n+c0+bc] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < 16; ++t)
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    acc[i][j] = fmaf(sa[ty+i*16][t], sb[t][tx+j*16], acc[i][j]);
        __syncthreads();
    }
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            const int row = r0+ty+i*16, col = c0+tx+j*16;
            if (row < m && col < n) c[row*n+col] = acc[i][j];
        }
}

__device__ void prefetch(float* sa, float* sb, const float* a, const float* b,
                          int row, int col, int tx, int ty, int start, int m, int n, int k) {
    if (row < m && start+tx < k) __pipeline_memcpy_async(sa+ty*16+tx, a+row*k+start+tx, 4);
    else sa[ty*16+tx] = 0.0f;
    if (start+ty < k && col < n) __pipeline_memcpy_async(sb+ty*16+tx, b+(start+ty)*n+col, 4);
    else sb[ty*16+tx] = 0.0f;
    __pipeline_commit();
}

__global__ void gemm_async(const float* a, const float* b, float* c, int m, int n, int k) {
    __shared__ float sa[2][16][16], sb[2][16][16];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row = blockIdx.y*16+ty, col = blockIdx.x*16+tx;
    float total = 0;
    if (k > 0) prefetch(&sa[0][0][0], &sb[0][0][0], a, b, row, col, tx, ty, 0, m, n, k);
    for (int start = 0, slot = 0; start < k; start += 16, slot ^= 1) {
        __pipeline_wait_prior(0);
        __syncthreads();
        if (start+16 < k)
            prefetch(&sa[slot^1][0][0], &sb[slot^1][0][0], a, b, row, col, tx, ty, start+16, m, n, k);
        #pragma unroll
        for (int t = 0; t < 16; ++t) total = fmaf(sa[slot][ty][t], sb[slot][t][tx], total);
        __syncthreads();
    }
    if (row < m && col < n) c[row*n+col] = total;
}

__global__ void gemm_wmma(const half* a, const half* b, float* c, int m, int n, int k) {
    using namespace nvcuda;
    __shared__ __align__(32) half sa[4][256], sb[4][256];
    __shared__ __align__(32) float sc[4][256];
    const int warp = threadIdx.x/32, lane = threadIdx.x%32;
    const int r0 = blockIdx.y*32+(warp/2)*16, c0 = blockIdx.x*32+(warp%2)*16;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bf;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    for (int start = 0; start < k; start += 16) {
        for (int i = lane; i < 256; i += 32) {
            const int row = i/16, col = i%16;
            sa[warp][i] = r0+row < m && start+col < k ? a[(r0+row)*k+start+col] : __float2half(0.0f);
            sb[warp][i] = start+row < k && c0+col < n ? b[(start+row)*n+c0+col] : __float2half(0.0f);
        }
        __syncwarp();
        wmma::load_matrix_sync(af, sa[warp], 16);
        wmma::load_matrix_sync(bf, sb[warp], 16);
        wmma::mma_sync(acc, af, bf, acc);
        __syncwarp();
    }
    wmma::store_matrix_sync(sc[warp], acc, 16, wmma::mem_row_major);
    __syncwarp();
    for (int i = lane; i < 256; i += 32)
        if (r0+i/16 < m && c0+i%16 < n) c[(r0+i/16)*n+c0+i%16] = sc[warp][i];
}

extern "C" int gkl_gemm(const void* a, const void* b, float* c, int m, int n, int k,
                        int version, cudaStream_t stream) {
    if (m < 0 || n < 0 || k < 0 || version < 0 || version > 4) return cudaErrorInvalidValue;
    if (!m || !n) return cudaSuccess;
    const dim3 grid16((n+15)/16, (m+15)/16), grid32((n+31)/32, (m+31)/32), threads(16, 16);
    const float *af = static_cast<const float*>(a), *bf = static_cast<const float*>(b);
    if (version == 0) gemm_direct<<<grid16, threads, 0, stream>>>(af, bf, c, m, n, k);
    else if (version == 1) gemm_shared<<<grid16, threads, 0, stream>>>(af, bf, c, m, n, k);
    else if (version == 2) gemm_register<<<grid32, threads, 0, stream>>>(af, bf, c, m, n, k);
    else if (version == 3) gemm_async<<<grid16, threads, 0, stream>>>(af, bf, c, m, n, k);
    else gemm_wmma<<<grid32, 128, 0, stream>>>(static_cast<const half*>(a), static_cast<const half*>(b), c, m, n, k);
    return cudaGetLastError();
}
