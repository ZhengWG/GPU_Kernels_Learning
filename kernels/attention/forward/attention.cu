#include "common/cuda_helpers.cuh"
#include <cuda_fp16.h>

__device__ int length(const int* lengths, int batch, int fallback) {
    return lengths ? lengths[batch] : fallback;
}

template<typename T>
__global__ void scores_kernel(const T* q, const T* k, float* scores, const int* qlengths,
                              const int* klengths, int hq, int hkv, int nq, int nk, int d, bool causal) {
    const int row = blockIdx.x, b = row/(hq*nq), h = (row/nq)%hq, i = row%nq;
    const int qlen = length(qlengths, b, nq), klen = length(klengths, b, nk);
    for (int j = threadIdx.x; j < nk; j += blockDim.x) {
        float dot = 0;
        const bool valid = i < qlen && j < klen && (!causal || j <= klen-qlen+i);
        if (valid)
            for (int c = 0; c < d; ++c)
                dot = fmaf(float(q[row*d+c]), float(k[((b*hkv+h/(hq/hkv))*nk+j)*d+c]), dot);
        scores[row*nk+j] = valid ? dot*rsqrtf(float(d)) : -CUDART_INF_F;
    }
}

__global__ void softmax_kernel(float* scores, int nk) {
    const int row = blockIdx.x;
    float peak = -CUDART_INF_F;
    for (int j = threadIdx.x; j < nk; j += blockDim.x) peak = fmaxf(peak, scores[row*nk+j]);
    peak = block_max(peak);
    float total = 0;
    for (int j = threadIdx.x; j < nk; j += blockDim.x)
        total += peak == -CUDART_INF_F ? 0 : expf(scores[row*nk+j]-peak);
    total = block_sum(total);
    for (int j = threadIdx.x; j < nk; j += blockDim.x)
        scores[row*nk+j] = total == 0 ? 0 : expf(scores[row*nk+j]-peak)/total;
}

template<typename T>
__global__ void values_kernel(const float* scores, const T* v, T* out,
                              int hq, int hkv, int nq, int nk, int dv) {
    const int row = blockIdx.x, b = row/(hq*nq), h = (row/nq)%hq;
    for (int c = threadIdx.x; c < dv; c += blockDim.x) {
        float total = 0;
        for (int j = 0; j < nk; ++j)
            total = fmaf(scores[row*nk+j], float(v[((b*hkv+h/(hq/hkv))*nk+j)*dv+c]), total);
        out[row*dv+c] = T(total);
    }
}

template<typename T>
__global__ void online_kernel(const T* q, const T* k, const T* v, T* out,
                              const int* qlengths, const int* klengths,
                              int hq, int hkv, int nq, int nk, int d, int dv, bool causal) {
    const int row = blockIdx.x, b = row/(hq*nq), h = (row/nq)%hq, i = row%nq, c = threadIdx.x;
    const int qlen = length(qlengths, b, nq), klen = length(klengths, b, nk), kh = h/(hq/hkv);
    float m = -CUDART_INF_F, l = 0, u = 0;
    if (i < qlen)
        for (int j = 0; j < klen; ++j) {
            if (causal && j > klen-qlen+i) continue;
            float dot = c < d ? float(q[row*d+c])*float(k[((b*hkv+kh)*nk+j)*d+c]) : 0;
            dot = block_sum(dot)*rsqrtf(float(d));
            const float next = fmaxf(m, dot), alpha = l == 0 ? 0 : expf(m-next), w = expf(dot-next);
            l = alpha*l+w;
            if (c < dv) u = alpha*u+w*float(v[((b*hkv+kh)*nk+j)*dv+c]);
            m = next;
        }
    if (c < dv) out[row*dv+c] = T(l == 0 ? 0 : u/l);
}

template<typename T>
__global__ void tiled_kernel(const T* q, const T* k, const T* v, T* out,
                             const int* qlengths, const int* klengths,
                             int hq, int hkv, int nq, int nk, int d, int dv, bool causal) {
    __shared__ float sq[4*128], sk[128*32], sv[32*128];
    const int tid = threadIdx.x, warp = tid/32, lane = tid%32;
    const int b = blockIdx.y/hq, h = blockIdx.y%hq, kh = h/(hq/hkv);
    const int q0 = blockIdx.x*4, qi = q0+warp;
    const int qlen = length(qlengths, b, nq), klen = length(klengths, b, nk);
    for (int p = tid; p < 4*d; p += 128) {
        const int r = p/d, c = p%d;
        sq[r*128+c] = q0+r < qlen ? float(q[((b*hq+h)*nq+q0+r)*d+c]) : 0;
    }
    __syncthreads();
    float m = -CUDART_INF_F, l = 0, u[4] = {};
    for (int start = 0; start < klen; start += 32) {
        for (int p = tid; p < 32*d; p += 128) {
            const int j = p/d, c = p%d;
            sk[c*32+j] = start+j < klen ? float(k[((b*hkv+kh)*nk+start+j)*d+c]) : 0;
        }
        for (int p = tid; p < 32*dv; p += 128) {
            const int j = p/dv, c = p%dv;
            sv[j*128+c] = start+j < klen ? float(v[((b*hkv+kh)*nk+start+j)*dv+c]) : 0;
        }
        __syncthreads();
        const int j = start+lane;
        const bool valid = qi < qlen && j < klen && (!causal || j <= klen-qlen+qi);
        float score = 0;
        if (valid)
            for (int c = 0; c < d; ++c) score = fmaf(sq[warp*128+c], sk[c*32+lane], score);
        score = valid ? score*rsqrtf(float(d)) : -CUDART_INF_F;
        float peak = score;
        for (int offset = 16; offset; offset /= 2)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, offset));
        const float next = fmaxf(m, peak), alpha = l == 0 ? 0 : expf(m-next);
        const float w = valid ? expf(score-next) : 0;
        float total = w;
        for (int offset = 16; offset; offset /= 2)
            total += __shfl_xor_sync(0xffffffff, total, offset);
        l = alpha*l+total;
        for (int feature = 0; feature < 4; ++feature) u[feature] *= alpha;
        for (int key = 0; key < 32; ++key) {
            const float weight = __shfl_sync(0xffffffff, w, key);
            #pragma unroll
            for (int feature = 0; feature < 4; ++feature) {
                const int c = lane+feature*32;
                if (c < dv) u[feature] = fmaf(weight, sv[key*128+c], u[feature]);
            }
        }
        m = next;
        __syncthreads();
    }
    if (qi < nq)
        for (int feature = 0; feature < 4; ++feature) {
            const int c = lane+feature*32;
            if (c < dv) out[((b*hq+h)*nq+qi)*dv+c] = T(l == 0 ? 0 : u[feature]/l);
        }
}

template<typename T>
int launch(const T* q, const T* k, const T* v, T* out, float* scratch,
           const int* qlengths, const int* klengths, int batch, int hq, int hkv,
           int nq, int nk, int d, int dv, int causal, int version, cudaStream_t stream) {
    const int rows = batch*hq*nq;
    if (!rows) return cudaSuccess;
    if (version == 0) {
        if (!nk) return cudaMemsetAsync(out, 0, static_cast<size_t>(rows)*dv*sizeof(T), stream);
        scores_kernel<<<rows, 128, 0, stream>>>(q, k, scratch, qlengths, klengths, hq, hkv, nq, nk, d, causal);
        if (cudaError_t error = cudaGetLastError(); error != cudaSuccess) return error;
        softmax_kernel<<<rows, 128, 0, stream>>>(scratch, nk);
        if (cudaError_t error = cudaGetLastError(); error != cudaSuccess) return error;
        values_kernel<<<rows, 128, 0, stream>>>(scratch, v, out, hq, hkv, nq, nk, dv);
    } else if (version == 1) {
        online_kernel<<<rows, 128, 0, stream>>>(q, k, v, out, qlengths, klengths, hq, hkv, nq, nk, d, dv, causal);
    } else {
        tiled_kernel<<<dim3((nq+3)/4, batch*hq), 128, 0, stream>>>(q, k, v, out, qlengths, klengths, hq, hkv, nq, nk, d, dv, causal);
    }
    return cudaGetLastError();
}

extern "C" int gkl_attention(const void* q, const void* k, const void* v, void* out,
                             float* scratch, const int* qlengths, const int* klengths,
                             int batch, int hq, int hkv, int nq, int nk, int d, int dv,
                             int causal, int version, int half_input, cudaStream_t stream) {
    if (half_input)
        return launch(static_cast<const half*>(q), static_cast<const half*>(k), static_cast<const half*>(v), static_cast<half*>(out),
                      scratch, qlengths, klengths, batch, hq, hkv, nq, nk, d, dv, causal, version, stream);
    return launch(static_cast<const float*>(q), static_cast<const float*>(k), static_cast<const float*>(v), static_cast<float*>(out),
                  scratch, qlengths, klengths, batch, hq, hkv, nq, nk, d, dv, causal, version, stream);
}
