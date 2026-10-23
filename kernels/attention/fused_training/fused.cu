#include "common/cuda_helpers.cuh"
#include "common/philox.cuh"
#include <cuda_fp16.h>
#include <cuda_bf16.h>

struct Shape {
    int b, hq, hkv, nq, nk, d, dv;
    int64_t strides[12];
    bool causal;
    uint64_t seed, offset, threshold;
    float inverse_keep;
};

template<class T>
__device__ float read(const T* ptr, const Shape& s, int which,
                      int b, int h, int n, int c) {
    const int64_t* st = s.strides + which * 4;
    return float(ptr[b*st[0] + h*st[1] + n*st[2] + c*st[3]]);
}

__device__ bool visible(const Shape& s, int i, int j) {
    return !s.causal || int64_t(j) <= int64_t(i) + s.nk - s.nq;
}

__device__ float multiplier(const Shape& s, int row, int j) {
    return dropout_multiplier(s.seed, s.offset + uint64_t(row)*s.nk+j,
                              s.threshold, s.inverse_keep);
}

template<class T>
__global__ void forward_kernel(const T* q, const T* k, const T* v,
                                float* out, float* maxima, float* sums, Shape s) {
    const int row = blockIdx.x, c = threadIdx.x;
    const int i = row % s.nq, h = (row / s.nq) % s.hq;
    const int b = row / (s.nq*s.hq), kh = h / (s.hq/s.hkv);
    const float qi = c < s.d ? read(q,s,0,b,h,i,c) : 0;
    float m = -CUDART_INF_F, l = 0, u = 0;
    for (int j = 0; j < s.nk; ++j) {
        if (!visible(s,i,j)) continue;
        const float kj = c < s.d ? read(k,s,1,b,kh,j,c) : 0;
        const float score = block_sum(qi*kj) * rsqrtf(float(s.d));
        const float next = fmaxf(m,score);
        const float alpha = l == 0 ? 0 : expf(m-next);
        const float beta = expf(score-next);
        const float r = multiplier(s,row,j);
        u = alpha*u + (c < s.dv ? beta*r*read(v,s,2,b,kh,j,c) : 0);
        l = alpha*l + beta;
        m = next;
    }
    if (c < s.dv) out[row*s.dv+c] = l == 0 ? 0 : u/l;
    if (c == 0) { maxima[row] = m; sums[row] = l; }
}

template<class T>
__global__ void dq_kernel(const T* q, const T* k, const T* v,
                           const float* out, const float* dout,
                           const float* maxima, const float* sums,
                           float* delta, float* dq, Shape s) {
    const int row = blockIdx.x, c = threadIdx.x;
    const int i = row % s.nq, h = (row/s.nq) % s.hq;
    const int b = row/(s.nq*s.hq), kh = h/(s.hq/s.hkv);
    const float go = c < s.dv ? dout[row*s.dv+c] : 0;
    const float di = block_sum(c < s.dv ? go*out[row*s.dv+c] : 0);
    if (c == 0) delta[row] = di;
    const float qi = c < s.d ? read(q,s,0,b,h,i,c) : 0;
    float grad = 0;
    for (int j = 0; j < s.nk; ++j) {
        if (!visible(s,i,j) || sums[row] == 0) continue;
        const float kj = c < s.d ? read(k,s,1,b,kh,j,c) : 0;
        const float score = block_sum(qi*kj)*rsqrtf(float(s.d));
        const float p = expf(score-maxima[row])/sums[row];
        const float dp = block_sum(c < s.dv ? go*read(v,s,2,b,kh,j,c) : 0)
                         * multiplier(s,row,j);
        const float ds = p*(dp-di)*rsqrtf(float(s.d));
        grad += ds*kj;
    }
    if (c < s.d) dq[row*s.d+c] = grad;
}

template<class T>
__global__ void dkv_kernel(const T* q, const T* k, const T* v,
                            const float* dout, const float* maxima,
                            const float* sums, const float* delta,
                            float* dk, float* dv, Shape s) {
    const int kvrow = blockIdx.x, c = threadIdx.x;
    const int j = kvrow % s.nk, kh = (kvrow/s.nk) % s.hkv;
    const int b = kvrow/(s.nk*s.hkv), groups = s.hq/s.hkv;
    const float kj = c < s.d ? read(k,s,1,b,kh,j,c) : 0;
    const float vj = c < s.dv ? read(v,s,2,b,kh,j,c) : 0;
    float gk = 0, gv = 0;
    for (int h = kh*groups; h < (kh+1)*groups; ++h) {
        for (int i = 0; i < s.nq; ++i) {
            const int row = (b*s.hq+h)*s.nq+i;
            if (!visible(s,i,j) || sums[row] == 0) continue;
            const float qi = c < s.d ? read(q,s,0,b,h,i,c) : 0;
            const float go = c < s.dv ? dout[row*s.dv+c] : 0;
            const float score = block_sum(qi*kj)*rsqrtf(float(s.d));
            const float p = expf(score-maxima[row])/sums[row];
            const float r = multiplier(s,row,j);
            const float dp = block_sum(go*vj)*r;
            const float ds = p*(dp-delta[row])*rsqrtf(float(s.d));
            gk += ds*qi;
            gv += p*r*go;
        }
    }
    if (c < s.d) dk[kvrow*s.d+c] = gk;
    if (c < s.dv) dv[kvrow*s.dv+c] = gv;
}

template<class T>
void launch(const void* q, const void* k, const void* v, float* out,
            float* maxima, float* sums, const float* dout, float* delta,
            float* dq, float* dk, float* dv, Shape s, bool backward, cudaStream_t stream) {
    const int rows = s.b*s.hq*s.nq, kvrows = s.b*s.hkv*s.nk;
    auto tq = static_cast<const T*>(q), tk = static_cast<const T*>(k), tv = static_cast<const T*>(v);
    if (!backward) {
        if (rows) forward_kernel<<<rows,128,0,stream>>>(tq,tk,tv,out,maxima,sums,s);
    } else {
        if (rows) dq_kernel<<<rows,128,0,stream>>>(tq,tk,tv,out,dout,maxima,sums,delta,dq,s);
        if (kvrows) dkv_kernel<<<kvrows,128,0,stream>>>(tq,tk,tv,dout,maxima,sums,delta,dk,dv,s);
    }
}

extern "C" int gkl_fused(const void* q, const void* k, const void* v,
    float* out, float* maxima, float* sums, const float* dout, float* delta,
    float* dq, float* dk, float* dv, const int64_t* strides,
    int b, int hq, int hkv, int nq, int nk, int d, int value_d,
    int dtype, int causal, int backward, uint64_t seed, uint64_t offset,
    uint64_t threshold, float inverse_keep, cudaStream_t stream) {
    Shape s{b,hq,hkv,nq,nk,d,value_d,{},bool(causal),seed,offset,threshold,inverse_keep};
    for (int i=0; i<12; ++i) s.strides[i] = strides[i];
    if (dtype == 0) launch<float>(q,k,v,out,maxima,sums,dout,delta,dq,dk,dv,s,backward,stream);
    if (dtype == 1) launch<half>(q,k,v,out,maxima,sums,dout,delta,dq,dk,dv,s,backward,stream);
    if (dtype == 2) launch<__nv_bfloat16>(q,k,v,out,maxima,sums,dout,delta,dq,dk,dv,s,backward,stream);
    return cudaGetLastError();
}
