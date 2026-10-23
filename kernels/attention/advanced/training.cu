#include "common/cuda_helpers.cuh"

__device__ float multiplier(const unsigned char* keep, int index, float scale) {
    return keep ? (keep[index] ? scale : 0.f) : 1.f;
}

__global__ void probabilities(const float* q, const float* k, float* p,
                              int hq, int hkv, int nq, int nk, int d, bool causal) {
    int row=blockIdx.x, b=row/(hq*nq), h=(row/nq)%hq, i=row%nq;
    float peak=-CUDART_INF_F;
    for (int j=threadIdx.x; j<nk; j+=blockDim.x) {
        float s=0;
        for (int c=0; c<d; ++c) s=fmaf(q[row*d+c], k[((b*hkv+h/(hq/hkv))*nk+j)*d+c], s);
        s=causal && j>nk-nq+i ? -CUDART_INF_F : s*rsqrtf(float(d));
        p[row*nk+j]=s; peak=fmaxf(peak,s);
    }
    peak=block_max(peak);
    float total=0;
    for (int j=threadIdx.x; j<nk; j+=blockDim.x) {
        float x=peak==-CUDART_INF_F ? 0.f : expf(p[row*nk+j]-peak);
        p[row*nk+j]=x; total+=x;
    }
    total=block_sum(total);
    for (int j=threadIdx.x; j<nk; j+=blockDim.x) p[row*nk+j]=total==0 ? 0.f : p[row*nk+j]/total;
}

__global__ void output_kernel(const float* p, const float* v, const unsigned char* keep,
                              float* out, int hq, int hkv, int nq, int nk, int dv, float scale) {
    int row=blockIdx.x, b=row/(hq*nq), h=(row/nq)%hq, c=threadIdx.x;
    if (c>=dv) return;
    float sum=0;
    for (int j=0; j<nk; ++j) sum=fmaf(p[row*nk+j]*multiplier(keep,row*nk+j,scale),v[((b*hkv+h/(hq/hkv))*nk+j)*dv+c],sum);
    out[row*dv+c]=sum;
}

__global__ void derivative_scores(const float* p, const float* v, const float* dout,
                                  const unsigned char* keep, float* ds,
                                  int hq, int hkv, int nq, int nk, int d, int dv, float scale) {
    int row=blockIdx.x, b=row/(hq*nq), h=(row/nq)%hq;
    float delta=0;
    for (int j=threadIdx.x; j<nk; j+=blockDim.x) {
        float dp=0;
        for (int c=0; c<dv; ++c) dp=fmaf(dout[row*dv+c],v[((b*hkv+h/(hq/hkv))*nk+j)*dv+c],dp);
        dp*=multiplier(keep,row*nk+j,scale);
        ds[row*nk+j]=dp; delta+=dp*p[row*nk+j];
    }
    delta=block_sum(delta);
    for (int j=threadIdx.x; j<nk; j+=blockDim.x) ds[row*nk+j]=p[row*nk+j]*(ds[row*nk+j]-delta)*rsqrtf(float(d));
}

__global__ void derivative_q(const float* ds, const float* k, float* dq,
                             int hq, int hkv, int nq, int nk, int d) {
    int row=blockIdx.x, b=row/(hq*nq), h=(row/nq)%hq, c=threadIdx.x;
    if (c>=d) return;
    float sum=0;
    for (int j=0; j<nk; ++j) sum=fmaf(ds[row*nk+j],k[((b*hkv+h/(hq/hkv))*nk+j)*d+c],sum);
    dq[row*d+c]=sum;
}

__global__ void derivative_kv(const float* q, const float* p, const float* ds, const float* dout,
                              const unsigned char* keep, float* dk, float* dvout,
                              int hq, int hkv, int nq, int nk, int d, int dv, float scale) {
    int row=blockIdx.x, b=row/(hkv*nk), kh=(row/nk)%hkv, j=row%nk, c=threadIdx.x;
    float sk=0, sv=0;
    // Each CTA owns one KV row and gathers its GQA contributions without atomics.
    for (int h=kh*(hq/hkv); h<(kh+1)*(hq/hkv); ++h)
        for (int i=0; i<nq; ++i) {
            int qr=(b*hq+h)*nq+i, index=qr*nk+j;
            if (c<d) sk=fmaf(ds[index],q[qr*d+c],sk);
            if (c<dv) sv=fmaf(p[index]*multiplier(keep,index,scale),dout[qr*dv+c],sv);
        }
    if (c<d) dk[row*d+c]=sk;
    if (c<dv) dvout[row*dv+c]=sv;
}

extern "C" int gkl_training(const float* q, const float* k, const float* v,
                             const float* dout, const unsigned char* keep, float* p, float* ds,
                             float* out, float* dq, float* dk, float* dvout,
                             int batch, int hq, int hkv, int nq, int nk, int d, int dv,
                             int causal, int backward, float scale, cudaStream_t stream) {
    int rows=batch*hq*nq, kvrows=batch*hkv*nk;
    if (rows) probabilities<<<rows,128,0,stream>>>(q,k,p,hq,hkv,nq,nk,d,causal);
    if (cudaError_t e=cudaGetLastError(); e!=cudaSuccess) return e;
    if (!backward) {
        if (rows) output_kernel<<<rows,128,0,stream>>>(p,v,keep,out,hq,hkv,nq,nk,dv,scale);
    } else {
        if (rows) {
            derivative_scores<<<rows,128,0,stream>>>(p,v,dout,keep,ds,hq,hkv,nq,nk,d,dv,scale);
            if (cudaError_t e=cudaGetLastError(); e!=cudaSuccess) return e;
            derivative_q<<<rows,128,0,stream>>>(ds,k,dq,hq,hkv,nq,nk,d);
            if (cudaError_t e=cudaGetLastError(); e!=cudaSuccess) return e;
        }
        if (kvrows) derivative_kv<<<kvrows,128,0,stream>>>(q,p,ds,dout,keep,dk,dvout,hq,hkv,nq,nk,d,dv,scale);
    }
    return cudaGetLastError();
}
