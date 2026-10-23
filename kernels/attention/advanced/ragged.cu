#include "common/cuda_helpers.cuh"

__global__ void partial_kernel(const float* q, const float* k, const float* v,
                               const int* qo, const int* ko, const int* pages, const int* klens,
                               float* states, int batch, int hq, int hkv, int d, int dv,
                               int splits, int page_size, int max_pages, bool causal) {
    const int t=blockIdx.x/hq, h=blockIdx.x%hq, part=blockIdx.y, c=threadIdx.x;
    int b=0;
    while (b+1<batch && t>=qo[b+1]) ++b;
    const int nq=qo[b+1]-qo[b], i=t-qo[b], nk=pages ? klens[b] : ko[b+1]-ko[b];
    const int start=int((static_cast<long long>(nk)*part)/splits);
    const int end=int((static_cast<long long>(nk)*(part+1))/splits);
    float m=-CUDART_INF_F, l=0, u=0;
    for (int j=start; j<end; ++j) {
        if (causal && j>nk-nq+i) continue;
        const int pos=pages ? pages[b*max_pages+j/page_size]*page_size+j%page_size : ko[b]+j;
        const int kr=pos*hkv+h/(hq/hkv);
        float score=block_sum(c<d ? q[(t*hq+h)*d+c]*k[kr*d+c] : 0.f)*rsqrtf(float(d));
        float next=fmaxf(m,score), a=l==0 ? 0.f : expf(m-next), w=expf(score-next);
        l=a*l+w;
        if (c<dv) u=a*u+w*v[kr*dv+c];
        m=next;
    }
    const int base=((t*hq+h)*splits+part)*(dv+2);
    if (c==0) { states[base]=m; states[base+1]=l; }
    if (c<dv) states[base+2+c]=u;
}

__global__ void merge_kernel(const float* states, float* out, int dv, int splits) {
    const int row=blockIdx.x, c=threadIdx.x;
    float peak=-CUDART_INF_F;
    for (int p=0; p<splits; ++p) peak=fmaxf(peak,states[(row*splits+p)*(dv+2)]);
    float l=0, u=0;
    for (int p=0; p<splits; ++p) {
        int base=(row*splits+p)*(dv+2);
        float a=states[base+1]==0 ? 0.f : expf(states[base]-peak);
        l+=a*states[base+1];
        if (c<dv) u=fmaf(a,states[base+2+c],u);
    }
    if (c<dv) out[row*dv+c]=l==0 ? 0.f : u/l;
}

extern "C" int gkl_ragged(const float* q, const float* k, const float* v,
                           const int* qo, const int* ko, const int* pages, const int* klens,
                           float* states, float* out, int batch, int tokens, int hq, int hkv,
                           int d, int dv, int splits, int page_size, int max_pages,
                           int causal, cudaStream_t stream) {
    if (!tokens) return cudaSuccess;
    partial_kernel<<<dim3(tokens*hq,splits),128,0,stream>>>(q,k,v,qo,ko,pages,klens,states,batch,hq,hkv,d,dv,splits,page_size,max_pages,causal);
    if (cudaError_t e=cudaGetLastError(); e!=cudaSuccess) return e;
    merge_kernel<<<tokens*hq,128,0,stream>>>(states,out,dv,splits);
    return cudaGetLastError();
}
