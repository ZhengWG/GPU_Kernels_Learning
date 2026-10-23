#include "common/cuda_helpers.cuh"

// One descriptor: A, B, C pointers, M, N, K, inclusive tile end.
__global__ void grouped_kernel(const long long* problems, int groups, int tasks,
                               int splits, bool swizzle, bool persistent) {
    __shared__ float a[16][16], b[16][16];
    const int tx=threadIdx.x, ty=threadIdx.y, part=blockIdx.y;
    for (int task=blockIdx.x; task<tasks; task+=persistent ? gridDim.x : tasks) {
        int g=0;
        while (g+1<groups && task>=problems[g*7+6]) ++g;
        const long long* p=problems+g*7;
        const float* ap=reinterpret_cast<const float*>(p[0]);
        const float* bp=reinterpret_cast<const float*>(p[1]);
        float* cp=reinterpret_cast<float*>(p[2]);
        const int m=p[3], n=p[4], k=p[5], mt=(m+15)/16, nt=(n+15)/16;
        const int local=task-(g ? problems[(g-1)*7+6] : 0);
        int tm=local/nt, tn=local%nt;
        if (swizzle) {
            const int group=local/(8*nt), first=group*8, count=min(8,mt-first);
            tm=first+(local%(8*nt))%count;
            tn=(local%(8*nt))/count;
        }
        const int row=tm*16+ty, col=tn*16+tx;
        const int begin=int((static_cast<long long>(k)*part)/splits);
        const int end=int((static_cast<long long>(k)*(part+1))/splits);
        float sum=0;
        for (int start=begin; start<end; start+=16) {
            a[ty][tx]=row<m && start+tx<end ? ap[row*k+start+tx] : 0.f;
            b[ty][tx]=start+ty<end && col<n ? bp[(start+ty)*n+col] : 0.f;
            __syncthreads();
            #pragma unroll
            for (int z=0; z<16; ++z) sum=fmaf(a[ty][z],b[z][tx],sum);
            __syncthreads();
        }
        if (row<m && col<n) cp[part*m*n+row*n+col]=sum;
        // All threads must finish a task before any reuses the shared tiles.
        __syncthreads();
    }
}

__global__ void reduce_kernel(const float* scratch, float* out, int elements, int splits) {
    int index=blockIdx.x*blockDim.x+threadIdx.x;
    if (index>=elements) return;
    float sum=0;
    for (int s=0; s<splits; ++s) sum+=scratch[s*elements+index];
    out[index]=sum;
}

extern "C" int gkl_grouped(const long long* problems, int groups, int tasks, int ctas,
                            int swizzle, cudaStream_t stream) {
    if (!tasks) return cudaSuccess;
    grouped_kernel<<<min(tasks,ctas ? ctas : tasks),dim3(16,16),0,stream>>>(problems,groups,tasks,1,swizzle,ctas!=0);
    return cudaGetLastError();
}

extern "C" int gkl_splitk(const long long* problems, float* scratch, float* out,
                          int tasks, int elements, int splits, cudaStream_t stream) {
    if (!tasks) return cudaSuccess;
    grouped_kernel<<<dim3(tasks,splits),dim3(16,16),0,stream>>>(problems,1,tasks,splits,false,false);
    if (cudaError_t e=cudaGetLastError();e!=cudaSuccess) return e;
    reduce_kernel<<<(elements+255)/256,256,0,stream>>>(scratch,out,elements,splits);
    return cudaGetLastError();
}
