#include "common/cuda_helpers.cuh"

__global__ void add_direct(const float* x, const float* z, float* y, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] + z[i];
}

__global__ void add_loop(const float* x, const float* z, float* y, int64_t n) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x)
        y[i] = x[i] + z[i];
}

extern "C" int gkl_add(const float* x, const float* z, float* y, int64_t n,
                       cudaStream_t stream, int loop) {
    if (n < 0) return cudaErrorInvalidValue;
    if (n == 0) return cudaSuccess;
    const int blocks = blocks_for(n);
    if (loop) add_loop<<<min(blocks, 1024), 256, 0, stream>>>(x, z, y, n);
    else add_direct<<<blocks, 256, 0, stream>>>(x, z, y, n);
    return cudaGetLastError();
}

#ifdef GKL_STANDALONE
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t status = (call); \
    if (status != cudaSuccess) { \
        std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(status)); \
        std::exit(1); \
    } \
} while (0)

int main(int argc, char** argv) {
    const int64_t n = argc > 1 ? std::strtoll(argv[1], nullptr, 10) : 1000;
    if (n < 1 || n > (1LL << 28)) return 3;
    const size_t bytes = n * sizeof(float);
    std::vector<float> x(n), z(n), y(n);
    for (int64_t i = 0; i < n; ++i) { x[i] = static_cast<float>(i); z[i] = 0.5f; }
    float *dx, *dz, *dy;
    CUDA_CHECK(cudaMalloc(&dx, bytes));
    CUDA_CHECK(cudaMalloc(&dz, bytes));
    CUDA_CHECK(cudaMalloc(&dy, bytes));
    CUDA_CHECK(cudaMemcpy(dx, x.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dz, z.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(static_cast<cudaError_t>(gkl_add(dx, dz, dy, n, nullptr, 0)));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(y.data(), dy, bytes, cudaMemcpyDeviceToHost));
    for (int64_t i = 0; i < n; ++i)
        if (y[i] != x[i] + z[i]) return 2;
    CUDA_CHECK(cudaFree(dx));
    CUDA_CHECK(cudaFree(dz));
    CUDA_CHECK(cudaFree(dy));
    std::printf("vector_add: %lld elements including tail passed\n", static_cast<long long>(n));
}
#endif
