#include <cuda_runtime.h>
#include <cstdio>

int main() {
    cudaDeviceProp p{};
    int device, driver, runtime;
    if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&p, device) != cudaSuccess ||
        cudaDriverGetVersion(&driver) != cudaSuccess || cudaRuntimeGetVersion(&runtime) != cudaSuccess)
        return 1;
    std::printf("{\"name\":\"%s\",\"compute_capability\":\"%d.%d\","
                "\"sm_count\":%d,\"global_bytes\":%zu,\"warp_size\":%d,"
                "\"max_threads_per_block\":%d,\"max_threads_per_sm\":%d,"
                "\"registers_per_block\":%d,\"registers_per_sm\":%d,"
                "\"shared_bytes_per_block\":%zu,\"shared_bytes_per_block_optin\":%zu,"
                "\"shared_bytes_per_sm\":%zu,\"l2_bytes\":%d,"
                "\"driver_api\":%d,\"runtime_api\":%d}\n",
                p.name, p.major, p.minor, p.multiProcessorCount, p.totalGlobalMem, p.warpSize,
                p.maxThreadsPerBlock, p.maxThreadsPerMultiProcessor, p.regsPerBlock,
                p.regsPerMultiprocessor, p.sharedMemPerBlock, p.sharedMemPerBlockOptin,
                p.sharedMemPerMultiprocessor, p.l2CacheSize, driver, runtime);
}
