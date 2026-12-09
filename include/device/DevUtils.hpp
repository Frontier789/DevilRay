#pragma once

#include <cstddef>

struct CudaMemoryUsage
{
    size_t free_bytes;
    size_t total_bytes;
};

void printCudaDeviceInfo();
CudaMemoryUsage queryCudaMemoryUsage();
void createCudaContext();

#define CUDA_ERROR_CHECK() { cudaCheckLastError(__FILE__, __LINE__, true); }
void cudaCheckLastError(const char *file, int line, bool abort=true);

#define KERNEL_IDX(limit) blockIdx.x * blockDim.x + threadIdx.x; if ((blockIdx.x * blockDim.x + threadIdx.x) >= (limit)) return;