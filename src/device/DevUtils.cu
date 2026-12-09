#include "device/DevUtils.hpp"

#include "LogCore.hpp"
#include "device/Random.hpp"

#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <cstdlib>
#include <string>

void cudaCheckLastError(const char *file, int line, bool abort)
{
    const auto code = cudaPeekAtLastError();

    if (code != cudaSuccess)
    {
        logging::write(logging::Level::Error,
            std::string("CUDA error: ") + cudaGetErrorString(code) + " at " + file + ":" + std::to_string(line));

        if (abort) exit(code);
    }
}


CudaRandom::CudaRandom(int state_count)
{
    rand_states = DeviceBuffer<curandState>::allocate(state_count);
    init();
}


void printCudaDeviceInfo() {
    int deviceCount = 0;
    cudaGetDeviceCount(&deviceCount);

    if (deviceCount == 0) {
        logging::write(logging::Level::Warn, "No CUDA devices found");
        return;
    }

    int device;
    cudaGetDevice(&device);

    cudaDeviceProp deviceProp;
    cudaGetDeviceProperties(&deviceProp, device);

    logging::write(logging::Level::Info,
        std::string("CUDA device: ") + deviceProp.name
        + ", " + std::to_string(deviceProp.multiProcessorCount) + " multiprocessors"
        + ", compute capability " + std::to_string(deviceProp.major) + "." + std::to_string(deviceProp.minor));
}

CudaMemoryUsage queryCudaMemoryUsage()
{
    CudaMemoryUsage usage{
        .free_bytes = 0,
        .total_bytes = 0,
    };

    cudaMemGetInfo(&usage.free_bytes, &usage.total_bytes);
    CUDA_ERROR_CHECK();

    return usage;
}

void createCudaContext()
{
    cudaFree(nullptr);
    CUDA_ERROR_CHECK();
}

__global__ void initRand(curandState *randStates, int elemCount, unsigned long seed) {
    int idx = KERNEL_IDX(elemCount);

    curand_init(seed, idx, 0, randStates + idx);
}

void CudaRandom::init()
{
    const int elemCount = rand_states.elementCount;

    dim3 dimBlock(128, 1);
    dim3 dimGrid;
    dimGrid.x = (elemCount + dimBlock.x - 1) / dimBlock.x;

    initRand<<<dimGrid, dimBlock>>>(rand_states.devicePtr(), elemCount, 42);
    CUDA_ERROR_CHECK();
}
