#include "device/DeviceMemory.hpp"

#include "LogCore.hpp"
#include "device/DevUtils.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

DeviceMemoryManager::DeviceMemoryManager()
    : m_devicePtr{nullptr}
{}

DeviceMemoryManager::DeviceMemoryManager(DeviceMemoryManager &&other)
    : m_devicePtr{other.m_devicePtr}
{
    other.m_devicePtr = nullptr;
}

DeviceMemoryManager &DeviceMemoryManager::operator=(DeviceMemoryManager &&other)
{
    free();

    m_devicePtr = other.m_devicePtr;
    other.m_devicePtr = nullptr;

    return *this;
}

DeviceMemoryManager::~DeviceMemoryManager()
{
    free();
}

void DeviceMemoryManager::allocate(size_t bytes)
{
    free();

    const auto status = cudaMalloc(&m_devicePtr, bytes);

    if (status != cudaSuccess)
    {
        logging::write(logging::Level::Error,
            "Failed to allocate " + std::to_string(bytes) + " bytes of device memory: " + cudaGetErrorString(status));
    }
    else if (logging::enabled(logging::Level::Trace))
    {
        logging::write(logging::Level::Trace, "Allocated " + std::to_string(bytes) + " bytes of device memory");
    }

    CUDA_ERROR_CHECK();
}

void DeviceMemoryManager::free()
{
    if (m_devicePtr) {
        cudaFree(m_devicePtr);
        m_devicePtr = nullptr;
    }
}

void DeviceMemoryManager::copyFromHost(const void *src, size_t bytes)
{
    if (bytes == 0) return;

    if (empty()) {
        throw std::runtime_error("Copying into an unallocated device buffer.");
    }

    cudaMemcpy(m_devicePtr, src, bytes, cudaMemcpyHostToDevice);
    CUDA_ERROR_CHECK();
}

void DeviceMemoryManager::copyToHost(void *dst, size_t bytes) const
{
    if (m_devicePtr == nullptr) return;

    cudaMemcpy(dst, m_devicePtr, bytes, cudaMemcpyDeviceToHost);
    CUDA_ERROR_CHECK();
}

bool DeviceMemoryManager::empty() const
{
    return m_devicePtr == nullptr;
}
