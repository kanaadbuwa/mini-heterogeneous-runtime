#include "memory_manager.h"
#include <iostream>

bool MemoryManager::allocate(void** ptr, size_t bytes)
{
    if (ptr == nullptr)
    {
        std::cerr << "Allocation failed: Null output pointer.\n";
        return false;
    }

    *ptr = nullptr;

    if (bytes == 0)
    {
        std::cerr << "Allocation failed: Size must be greater than zero.\n";
        return false;
    }

    cudaError_t error = cudaMalloc(ptr, bytes);

    if (error != cudaSuccess)
    {
        std::cerr << "Memory allocation failed: "
                  << cudaGetErrorString(error)
                  << std::endl;

        return false;
    }

    std::cout << "Allocated "
              << bytes << " bytes on GPU."
              << std::endl;

    return true;
}

bool MemoryManager::release(void* ptr)
{
    // Releasing a null pointer requires no action.
    if (ptr == nullptr)
        return true;

    cudaError_t error = cudaFree(ptr);

    if (error != cudaSuccess)
    {
        std::cerr << "GPU memory release failed: "
                  << cudaGetErrorString(error)
                  << std::endl;

        return false;
    }

    std::cout << "GPU memory released."
              << std::endl;

    return true;
}