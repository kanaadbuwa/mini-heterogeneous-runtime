#include "memory_manager.h"
#include <iostream>

bool MemoryManager::allocate(void** ptr, size_t bytes)
{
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

void MemoryManager::release(void* ptr)
{
    if (ptr != nullptr)
    {
        cudaError_t error = cudaFree(ptr);

        if (error == cudaSuccess)
        {
            std::cout << "GPU memory released."
                      << std::endl;
        }
        else
        {
            std::cerr << "GPU memory release failed: "
                      << cudaGetErrorString(error)
                      << std::endl;
        }
    }
}