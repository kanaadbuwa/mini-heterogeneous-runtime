#pragma once

#include <cstddef>
#include <cuda_runtime.h>

class MemoryManager
{
public:

    bool allocate(void** ptr, size_t bytes);

    void release(void* ptr);
};