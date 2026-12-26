
#include <cuda_runtime.h>
#include "backend.h"
#include <iostream>
#include "memory_manager.h"

#define CUDA_CHECK(call)                                      \
    do {                                                      \
        err = call;                                           \
        if (err != cudaSuccess) {                             \
            std::cerr << "CUDA Error: "                       \
                      << cudaGetErrorString(err) << std::endl; \
            goto cleanup;                                     \
        }                                                     \
    } while (0)

__global__ void vectorAddKernel(
    const float* A,
    const float* B,
    float* C,
    int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N)
    {
        C[i] = A[i] + B[i];
    }
}

class GPUBackend : public Backend
{
public:

    bool vectorAdd(
        const float* A,
        const float* B,
        float* C,
        int N
    ) override
    {
        cudaError_t err = cudaSuccess;

        float* d_A = nullptr;
        float* d_B = nullptr;
        float* d_C = nullptr;

        bool success = false;

        if (N <= 0 || A == nullptr || B == nullptr || C == nullptr)
        {
            std::cerr << "Invalid vector input.\n";
            return false;
        }

        size_t bytes = static_cast<size_t>(N) * sizeof(float);

        int threads = 256;
        int blocks = (N + threads - 1) / threads;

        if (!memoryManager.allocate((void**)&d_A, bytes))
            goto cleanup;

        if (!memoryManager.allocate((void**)&d_B, bytes))
            goto cleanup;

        if (!memoryManager.allocate((void**)&d_C, bytes))
            goto cleanup;

        CUDA_CHECK(cudaMemcpy(
            d_A, A, bytes, cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMemcpy(
            d_B, B, bytes, cudaMemcpyHostToDevice));

        vectorAddKernel<<<blocks, threads>>>(d_A, d_B, d_C, N);

        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(
            C, d_C, bytes, cudaMemcpyDeviceToHost));

        success = true;

    cleanup:

        memoryManager.release(d_A);
        memoryManager.release(d_B);
        memoryManager.release(d_C);

        return success;
    }
    

    const char* name() const override
    {
        return "GPU";
    }

    bool isAvailable() const override
    {
        int deviceCount = 0;

        cudaError_t error = cudaGetDeviceCount(&deviceCount);

        return error == cudaSuccess && deviceCount > 0;
    }

private:
    MemoryManager memoryManager;

};

Backend* createGPUBackend()
{
    return new GPUBackend();
}
