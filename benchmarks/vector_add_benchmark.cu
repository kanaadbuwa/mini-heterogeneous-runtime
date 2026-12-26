
#include <iostream>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>
#include <iomanip>

#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t err = call;                               \
        if (err != cudaSuccess) {                             \
            std::cerr << "CUDA Error: "                       \
                      << cudaGetErrorString(err) << std::endl;\
            return 1;                                         \
        }                                                     \
    } while (0)

// GPU computation
__global__ void vectorAddGPU(
    const float* A,
    const float* B,
    float* C,
    int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N)
        C[i] = A[i] + B[i];
}

// CPU computation
void vectorAddCPU(
    const float* A,
    const float* B,
    float* C,
    int N)
{
    for (int i = 0; i < N; i++)
        C[i] = A[i] + B[i];
}

int main()
{
    const int sizes[] = {1000, 10000, 100000, 1000000};
    const int iterations = 5;
    const int threads = 256;

    std::cout << std::fixed << std::setprecision(4);

    std::cout << "\nVector Addition Benchmark\n";
    std::cout << "-------------------------------------------------------------\n";
    std::cout << "Elements\tCPU(ms)\tGPU Kernel(ms)\tGPU Total(ms)\n";
    std::cout << "-------------------------------------------------------------\n";

    for (int N : sizes)
    {
        size_t bytes = N * sizeof(float);

        std::vector<float> A(N), B(N), C_CPU(N), C_GPU(N);

        for (int i = 0; i < N; i++)
        {
            A[i] = static_cast<float>(i);
            B[i] = static_cast<float>(i * 2);
        }

        // CPU benchmark
        auto cpuStart = std::chrono::high_resolution_clock::now();

        for (int j = 0; j < iterations; j++)
            vectorAddCPU(A.data(), B.data(), C_CPU.data(), N);

        auto cpuEnd = std::chrono::high_resolution_clock::now();

        double cpuTime =
            std::chrono::duration<double, std::milli>(
                cpuEnd - cpuStart).count() / iterations;

        // Allocate GPU memory
        float *d_A, *d_B, *d_C;

        CUDA_CHECK(cudaMalloc(&d_A, bytes));
        CUDA_CHECK(cudaMalloc(&d_B, bytes));
        CUDA_CHECK(cudaMalloc(&d_C, bytes));

        int blocks = (N + threads - 1) / threads;

        // Warm-up GPU
        CUDA_CHECK(cudaMemcpy(d_A, A.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, B.data(), bytes, cudaMemcpyHostToDevice));

        vectorAddGPU<<<blocks, threads>>>(d_A, d_B, d_C, N);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        double kernelTime = 0;
        double totalTime = 0;

        for (int j = 0; j < iterations; j++)
        {
            auto totalStart = std::chrono::high_resolution_clock::now();

            CUDA_CHECK(cudaMemcpy(d_A, A.data(), bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_B, B.data(), bytes, cudaMemcpyHostToDevice));

            CUDA_CHECK(cudaEventRecord(start));

            vectorAddGPU<<<blocks, threads>>>(d_A, d_B, d_C, N);

            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));

            float elapsed = 0;
            CUDA_CHECK(cudaEventElapsedTime(&elapsed, start, stop));
            kernelTime += elapsed;

            CUDA_CHECK(cudaMemcpy(C_GPU.data(), d_C, bytes, cudaMemcpyDeviceToHost));

            auto totalEnd = std::chrono::high_resolution_clock::now();

            totalTime += std::chrono::duration<double, std::milli>(
                totalEnd - totalStart).count();
        }

        kernelTime /= iterations;
        totalTime /= iterations;

        // Verify correctness
        bool correct = true;

        for (int i = 0; i < N; i++)
        {
            if (C_CPU[i] != C_GPU[i])
            {
                correct = false;
                break;
            }
        }

        std::cout << N << "\t\t"
                  << cpuTime << "\t"
                  << kernelTime << "\t\t"
                  << totalTime << "\t"
                  << (correct ? "PASS" : "FAIL")
                  << std::endl;

        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));

        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));
    }

    return 0;
}
