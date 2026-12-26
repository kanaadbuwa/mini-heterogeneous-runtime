
#include <iostream>
#include <cuda_runtime.h>
#include <chrono>

#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t err = call;                               \
        if (err != cudaSuccess) {                             \
            std::cerr << "CUDA Error: "                       \
                      << cudaGetErrorString(err) << std::endl; \
            return 1;                                         \
        }                                                     \
    } while (0)

// GPU kernel
__global__ void vectorAdd(
    const float* A,
    const float* B,
    float* C,
    int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N)
        C[i] = A[i] + B[i];
}

// Independent CPU work
long long cpuWork()
{
    long long sum = 0;

    for (int i = 0; i < 10000000; i++)
        sum += i;

    return sum;
}

int main()
{
    const int N = 1000000;
    const size_t bytes = N * sizeof(float);

    float *h_A, *h_B, *h_C;
    float *d_A, *d_B, *d_C;

    // 1. Allocate pinned host memory
    CUDA_CHECK(cudaMallocHost(&h_A, bytes));
    CUDA_CHECK(cudaMallocHost(&h_B, bytes));
    CUDA_CHECK(cudaMallocHost(&h_C, bytes));

    // 2. Initialize input data
    for (int i = 0; i < N; i++)
    {
        h_A[i] = 10.0f;
        h_B[i] = 20.0f;
    }

    // 3. Allocate GPU memory
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));

    // 4. Create CUDA stream
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // Create CUDA events for timing
    cudaEvent_t gpuStart, gpuStop;

    CUDA_CHECK(cudaEventCreate(&gpuStart));
    CUDA_CHECK(cudaEventCreate(&gpuStop));

    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    std::cout << "Submitting GPU operations...\n";

    // 5. Queue the complete GPU pipeline asynchronously

    auto totalStart = std::chrono::high_resolution_clock::now();

    // Start timing before the first GPU operation
    CUDA_CHECK(cudaEventRecord(gpuStart, stream));

    // Host to Device transfers
    CUDA_CHECK(cudaMemcpyAsync(
        d_A, h_A, bytes,
        cudaMemcpyHostToDevice, stream));

    CUDA_CHECK(cudaMemcpyAsync(
        d_B, h_B, bytes,
        cudaMemcpyHostToDevice, stream));

    // GPU computation
    vectorAdd<<<blocks, threads, 0, stream>>>(d_A, d_B, d_C, N);

    CUDA_CHECK(cudaGetLastError());

    // Device to Host transfer
    CUDA_CHECK(cudaMemcpyAsync(
        h_C, d_C, bytes,
        cudaMemcpyDeviceToHost, stream));

    // End timing after the final transfer
    CUDA_CHECK(cudaEventRecord(gpuStop, stream));

    std::cout << "GPU operations submitted.\n";

    // 6. CPU performs independent work
    auto start = std::chrono::high_resolution_clock::now();

    long long result = cpuWork();

    auto end = std::chrono::high_resolution_clock::now();

    double cpuTime =
        std::chrono::duration<double, std::milli>(
            end - start).count();

    std::cout << "CPU work completed.\n";
    std::cout << "CPU work result: " << result << "\n";
    std::cout << "CPU work time: " << cpuTime << " ms\n";

    // 7. Wait for all operations in this stream
    CUDA_CHECK(cudaStreamSynchronize(stream));

    auto totalEnd = std::chrono::high_resolution_clock::now();

    float gpuTime = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(&gpuTime, gpuStart, gpuStop));

    double totalTime =
        std::chrono::duration<double, std::milli>(
            totalEnd - totalStart).count();

    std::cout << "GPU pipeline time: " << gpuTime << " ms\n";
    std::cout << "Combined elapsed time: " << totalTime << " ms\n";

    std::cout << "GPU execution completed.\n";

    // 8. Verify result
    std::cout << "C[10] = " << h_C[10] << "\n";

    // 9. Cleanup
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaEventDestroy(gpuStart));
    CUDA_CHECK(cudaEventDestroy(gpuStop));

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    CUDA_CHECK(cudaFreeHost(h_A));
    CUDA_CHECK(cudaFreeHost(h_B));
    CUDA_CHECK(cudaFreeHost(h_C));

    return 0;
}
