
#include <iostream>
#include <vector>

#include "backend.h"
#include "dispatcher.h"

Backend* createCPUBackend();
Backend* createGPUBackend();

int main()
{
    const int N = 1000000;

    std::vector<float> A(N), B(N), C(N);

    for (int i = 0; i < N; i++)
    {
        A[i] = static_cast<float>(i);
        B[i] = static_cast<float>(i * 2);
    }

    Backend* cpu = createCPUBackend();
    Backend* gpu = createGPUBackend();

    RuntimeDispatcher dispatcher(*cpu, *gpu, 100000);

    // CPU execution
    std::cout << "\n--- CPU MODE ---\n";

    bool cpuSuccess = dispatcher.vectorAdd(
        A.data(), B.data(), C.data(),
        N, ExecutionMode::CPU
    );

    if (cpuSuccess)
        std::cout << "Result: " << C[10] << "\n";
    else
        std::cout << "CPU operation failed.\n";

    // GPU execution
    std::cout << "\n--- GPU MODE ---\n";

    bool gpuSuccess = dispatcher.vectorAdd(
        A.data(), B.data(), C.data(),
        N, ExecutionMode::GPU
    );

    if (gpuSuccess)
        std::cout << "Result: " << C[10] << "\n";
    else
        std::cout << "GPU operation failed.\n";

    // Automatic backend selection
    std::cout << "\n--- AUTO MODE ---\n";

    bool autoSuccess = dispatcher.vectorAdd(
        A.data(), B.data(), C.data(),
        N, ExecutionMode::AUTO
    );

    if (autoSuccess)
        std::cout << "Operation successful. Result: "
                  << C[10] << "\n";
    else
        std::cout << "Operation failed.\n";

    delete cpu;
    delete gpu;

    return 0;
}
