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

    std::cout << "\n--- CPU MODE ---\n";

    dispatcher.vectorAdd(
        A.data(), B.data(), C.data(),
        N, ExecutionMode::CPU
    );

    std::cout << "Result: " << C[10] << "\n";

    std::cout << "\n--- GPU MODE ---\n";

    dispatcher.vectorAdd(
        A.data(), B.data(), C.data(),
        N, ExecutionMode::GPU
    );

    std::cout << "Result: " << C[10] << "\n";

    std::cout << "\n--- AUTO MODE ---\n";

    dispatcher.vectorAdd(
        A.data(), B.data(), C.data(),
        N, ExecutionMode::AUTO
    );

    std::cout << "Result: " << C[10] << "\n";

    std::cout << "\n--- AUTO MODE ---\n";
    bool success = dispatcher.vectorAdd(
    A.data(), B.data(), C.data(), N,
    ExecutionMode::AUTO
    );

    if (success)
        std::cout << "Operation successful. Result: " << C[10] << "\n";
    else
        std::cout << "Operation failed.\n";

    delete cpu;
    delete gpu;

    return 0;
}