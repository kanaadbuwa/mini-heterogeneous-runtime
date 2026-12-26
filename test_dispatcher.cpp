
#include <iostream>
#include "backend.h"
#include "dispatcher.h"

Backend* createCPUBackend();
Backend* createGPUBackend();

int main()
{
    Backend* cpu = createCPUBackend();
    Backend* gpu = createGPUBackend();

    RuntimeDispatcher dispatcher(*cpu, *gpu, 100000);

    float A[3] = {1, 2, 3};
    float B[3] = {4, 5, 6};
    float C[3] = {};

    std::cout << "\n--- VALID INPUT ---\n";
    std::cout << dispatcher.vectorAdd(
        A, B, C, 3, ExecutionMode::CPU
    ) << "\n";

    std::cout << "\n--- INVALID SIZE ---\n";
    std::cout << dispatcher.vectorAdd(
        A, B, C, 0, ExecutionMode::CPU
    ) << "\n";

    std::cout << "\n--- NULL INPUT ---\n";
    std::cout << dispatcher.vectorAdd(
        nullptr, B, C, 3, ExecutionMode::CPU
    ) << "\n";

    delete cpu;
    delete gpu;

    return 0;
}
