
#include <iostream>
#include "dispatcher.h"

RuntimeDispatcher::RuntimeDispatcher(
    Backend& cpu,
    Backend& gpu,
    int threshold
)
    : cpuBackend(cpu),
      gpuBackend(gpu),
      gpuThreshold(threshold)
{
}

bool RuntimeDispatcher::vectorAdd(
    const float* A,
    const float* B,
    float* C,
    int N,
    ExecutionMode mode
)
{
    Backend* selectedBackend = nullptr;

    switch (mode)
    {
        case ExecutionMode::CPU:
            selectedBackend = &cpuBackend;
            break;

        case ExecutionMode::GPU:
            selectedBackend = &gpuBackend;
            break;

        case ExecutionMode::AUTO:

            if (N <= gpuThreshold)
            {
                selectedBackend = &cpuBackend;
            }
            else if (gpuBackend.isAvailable())
            {
                selectedBackend = &gpuBackend;
            }
            else
            {
                std::cout << "GPU unavailable. Falling back to CPU.\n";
                selectedBackend = &cpuBackend;
            }
            break;

        default:
            std::cerr << "Invalid execution mode\n";
            return false;
    }

    std::cout << "Dispatching to: "
              << selectedBackend->name() << std::endl;

    bool success = selectedBackend->vectorAdd(A, B, C, N);

    if (success)
    {
        return true;
    }

    std::cerr << selectedBackend->name()
              << " execution failed.\n";

    // Retry on CPU only for AUTO mode.
    if (mode == ExecutionMode::AUTO &&
        selectedBackend != &cpuBackend)
    {
        std::cout << "Retrying operation on CPU...\n";

        return cpuBackend.vectorAdd(A, B, C, N);
    }

    return false;
}
