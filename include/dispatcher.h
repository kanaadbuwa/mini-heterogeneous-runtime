#pragma once

#include "backend.h"

enum class ExecutionMode
{
    CPU,
    GPU,
    AUTO
};

class RuntimeDispatcher
{
private:
    Backend& cpuBackend;
    Backend& gpuBackend;

    int gpuThreshold;

public:
    RuntimeDispatcher(
        Backend& cpu,
        Backend& gpu,
        int threshold = 100000
    );

bool vectorAdd(
    const float* A,
    const float* B,
    float* C,
    int N,
    ExecutionMode mode
    );
};