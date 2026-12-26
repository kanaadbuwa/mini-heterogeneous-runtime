
#include "backend.h"

class CPUBackend : public Backend
{
public:
    bool vectorAdd(
        const float* A,
        const float* B,
        float* C,
        int N
    ) override
    {
        for (int i = 0; i < N; i++)
        {
            C[i] = A[i] + B[i];
        }

        return true;
    }

    const char* name() const override
    {
        return "CPU";
    }

    bool isAvailable() const override
    {
        return true;
    }
};

Backend* createCPUBackend()
{
    return new CPUBackend();
}
