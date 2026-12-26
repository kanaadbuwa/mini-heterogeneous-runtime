
#pragma once

class Backend
{
public:
    virtual bool vectorAdd(
        const float* A,
        const float* B,
        float* C,
        int N
    ) = 0;

    virtual const char* name() const = 0;

    virtual bool isAvailable() const = 0;

    virtual ~Backend() = default;
};
