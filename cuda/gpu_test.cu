
#include <iostream>
#include <cuda_runtime.h>

__global__ void helloGPU()
{
    printf("Hello from GPU! Thread ID: %d\n",
           threadIdx.x);
}

int main()
{
    helloGPU<<<1, 5>>>();

    cudaDeviceSynchronize();

    return 0;
}
