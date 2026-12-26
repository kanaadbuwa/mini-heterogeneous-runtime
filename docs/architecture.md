# Runtime Architecture

## 1. Overview

The Mini Heterogeneous Compute Runtime is a C++ application that provides a common interface for executing vector addition on either a CPU or an NVIDIA GPU.

The application does not directly manage hardware-specific execution. Instead, it submits operations through a runtime dispatcher, which selects an appropriate backend.

The current implementation supports three execution modes:

- **CPU:** Execute using the CPU backend.
- **GPU:** Execute using the CUDA GPU backend.
- **AUTO:** Select a backend using a fixed input-size threshold and GPU availability.

The current project is a small runtime prototype. It does not yet implement a general-purpose scheduler, task queue, compute registry, or asynchronous runtime API.

## 2. High-Level Architecture

```mermaid
flowchart TD
    A[Application / main.cpp]
    B[RuntimeDispatcher]
    C[CPUBackend]
    D[GPUBackend]
    E[MemoryManager]
    F[CUDA Runtime]
    G[NVIDIA GPU]

    A --> B
    B -->|CPU mode| C
    B -->|GPU mode| D
    B -->|AUTO mode| B
    D --> E
    E --> F
    D --> F
    F --> G
```

The dispatcher selects the backend. Each backend is responsible for executing the operation using its respective hardware.

## 3. Backend Abstraction

The `Backend` interface, declared in `include/backend.h`, defines the common operations expected from every backend.

```cpp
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
```

### Why this abstraction exists

The dispatcher should not need to know how CPU or GPU vector addition is implemented.

It only needs to know that a backend can:

- Execute vector addition.
- Identify itself.
- Report whether it is available.

This is an example of **runtime polymorphism** through a C++ abstract base class.

A new backend, such as an NPU backend, could eventually implement the same interface without requiring the dispatcher to understand its hardware-specific execution details.

That extension has not been implemented yet.

## 4. CPU Backend

**Implementation:** `src/cpu_backend.cpp`

The CPU backend performs vector addition using a sequential loop:

```cpp
for (int i = 0; i < N; i++)
{
    C[i] = A[i] + B[i];
}
```

Its responsibilities are:

- Execute the operation on the CPU.
- Report its backend name.
- Report availability.

The CPU backend currently uses ordinary host memory and does not require CUDA.

## 5. GPU Backend

**Implementation:** `cuda/gpu_backend.cu`

The GPU backend implements the same `Backend` interface but executes vector addition using a CUDA kernel.

### CUDA kernel

```cpp
__global__ void vectorAddKernel(
    const float* A,
    const float* B,
    float* C,
    int N
)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N)
        C[i] = A[i] + B[i];
}
```

Each CUDA thread calculates one output element.

The index is calculated using:

- `blockIdx.x`: Index of the current block.
- `blockDim.x`: Number of threads in each block.
- `threadIdx.x`: Thread's index inside its block.

The bounds check prevents threads whose calculated index exceeds `N` from accessing the arrays.

### Launch configuration

The current implementation uses 256 threads per block.

```cpp
int threads = 256;
int blocks = (N + threads - 1) / threads;
```

The number of blocks is chosen to provide enough threads to cover the input.

For example, with 1,000,000 elements:

- Threads per block: 256
- Blocks: 3,907
- Total launched threads: 1,000,192
- Threads that do not process an element: 192

### GPU execution lifecycle

The GPU backend follows this sequence:

1. Calculate the required device memory size.
2. Allocate memory for arrays A, B and C on the GPU.
3. Copy input arrays A and B from host memory to device memory.
4. Launch the CUDA kernel.
5. Check for kernel launch errors.
6. Synchronize the GPU execution.
7. Copy the result from device memory back to host memory.
8. Release allocated GPU memory.

The current implementation uses synchronous memory copies and `cudaDeviceSynchronize()`.

Therefore, the backend waits for the GPU operation to complete before returning success.

## 6. Memory Manager

**Implementation:**
- `include/memory_manager.h`
- `src/memory_manager.cu`

The `MemoryManager` provides a small abstraction over CUDA device memory allocation and release.

Its current interface is:

```cpp
bool allocate(void** ptr, size_t bytes);

void release(void* ptr);
```

Internally, it uses:

- `cudaMalloc()` for allocation.
- `cudaFree()` for release.

The GPU backend uses this component instead of directly performing every allocation and release itself.

### Current limitations

The MemoryManager is currently a thin wrapper around CUDA memory APIs.

It does not yet implement:

- Allocation tracking.
- Memory pooling.
- Memory reuse.
- Memory placement policies.
- Memory capacity management.
- CPU/GPU unified memory management.

These are possible future extensions, not current features.

## 7. Runtime Dispatcher

**Implementation:**
- `include/dispatcher.h`
- `src/dispatcher.cpp`

The `RuntimeDispatcher` is responsible for selecting the backend that executes an operation.

It receives references to the CPU and GPU backends and stores a GPU selection threshold.

The default threshold is 100,000 elements.

### Execution modes

| Mode | Behaviour |
|---|---|
| CPU | Always selects the CPU backend |
| GPU | Always selects the GPU backend |
| AUTO | Uses the threshold and GPU availability to select a backend |

### AUTO selection logic

The current decision process is:

```mermaid
flowchart TD
    A[Receive vectorAdd request]
    B{Is N valid and are pointers non-null?}
    C[Return failure]
    D{Execution mode}
    E[Select CPU]
    F{N <= GPU threshold?}
    G[Check GPU availability]
    H[Select GPU]
    I[Select CPU]
    J[Execute operation]
    K{Execution successful?}
    L[Return success]
    M{AUTO mode and GPU selected?}
    N[Retry on CPU]
    O[Return failure]

    A --> B
    B -->|No| C
    B -->|Yes| D
    D -->|CPU| E
    D -->|GPU| H
    D -->|AUTO| F
    F -->|Yes| E
    F -->|No| G
    G -->|Available| H
    G -->|Unavailable| I
    E --> J
    H --> J
    I --> J
    J --> K
    K -->|Yes| L
    K -->|No| M
    M -->|Yes| N
    M -->|No| O
```

### Important distinction: threshold versus optimization

The threshold is currently a manually supplied value.

It is not calculated from benchmark results, measured execution times, or a performance model.

The AUTO mode is therefore a basic selection policy, not an intelligent performance optimizer.

## 8. Error Handling and Fallback

The dispatcher validates:

- Input size must be greater than zero.
- Input and output pointers must not be null.
- Execution mode must be valid.

If GPU execution fails in AUTO mode, the dispatcher retries the operation using the CPU backend.

This fallback is reasonable for the current vector addition operation because the CPU recomputes the entire output array.

However, retrying is not automatically safe for every future operation. Operations with partial side effects or non-repeatable behaviour may require additional recovery logic.

The current pointer validation also cannot verify whether the supplied buffers actually contain at least `N` elements.

## 9. Asynchronous Execution Experiment

**Experiment:** `cuda/async_stream_test.cu`

A separate CUDA experiment demonstrates asynchronous submission using:

- CUDA streams.
- `cudaMemcpyAsync()`.
- Pinned host memory through `cudaMallocHost()`.
- CUDA events.
- `cudaStreamSynchronize()`.

The experiment submits GPU operations to a stream and performs CPU work before waiting for GPU completion.

This demonstrates the possibility of overlapping host-side work with GPU execution.

**Important:** This experiment is separate from `RuntimeDispatcher`.

The current GPU backend does not expose an asynchronous execution interface. It still uses synchronous copies and device synchronization.

The experiment also does not establish that actual hardware overlap or a performance improvement occurs in every run.

## 10. Current Architecture Boundaries

The following table separates implemented functionality from planned runtime capabilities.

| Component | Current status |
|---|---|
| CPU backend | Implemented |
| CUDA GPU backend | Implemented |
| Backend abstraction | Implemented |
| CPU/GPU/AUTO dispatch | Implemented |
| Basic GPU memory wrapper | Implemented |
| GPU failure fallback in AUTO | Implemented |
| CUDA stream experiment | Standalone experiment |
| Performance benchmark | Standalone benchmark |
| Compute registry | Not implemented |
| Task scheduler | Not implemented |
| Task queue | Not implemented |
| Asynchronous runtime API | Not implemented |
| Memory pooling | Not implemented |
| Benchmark-driven dispatch policy | Not implemented |
| NPU backend | Not implemented |

## 11. Possible Future Architecture

The project can evolve toward a more general heterogeneous execution runtime.

Potential components include:

1. **Compute Registry:** Maintain information about available compute devices and their capabilities.
2. **Runtime Dispatcher:** Select an appropriate backend for a submitted operation.
3. **Scheduler:** Manage pending tasks and execution order.
4. **Memory Manager:** Track and manage memory resources across devices.
5. **Backend Plugins:** Provide hardware-specific execution implementations.
6. **Asynchronous API:** Allow applications to submit work and retrieve completion status later.

These are architectural directions, not claims about the current implementation.

The next development steps should be based on measurable requirements and experiments rather than adding components simply because they appear in a larger runtime architecture.

---

**Current implementation summary:** The project currently provides a working CPU/GPU vector-add runtime with backend abstraction, basic memory management, threshold-based dispatch, and GPU failure fallback. CUDA asynchronous execution and benchmarking exist as separate experiments.