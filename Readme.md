# Mini Heterogeneous Compute Runtime

A learning-oriented implementation of a heterogeneous compute runtime that dispatches computational workloads across CPU and NVIDIA GPU backends using C++ and CUDA.

The project explores the foundations of runtime dispatching, backend abstraction, GPU memory management, CUDA execution, performance measurement and asynchronous GPU operations.

## Overview

Modern computing systems use multiple types of processing hardware. CPUs are suited to general-purpose, low-latency workloads, while GPUs can accelerate workloads with substantial data parallelism.

A heterogeneous runtime provides an abstraction between applications and these hardware resources. It determines where an operation should execute and manages the execution path.

This project implements a basic version of that concept through a vector addition workload.

## Current Features

- **Backend abstraction:** Common interface for CPU and GPU implementations.
- **CPU backend:** Sequential vector addition using C++.
- **CUDA GPU backend:** Parallel vector addition using CUDA kernels.
- **Runtime dispatcher:** Supports CPU, GPU and automatic execution modes.
- **Automatic backend selection:** Selects CPU or GPU based on a configurable workload-size threshold.
- **GPU availability detection:** Checks whether a CUDA-capable device is available.
- **CPU fallback:** Retries failed GPU operations on CPU in AUTO mode.
- **Input validation:** Rejects invalid sizes and null pointers at the dispatcher boundary.
- **GPU memory management:** Basic allocation and release wrapper around CUDA memory APIs.
- **CUDA asynchronous execution experiment:** Demonstrates streams, pinned host memory, asynchronous memory transfers and CUDA events.
- **Performance benchmark:** Compares CPU execution time, GPU kernel time and GPU total execution time.

## Architecture

```mermaid
flowchart TD
    A[Application] --> B[Runtime Dispatcher]
    B --> C{Execution Mode}
    C -->|CPU| D[CPU Backend]
    C -->|GPU| E[GPU Backend]
    C -->|AUTO| F[Threshold and Availability Check]
    F --> D
    F --> E
    E --> G[Memory Manager]
    G --> H[CUDA Device Memory]
    E --> I[CUDA Vector Addition Kernel]
    D --> J[CPU Vector Addition]
```

The dispatcher provides a common execution entry point. The backends implement the actual computation.

See [Architecture Documentation](docs/architecture.md) for further details.

## Project Structure

```text
Mini Runtime/
│
├── include/
│   ├── backend.h
│   ├── dispatcher.h
│   ├── memory_manager.h
│   └── runtime.h
│
├── src/
│   ├── cpu_backend.cpp
│   ├── dispatcher.cpp
│   ├── main.cpp
│   └── memory_manager.cu
│
├── cuda/
│   ├── gpu_backend.cu
│   ├── gpu_test.cu
│   ├── gpu_vector_add.cu
│   └── async_stream_test.cu
│
├── benchmarks/
│   ├── benchmarks.cpp
│   └── vector_add_benchmark.cu
│
├── docs/
│   ├── architecture.md
│   ├── asynchronous_execution.md
│   ├── development_log.md
│   └── gpu_fundamentals.md
│
├── test.cpp
├── test_dispatcher.cpp
├── README.md
└── .gitignore
```

Note: `runtime.h` and `benchmarks.cpp` are currently placeholders.

## Requirements

- Windows
- NVIDIA GPU supporting CUDA
- NVIDIA GPU driver
- NVIDIA CUDA Toolkit
- C++ compiler supported by the installed CUDA Toolkit

The development environment used for this project:

| Component | Version / Hardware |
|---|---|
| Operating system | Windows 11 |
| GPU | NVIDIA GeForce GTX 1660 Ti Laptop GPU |
| CUDA Toolkit | 12.6 |
| CUDA architecture target | SM 75 |
| Compiler | Visual Studio Build Tools |

The development environment currently requires `-allow-unsupported-compiler` because the installed MSVC version is newer than the host compiler version officially supported by CUDA Toolkit 12.6. This flag bypasses NVCC's compiler-version check; it does not guarantee compatibility.

## Building the Runtime

Open a Visual Studio Native Tools Command Prompt so that the C++ compiler environment is available.

Navigate to the project directory:

```powershell
cd "path\to\Mini Runtime"
```

Compile the runtime:

```powershell
nvcc -allow-unsupported-compiler -arch=sm_75 -Iinclude `
src\main.cpp `
src\cpu_backend.cpp `
src\dispatcher.cpp `
src\memory_manager.cu `
cuda\gpu_backend.cu `
-o runtime_demo.exe
```

Execute:

```powershell
.\runtime_demo.exe
```

### Expected execution modes

The demonstration runs three modes:

| Mode | Behaviour |
|---|---|
| CPU | Executes vector addition on the CPU |
| GPU | Executes vector addition on the NVIDIA GPU |
| AUTO | Selects a backend using the configured threshold and GPU availability |

The current AUTO threshold is 100,000 elements.

The threshold is a configurable experimental parameter, not a benchmark-derived optimal crossover point.

## Running the Dispatcher Validation Test

Compile:

```powershell
nvcc -allow-unsupported-compiler -arch=sm_75 -Iinclude `
test_dispatcher.cpp `
src\cpu_backend.cpp `
src\dispatcher.cpp `
src\memory_manager.cu `
cuda\gpu_backend.cu `
-o test_dispatcher.exe
```

Execute:

```powershell
.\test_dispatcher.exe
```

The test checks:

- Valid input.
- Invalid vector size.
- Null input pointer.

It is currently a manual validation program, not a unit-testing framework.

## Running the GPU Benchmark

Compile:

```powershell
nvcc -allow-unsupported-compiler -arch=sm_75 `
benchmarks\vector_add_benchmark.cu `
-o vector_benchmark.exe
```

Execute:

```powershell
.\vector_benchmark.exe
```

The benchmark evaluates vector sizes of:

- 1,000 elements
- 10,000 elements
- 100,000 elements
- 1,000,000 elements

It reports:

- CPU execution time.
- GPU kernel execution time.
- GPU total execution time, including host-to-device and device-to-host transfers.

GPU memory allocation is outside the timed region. The benchmark uses five iterations and a GPU warm-up.

## Asynchronous CUDA Experiment

The standalone experiment in `cuda/async_stream_test.cu` explores asynchronous GPU execution.

Concepts demonstrated:

- Pinned host memory using `cudaMallocHost()`.
- GPU memory allocation using `cudaMalloc()`.
- CUDA streams using `cudaStreamCreate()`.
- Asynchronous transfers using `cudaMemcpyAsync()`.
- Kernel execution in a CUDA stream.
- CUDA events for GPU pipeline timing.
- CPU work performed while GPU operations are queued.
- Stream synchronization using `cudaStreamSynchronize()`.

Compile:

```powershell
nvcc -allow-unsupported-compiler -arch=sm_75 `
cuda\async_stream_test.cu `
-o async_stream_test.exe
```

Execute:

```powershell
.\async_stream_test.exe
```

This is a standalone CUDA experiment. Asynchronous execution has not yet been integrated into the runtime dispatcher.

## Technical Documentation

- [Architecture](docs/architecture.md)
- [GPU Fundamentals](docs/gpu_fundamentals.md)
- [Asynchronous Execution](docs/asynchronous_execution.md)
- [Development Log](docs/development_log.md)

## Current Limitations

This project is an educational runtime prototype, not a production heterogeneous computing framework.

The current implementation does not yet include:

- Asynchronous task submission through the runtime API.
- Task handles or completion futures.
- A task scheduler or execution queue.
- Compute device registry.
- Memory allocation tracking or memory pooling.
- Dynamic workload profiling.
- Benchmark-calibrated backend selection.
- GPU kernel scheduling or hardware-level scheduling control.

## Future Development

Potential next stages:

1. Integrate asynchronous execution into the Runtime Dispatcher.
2. Introduce task handles and task completion management.
3. Implement execution queues and scheduling.
4. Improve memory lifetime management for asynchronous tasks.
5. Develop a more informed backend selection strategy using benchmark data.
6. Explore multiple compute devices and extensible backend registration.

## Objective

The primary objective is to understand how heterogeneous compute runtimes abstract hardware, manage memory, dispatch workloads and coordinate execution across different processing resources.

The project is being developed incrementally, with an emphasis on understanding the underlying architecture rather than simply wrapping existing CUDA functionality.