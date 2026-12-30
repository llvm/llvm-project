// Minimal runtime API declarations for the LLVM offload cuda.h wrapper test.
#pragma once

enum cudaError_t { cudaSuccess };

__host__ cudaError_t cudaMalloc(void **ptr, __SIZE_TYPE__ size);
__host__ cudaError_t cudaFree(void *ptr);
__host__ cudaError_t cudaDeviceSynchronize();
