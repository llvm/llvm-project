// CUDA on AMDGPU.
// RUN: %clang_cc1 -internal-isystem %S/../../lib/Headers/llvm_offload_wrappers/cuda \
// RUN:   -internal-isystem %S/../../lib/Headers/llvm_offload_wrappers/gpu \
// RUN:   -internal-isystem %S/Inputs/llvm-offload-cuda \
// RUN:   -internal-isystem %S/../../lib/Headers \
// RUN:   -internal-isystem %S/Inputs/include \
// RUN:   -triple amdgpu9.0a-amd-amdhsa -aux-triple x86_64-unknown-unknown \
// RUN:   -x cuda -fcuda-is-device -fsyntax-only -verify %s
// RUN: %clang_cc1 -internal-isystem %S/../../lib/Headers/llvm_offload_wrappers/cuda \
// RUN:   -internal-isystem %S/../../lib/Headers/llvm_offload_wrappers/gpu \
// RUN:   -internal-isystem %S/Inputs/llvm-offload-cuda \
// RUN:   -internal-isystem %S/../../lib/Headers \
// RUN:   -internal-isystem %S/Inputs/include \
// RUN:   -triple amdgpu9.0a-amd-amdhsa -aux-triple x86_64-unknown-unknown \
// RUN:   -x cuda -fcuda-is-device -DQUOTED_INCLUDE -fsyntax-only -verify %s

// CUDA on NVPTX.
// RUN: %clang_cc1 -internal-isystem %S/../../lib/Headers/llvm_offload_wrappers/cuda \
// RUN:   -internal-isystem %S/../../lib/Headers/llvm_offload_wrappers/gpu \
// RUN:   -internal-isystem %S/Inputs/llvm-offload-cuda \
// RUN:   -internal-isystem %S/../../lib/Headers \
// RUN:   -internal-isystem %S/Inputs/include \
// RUN:   -triple nvptx64-nvidia-cuda -aux-triple x86_64-unknown-unknown \
// RUN:   -x cuda -fcuda-is-device -target-cpu sm_70 -fsyntax-only -verify %s
// RUN: %clang_cc1 -internal-isystem %S/../../lib/Headers/llvm_offload_wrappers/cuda \
// RUN:   -internal-isystem %S/../../lib/Headers/llvm_offload_wrappers/gpu \
// RUN:   -internal-isystem %S/Inputs/llvm-offload-cuda \
// RUN:   -internal-isystem %S/../../lib/Headers \
// RUN:   -internal-isystem %S/Inputs/include \
// RUN:   -triple nvptx64-nvidia-cuda -aux-triple x86_64-unknown-unknown \
// RUN:   -x cuda -fcuda-is-device -target-cpu sm_70 -DQUOTED_INCLUDE -fsyntax-only -verify %s

// CUDA host compilation.
// RUN: %clang_cc1 -internal-isystem %S/../../lib/Headers/llvm_offload_wrappers/cuda \
// RUN:   -internal-isystem %S/../../lib/Headers/llvm_offload_wrappers/gpu \
// RUN:   -internal-isystem %S/Inputs/llvm-offload-cuda \
// RUN:   -internal-isystem %S/../../lib/Headers \
// RUN:   -internal-isystem %S/Inputs/include \
// RUN:   -triple x86_64-unknown-unknown -aux-triple nvptx64-nvidia-cuda \
// RUN:   -aux-target-cpu sm_70 -x cuda -fsyntax-only -verify %s
// RUN: %clang_cc1 -internal-isystem %S/../../lib/Headers/llvm_offload_wrappers/cuda \
// RUN:   -internal-isystem %S/../../lib/Headers/llvm_offload_wrappers/gpu \
// RUN:   -internal-isystem %S/Inputs/llvm-offload-cuda \
// RUN:   -internal-isystem %S/../../lib/Headers \
// RUN:   -internal-isystem %S/Inputs/include \
// RUN:   -triple x86_64-unknown-unknown -aux-triple nvptx64-nvidia-cuda \
// RUN:   -aux-target-cpu sm_70 -x cuda -DQUOTED_INCLUDE -fsyntax-only -verify %s

// expected-no-diagnostics

// Do not force-include cuda_runtime.h: cuda.h must provide the runtime API and
// the shared device declarations on its own. Repeated inclusion must be safe.
#ifdef QUOTED_INCLUDE
#include "cuda.h"
#include "cuda.h"
#else
#include <cuda.h>
#include <cuda.h>
#endif

cudaError_t test_runtime(void **p) {
  cudaMalloc(p, sizeof(unsigned));
  cudaDeviceSynchronize();
  return cudaFree(*p);
}

__global__ void test_kernel(unsigned *values) {
  unsigned i = threadIdx.x;
  values[i] = __popc(values[i]);
}
