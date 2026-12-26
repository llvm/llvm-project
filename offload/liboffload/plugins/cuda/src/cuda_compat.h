//===----RTLs/cuda/src/cuda_compat.h - cuda compatibility header -- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Compatibility header for cuda.h which ensures compatibility of cuda plugin
// for different major releases of cuda. `CUDA_VERSION` is only defined
// in original cuda.h.
//
//===----------------------------------------------------------------------===//

#include "llvm/Support/ErrorHandling.h"

// cuMemPrefetchAsync is by default replaced by cuMemPrefetchAsync_v2
// in CUDA >= 13
#if defined(CUDA_VERSION) && CUDA_VERSION >= 13000
#undef cuMemPrefetchAsync

extern "C" CUresult CUDAAPI cuMemPrefetchAsync(CUdeviceptr DevPtr, size_t Count,
                                               CUdevice DstDevice,
                                               CUstream Stream);
#endif

// Define cuMemPrefetchBatchAsync stub for CUDA < 13
#if defined(CUDA_VERSION) && CUDA_VERSION < 13000
extern "C" CUresult CUDAAPI inline cuMemPrefetchBatchAsync(
    CUdeviceptr *dptrs, size_t *sizes, size_t count,
    CUmemLocation *prefetchLocs, size_t *prefetchLocIdxs,
    size_t numPrefetchLocs, unsigned long long flags, CUstream hStream) {
  // This function should not be called
  llvm_unreachable("Call to `cuMemPrefetchBatchAsync` must be guarded with "
                   "CUDA version check!");
  return CUDA_ERROR_NOT_SUPPORTED;
}
#endif
