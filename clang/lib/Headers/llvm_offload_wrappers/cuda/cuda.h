//===---- cuda.h - LLVM offload CUDA compatibility header ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef __CLANG_LLVM_OFFLOAD_CUDA_H__
#define __CLANG_LLVM_OFFLOAD_CUDA_H__

// NVCC implicitly includes cuda_runtime.h, so many existing CUDA programs
// include only cuda.h while using the runtime API. Include cuda_runtime.h here
// to support that usage with LLVM offloading.
#include <cuda_runtime.h>

#endif // __CLANG_LLVM_OFFLOAD_CUDA_H__
