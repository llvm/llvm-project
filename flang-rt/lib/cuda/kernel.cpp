//===-- lib/cuda/kernel.cpp -------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "flang/Runtime/CUDA/kernel.h"
#include "flang-rt/runtime/descriptor.h"
#include "flang-rt/runtime/environment.h"
#include "flang-rt/runtime/terminator.h"
#include "flang/Runtime/CUDA/common.h"

#include "cuda_runtime.h"

#include <atomic>
#include <cstdlib>

// Bits of NVCOMPILER_ACC_SYNCHRONOUS that make a kernel launch wait for the
// kernel to complete. Bit 1 is for OpenACC and is not used here. The variable
// is described in the CUDA Fortran Programming Guide:
// https://docs.nvidia.com/hpc-sdk/compilers/cuda-fortran-prog-guide/index.html#managed-and-unified-memory-options-and-interoperability
enum SynchronousBits { AfterCUFKernel = 2, AfterKernelCall = 4 };
static constexpr long allSynchronousBits{1 | AfterCUFKernel | AfterKernelCall};

// The variable is read on the first launch rather than at program start, so
// that it also applies when the main program is not Fortran.
static int GetSynchronousBits() {
  static std::atomic<int> synchronousBits{-1};
  int bits{synchronousBits.load()};
  if (bits < 0) {
    bits = 0;
    if (auto *x{std::getenv("NVCOMPILER_ACC_SYNCHRONOUS")}) {
      char *end;
      auto n{std::strtol(x, &end, 10)};
      if (n < 0 || n > allSynchronousBits || *end != '\0') {
        Fortran::runtime::Terminator terminator{__FILE__, __LINE__};
        terminator.Crash(
            "NVCOMPILER_ACC_SYNCHRONOUS=%s is invalid; expected 0 to %ld", x,
            allSynchronousBits);
      }
      bits = n;
    }
    synchronousBits.store(bits);
  }
  return bits;
}

// Wait for the kernel launched on the stream to complete when the user asked
// for it with the given bit of NVCOMPILER_ACC_SYNCHRONOUS. A failed wait is
// always fatal after a CUF kernel. After a kernel call it is fatal only when
// error checking is enabled, like a failed launch.
static void SynchronizeOnRequest(cudaStream_t stream, int bit) {
  if ((GetSynchronousBits() & bit) == 0) {
    return;
  }
  cudaError_t err = cudaStreamSynchronize(stream);
  if (err != cudaSuccess &&
      (bit == AfterCUFKernel ||
          Fortran::runtime::executionEnvironment.cudaCheckError)) {
    Fortran::runtime::Terminator terminator{__FILE__, __LINE__};
    terminator.Crash(
        "cudaStreamSynchronize failed with error %s", cudaGetErrorName(err));
  }
}

extern "C" {

void RTDEF(CUFLaunchKernel)(const void *kernel, intptr_t gridX, intptr_t gridY,
    intptr_t gridZ, intptr_t blockX, intptr_t blockY, intptr_t blockZ,
    int64_t *stream, int32_t smem, void **params, void **extra,
    int32_t isCUFKernel) {
  dim3 gridDim;
  gridDim.x = gridX;
  gridDim.y = gridY;
  gridDim.z = gridZ;
  dim3 blockDim;
  blockDim.x = blockX;
  blockDim.y = blockY;
  blockDim.z = blockZ;
  unsigned nbNegGridDim{0};
  if (gridX < 0) {
    ++nbNegGridDim;
  }
  if (gridY < 0) {
    ++nbNegGridDim;
  }
  if (gridZ < 0) {
    ++nbNegGridDim;
  }
  if (nbNegGridDim == 1) {
    int maxBlocks, nbBlocks, dev, multiProcCount;
    cudaError_t err1, err2;
    nbBlocks = blockDim.x * blockDim.y * blockDim.z;
    cudaGetDevice(&dev);
    err1 = cudaDeviceGetAttribute(
        &multiProcCount, cudaDevAttrMultiProcessorCount, dev);
    err2 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &maxBlocks, kernel, nbBlocks, smem);
    if (err1 == cudaSuccess && err2 == cudaSuccess) {
      maxBlocks = multiProcCount * maxBlocks;
    }
    if (maxBlocks > 0) {
      if (gridX > 0) {
        maxBlocks = maxBlocks / gridDim.x;
      }
      if (gridY > 0) {
        maxBlocks = maxBlocks / gridDim.y;
      }
      if (gridZ > 0) {
        maxBlocks = maxBlocks / gridDim.z;
      }
      if (maxBlocks < 1) {
        maxBlocks = 1;
      }
      if (gridX < 0) {
        gridDim.x = maxBlocks;
      }
      if (gridY < 0) {
        gridDim.y = maxBlocks;
      }
      if (gridZ < 0) {
        gridDim.z = maxBlocks;
      }
    }
  } else if (nbNegGridDim > 1) {
    Fortran::runtime::Terminator terminator{__FILE__, __LINE__};
    terminator.Crash("Too many invalid grid dimensions");
  }
  cudaStream_t defaultStream = 0;
  cudaStream_t launchStream =
      stream != nullptr ? (cudaStream_t)(*stream) : defaultStream;
  cudaError_t err =
      cudaLaunchKernel(kernel, gridDim, blockDim, params, smem, launchStream);
  if (Fortran::runtime::executionEnvironment.cudaCheckError &&
      err != cudaSuccess) {
    Fortran::runtime::Terminator terminator{__FILE__, __LINE__};
    terminator.Crash(
        "cudaLaunchKernel failed with error %s", cudaGetErrorName(err));
  }
  if (err == cudaSuccess) {
    SynchronizeOnRequest(
        launchStream, isCUFKernel ? AfterCUFKernel : AfterKernelCall);
  }
}

void RTDEF(CUFLaunchClusterKernel)(const void *kernel, intptr_t clusterX,
    intptr_t clusterY, intptr_t clusterZ, intptr_t gridX, intptr_t gridY,
    intptr_t gridZ, intptr_t blockX, intptr_t blockY, intptr_t blockZ,
    int64_t *stream, int32_t smem, void **params, void **extra) {
  cudaLaunchConfig_t config;
  config.gridDim.x = gridX;
  config.gridDim.y = gridY;
  config.gridDim.z = gridZ;
  config.blockDim.x = blockX;
  config.blockDim.y = blockY;
  config.blockDim.z = blockZ;
  unsigned nbNegGridDim{0};
  if (gridX < 0) {
    ++nbNegGridDim;
  }
  if (gridY < 0) {
    ++nbNegGridDim;
  }
  if (gridZ < 0) {
    ++nbNegGridDim;
  }
  if (nbNegGridDim == 1) {
    int maxBlocks, nbBlocks, dev, multiProcCount;
    cudaError_t err1, err2;
    nbBlocks = config.blockDim.x * config.blockDim.y * config.blockDim.z;
    cudaGetDevice(&dev);
    err1 = cudaDeviceGetAttribute(
        &multiProcCount, cudaDevAttrMultiProcessorCount, dev);
    err2 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &maxBlocks, kernel, nbBlocks, smem);
    if (err1 == cudaSuccess && err2 == cudaSuccess) {
      maxBlocks = multiProcCount * maxBlocks;
    }
    if (maxBlocks > 0) {
      if (gridX > 0) {
        maxBlocks = maxBlocks / config.gridDim.x;
      }
      if (gridY > 0) {
        maxBlocks = maxBlocks / config.gridDim.y;
      }
      if (gridZ > 0) {
        maxBlocks = maxBlocks / config.gridDim.z;
      }
      if (maxBlocks < 1) {
        maxBlocks = 1;
      }
      if (gridX < 0) {
        config.gridDim.x = maxBlocks;
      }
      if (gridY < 0) {
        config.gridDim.y = maxBlocks;
      }
      if (gridZ < 0) {
        config.gridDim.z = maxBlocks;
      }
    }
  } else if (nbNegGridDim > 1) {
    Fortran::runtime::Terminator terminator{__FILE__, __LINE__};
    terminator.Crash("Too many invalid grid dimensions");
  }
  config.dynamicSmemBytes = smem;
  if (stream != nullptr) {
    config.stream = (cudaStream_t)(*stream);
  } else {
    config.stream = 0;
  }
  cudaLaunchAttribute launchAttr[1];
  launchAttr[0].id = cudaLaunchAttributeClusterDimension;
  launchAttr[0].val.clusterDim.x = clusterX;
  launchAttr[0].val.clusterDim.y = clusterY;
  launchAttr[0].val.clusterDim.z = clusterZ;
  config.numAttrs = 1;
  config.attrs = launchAttr;
  cudaError_t err = cudaLaunchKernelExC(&config, kernel, params);
  if (Fortran::runtime::executionEnvironment.cudaCheckError &&
      err != cudaSuccess) {
    Fortran::runtime::Terminator terminator{__FILE__, __LINE__};
    terminator.Crash(
        "cudaLaunchKernelExC failed with error %s", cudaGetErrorName(err));
  }
  if (err == cudaSuccess) {
    SynchronizeOnRequest(config.stream, AfterKernelCall);
  }
}

void RTDEF(CUFLaunchCooperativeKernel)(const void *kernel, intptr_t gridX,
    intptr_t gridY, intptr_t gridZ, intptr_t blockX, intptr_t blockY,
    intptr_t blockZ, int64_t *stream, int32_t smem, void **params,
    void **extra) {
  dim3 gridDim;
  gridDim.x = gridX;
  gridDim.y = gridY;
  gridDim.z = gridZ;
  dim3 blockDim;
  blockDim.x = blockX;
  blockDim.y = blockY;
  blockDim.z = blockZ;
  unsigned nbNegGridDim{0};
  if (gridX < 0) {
    ++nbNegGridDim;
  }
  if (gridY < 0) {
    ++nbNegGridDim;
  }
  if (gridZ < 0) {
    ++nbNegGridDim;
  }
  if (nbNegGridDim == 1) {
    int maxBlocks, nbBlocks, dev, multiProcCount;
    cudaError_t err1, err2;
    nbBlocks = blockDim.x * blockDim.y * blockDim.z;
    cudaGetDevice(&dev);
    err1 = cudaDeviceGetAttribute(
        &multiProcCount, cudaDevAttrMultiProcessorCount, dev);
    err2 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &maxBlocks, kernel, nbBlocks, smem);
    if (err1 == cudaSuccess && err2 == cudaSuccess) {
      maxBlocks = multiProcCount * maxBlocks;
    }
    if (maxBlocks > 0) {
      if (gridX > 0) {
        maxBlocks = maxBlocks / gridDim.x;
      }
      if (gridY > 0) {
        maxBlocks = maxBlocks / gridDim.y;
      }
      if (gridZ > 0) {
        maxBlocks = maxBlocks / gridDim.z;
      }
      if (maxBlocks < 1) {
        maxBlocks = 1;
      }
      if (gridX < 0) {
        gridDim.x = maxBlocks;
      }
      if (gridY < 0) {
        gridDim.y = maxBlocks;
      }
      if (gridZ < 0) {
        gridDim.z = maxBlocks;
      }
    }
  } else if (nbNegGridDim > 1) {
    Fortran::runtime::Terminator terminator{__FILE__, __LINE__};
    terminator.Crash("Too many invalid grid dimensions");
  }
  cudaStream_t defaultStream = 0;
  cudaStream_t launchStream =
      stream != nullptr ? (cudaStream_t)*stream : defaultStream;
  cudaError_t err = cudaLaunchCooperativeKernel(
      kernel, gridDim, blockDim, params, smem, launchStream);
  if (Fortran::runtime::executionEnvironment.cudaCheckError &&
      err != cudaSuccess) {
    Fortran::runtime::Terminator terminator{__FILE__, __LINE__};
    terminator.Crash("cudaLaunchCooperativeKernel failed with error %s",
        cudaGetErrorName(err));
  }
  if (err == cudaSuccess) {
    SynchronizeOnRequest(launchStream, AfterKernelCall);
  }
}

} // extern "C"
