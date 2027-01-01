//===-- include/flang/Runtime/CUDA/graph.h ----------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef FORTRAN_RUNTIME_CUDA_GRAPH_H_
#define FORTRAN_RUNTIME_CUDA_GRAPH_H_

#include "common.h"
#include "flang/Runtime/entry-names.h"

#include "cuda_runtime.h"

namespace Fortran::runtime::cuda {

extern "C" {

/// Wrappers of the CUDA routines of the same name that let the runtime track
/// stream captures and the graphs they produce. Each returns the CUDA status.
int RTDECL(CUFStreamBeginCapture)(cudaStream_t, int mode);
int RTDECL(CUFStreamEndCapture)(cudaStream_t, cudaGraph_t *);
int RTDECL(CUFGraphInstantiate)(
    cudaGraphExec_t *, cudaGraph_t, unsigned long long flags);
int RTDECL(CUFGraphExecDestroy)(cudaGraphExec_t);
int RTDECL(CUFGraphDestroy)(cudaGraph_t);
}

/// Destroys \p stream and returns the CUDA status. If the stream is being
/// captured, CUDA ends the capture without a graph: the runtime stops tracking
/// it and frees the descriptors kept for it.
int CUFStreamDestroyAndEndCapture(cudaStream_t stream);

/// Releases \p ptr with \p freeFn, and returns true if that is postponed. A
/// launch captured into a graph reads its arguments each time the graph runs,
/// so during a stream capture the release waits until the captured graphs and
/// their executable graphs are destroyed. Graph clones and updates of an
/// executable graph are not tracked.
bool CUFFreeOrKeepForCapturedGraphs(void *ptr, void (*freeFn)(void *));

/// Lets the calling thread make memory management calls during a stream capture
/// that the runtime tracks: they otherwise fail and invalidate the capture. No
/// tracked capture begins during the scope.
class RelaxedStreamCaptureScope {
public:
  RelaxedStreamCaptureScope();
  ~RelaxedStreamCaptureScope();
  RelaxedStreamCaptureScope(const RelaxedStreamCaptureScope &) = delete;
  RelaxedStreamCaptureScope &operator=(
      const RelaxedStreamCaptureScope &) = delete;

private:
  cudaStreamCaptureMode mode_{cudaStreamCaptureModeRelaxed};
  bool locked_;
  bool exchanged_{false};
};

} // namespace Fortran::runtime::cuda
#endif // FORTRAN_RUNTIME_CUDA_GRAPH_H_
