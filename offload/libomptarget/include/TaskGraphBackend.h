//===-- TaskGraphBackend.h - A way to replay a taskgraph --------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A recorded taskgraph is replayed on a device from a lowering of its region
// tree and data plan.  The lowering is done once, when the graph is finalized,
// and is what the graph's Backend then holds.  Everything past that point
// reaches the lowering through the interface here, so that how a graph is
// lowered (TaskGraphReplay.h lowers it onto the device's in-order queues) is
// not something the rest of the library knows.
//
//===----------------------------------------------------------------------===//

#ifndef OMPTARGET_TASKGRAPHBACKEND_H
#define OMPTARGET_TASKGRAPHBACKEND_H

#include "TaskGraph.h"

struct DeviceTy;

namespace llvm {
namespace omp {
namespace target {

/// One graph, lowered for one device.
class TaskGraphBackendTy {
public:
  virtual ~TaskGraphBackendTy() = default;

  /// Get ready to replay \p Graph, whose ranges have been resolved for the
  /// replay.
  ///
  /// Nothing has been issued when this returns, so a false return declines the
  /// replay to the host, and holds nothing.  Otherwise it must be followed by
  /// replay.
  virtual bool prepare(DeviceTy &Device, TaskGraphTy &Graph) = 0;

  /// Issue \p Graph and wait for all of it to complete.  Part of the graph may
  /// have run by the time this fails, so a failure cannot fall back to the
  /// host.  Releases what prepare took either way, and nothing it issued is
  /// still running when it returns.
  virtual bool replay(DeviceTy &Device, TaskGraphTy &Graph) = 0;
};

} // namespace target
} // namespace omp
} // namespace llvm

#endif // OMPTARGET_TASKGRAPHBACKEND_H
