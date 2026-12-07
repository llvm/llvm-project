//===-- TaskGraphReplay.h - Replay a taskgraph on device queues -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Replaying a recorded taskgraph on a device that offers in-order queues and
// events to wait for, which is what every device offers.  The graph's region
// tree is lowered once onto lanes (TaskGraphSchedule.h), and each replay issues
// every leaf's operations, as the data plan describes them, onto its lane's
// queue.
//
//===----------------------------------------------------------------------===//

#ifndef OMPTARGET_TASKGRAPHREPLAY_H
#define OMPTARGET_TASKGRAPHREPLAY_H

#include "TaskGraphBackend.h"

#include <memory>

struct DeviceTy;

namespace llvm {
namespace omp {
namespace target {

/// Lower \p Graph, whose plan has been built, onto lanes for \p Device.  Call
/// once, when the graph is finalized.
///
/// Returns null, leaving nothing behind, for a graph that cannot be replayed
/// this way.
std::unique_ptr<TaskGraphBackendTy>
lowerTaskGraphOntoQueues(DeviceTy &Device, TaskGraphTy &Graph);

} // namespace target
} // namespace omp
} // namespace llvm

#endif // OMPTARGET_TASKGRAPHREPLAY_H
