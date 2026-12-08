//===-- TaskGraphPlan.h - A taskgraph's mapped data -------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Deciding where a recorded taskgraph's mapped data lives, and keeping that
// decision current across replays.  See TaskGraphDataPlanTy in
// TaskGraph.h for the representation.
//
//===----------------------------------------------------------------------===//

#ifndef OMPTARGET_OPENMP_TASKGRAPHPLAN_H
#define OMPTARGET_OPENMP_TASKGRAPHPLAN_H

#include "TaskGraph.h"

struct DeviceTy;

namespace llvm {
namespace omp {
namespace target {

/// Build \p Graph's plan: gather every leaf's mapped host ranges into disjoint
/// ranges, place each argument in its range, and decide which maps perform the
/// implicit transfers.  Device addresses are left for the first replay to
/// resolve.  Call once, before the graph is lowered for the device.
///
/// Returns false if the graph maps something the plan cannot express.  The
/// graph has not been claimed yet, so libomp then replays it on the host.
bool buildTaskGraphPlan(DeviceTy &Device, TaskGraphTy &Graph);

/// Release everything the plan holds for \p Graph, for teardown.
void releaseTaskGraphPlan(DeviceTy &Device, TaskGraphTy &Graph);

} // namespace target
} // namespace omp
} // namespace llvm

#endif // OMPTARGET_OPENMP_TASKGRAPHPLAN_H
