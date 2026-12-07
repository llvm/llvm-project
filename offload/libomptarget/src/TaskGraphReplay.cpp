//===-- TaskGraphReplay.cpp - Replay a taskgraph on device queues ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A replay issues the whole graph without waiting for the device, and only
// then waits for it.  Three properties make that sound.
//
// Lanes are in-order queues, so a leaf's operations run in the order they are
// issued, after everything issued to the lane before them.
//
// Leaves are issued in the order the lowering placed them, in which a leaf only
// ever waits for leaves placed before it.  Every event a queue is made to wait
// for has therefore been created, after the work it stands for was issued, and
// the queues always drain.
//
// A copy must move the bytes its host end holds when the copy runs, not when
// it is issued: a leaf may copy in what an earlier leaf of the graph copied
// out.  A device says whether it does that (its
// OL_DEVICE_INFO_QUEUED_COPY_HOST_ACCESS): some always do, some do for host
// memory registered with them, and the rest are free to stage a copy as they
// take the request.  So a graph that copies anything is declined for a device
// of the last kind, and for one of the second kind the host end of every range
// some copy touches is registered for the replay; a range that cannot be
// registered declines that replay.  The plan's own staging bytes are settled
// before anything is issued, so they need no such care.
//
//===----------------------------------------------------------------------===//

#include "TaskGraphReplay.h"

#include "Helpers.h"
#include "Shared/Debug.h"
#include "Shared/EnvironmentVar.h"
#include "TaskGraphPlan.h"
#include "TaskGraphSchedule.h"
#include "device.h"
#include "omptarget.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Error.h"

#include <memory>
#include <vector>

using namespace llvm;
using namespace llvm::omp::target;
using namespace llvm::omp::target::debug;

namespace {

/// One leaf, as the lowering placed it.  Items are numbered in placement
/// order, which is a topological order: an item only ever waits for, or follows
/// on its lane, items with lower numbers.
struct QueueItemTy {
  /// The leaf, which the graph owns.
  const TaskGraphNode *Leaf = nullptr;
  /// The lane the item is issued onto.
  uint32_t Lane = 0;
  /// The items this one must not start before, as the lowering reduced them:
  /// none on its own lane, and at most one per other lane.
  SmallVector<uint32_t, 4> Waits;
  /// The device's handle for a target leaf's kernel.
  void *Kernel = nullptr;
  /// Another item waits for this one, so each replay creates an event after
  /// its last operation.
  bool Awaited = false;
  /// That event, for the replay in flight.
  void *Event = nullptr;
};

/// A graph lowered onto lanes.
struct QueueGraphTy final : TaskGraphBackendTy {
  bool prepare(DeviceTy &Device, TaskGraphTy &Graph) override;
  bool replay(DeviceTy &Device, TaskGraphTy &Graph) override;

  uint32_t NumLanes = 0;
  std::vector<QueueItemTy> Items;
  /// Per plan range, whether some copy touches its host end.
  std::vector<bool> RangeIsCopied;
  /// The device only copies host memory as a copy runs if the memory is
  /// registered with it.
  bool RegistersCopiedRanges = false;

  //--- For the replay in flight ---//
  /// A queue per lane.
  std::vector<std::unique_ptr<AsyncInfoTy>> Lanes;
  /// The host addresses registered with the device.
  SmallVector<void *, 8> Registered;
};

uint32_t getNumLanes() {
  static UInt32Envar Lanes("LIBOMPTARGET_TASKGRAPH_LANES", 4);
  return std::max<uint32_t>(1, Lanes);
}

/// Give back the queues and registrations of a replay.  Returns false if
/// something could not be given back.
bool releaseReplay(DeviceTy &Device, QueueGraphTy &QG) {
  bool Ok = true;
  for (QueueItemTy &Item : QG.Items) {
    if (Item.Event && Device.destroyEvent(Item.Event) != OFFLOAD_SUCCESS)
      Ok = false;
    Item.Event = nullptr;
  }
  QG.Lanes.clear();
  for (void *HostPtr : QG.Registered)
    if (Error Err = Device.unregisterMemory(HostPtr)) {
      REPORT() << "taskgraph could not unregister host memory " << HostPtr
               << ": " << toString(std::move(Err));
      Ok = false;
    }
  QG.Registered.clear();
  return Ok;
}

/// Issue item \p I's operations onto its lane, behind the items it waits for.
bool issueItem(DeviceTy &Device, TaskGraphTy &Graph, QueueGraphTy &QG,
               uint32_t I) {
  const TaskGraphDataPlanTy &Plan = Graph.Plan;
  QueueItemTy &Item = QG.Items[I];
  const TaskGraphNode &Leaf = *Item.Leaf;
  AsyncInfoTy &Lane = *QG.Lanes[Item.Lane];

  // Ordering against earlier work on this lane is the queue's.
  if (!Item.Waits.empty()) {
    SmallVector<void *, 4> Events;
    for (uint32_t Wait : Item.Waits)
      Events.push_back(QG.Items[Wait].Event);
    if (Device.waitEvents(Events, Lane) != OFFLOAD_SUCCESS)
      return false;
  }

  for (const TaskGraphOpTy &Op : Leaf.ops()) {
    if (Op.Kind == TaskGraphOpTy::KindTy::Launch) {
      const auto &Target = cast<TaskGraphTargetNode>(Leaf);
      SmallVector<uint64_t, 16> Params;
      for (const TaskGraphKernelParamTy &Param : Target.kernelParams())
        Params.push_back(
            Plan.paramValue(Target, Param, Target.launch().LaunchEnvironment));
      if (Device.launchCachedKernel(Item.Kernel, Target.launch(), Params,
                                    Lane) != OFFLOAD_SUCCESS)
        return false;
      continue;
    }

    // A transfer this replay does not perform: a range that was already
    // mapped when the replay began has its implicit transfers performed by
    // whoever brought it into the device data environment, and an attachment
    // with either end unmapped or host-resident has no device copy of the
    // pointer to correct.
    TaskGraphTransferTy T = Plan.transfer(Leaf, Op);
    if (!T.Enabled)
      continue;
    int32_t Rc =
        T.ToDevice
            ? Device.submitData(T.Dst, const_cast<void *>(T.Src), T.Size, Lane)
            : Device.retrieveData(T.Dst, const_cast<void *>(T.Src), T.Size,
                                  Lane);
    if (Rc != OFFLOAD_SUCCESS)
      return false;
  }

  if (Item.Awaited && Device.recordEvent(&Item.Event, Lane) != OFFLOAD_SUCCESS)
    return false;
  return true;
}

} // namespace

std::unique_ptr<TaskGraphBackendTy>
llvm::omp::target::lowerTaskGraphOntoQueues(DeviceTy &Device,
                                            TaskGraphTy &Graph) {
  auto decline = [&](const char *Why) {
    ODBG(ODT_Interface) << "device " << Device.DeviceID
                        << " declined taskgraph " << &Graph << ": " << Why;
    return nullptr;
  };

  // A launch issued here bypasses launchKernel, which is where a kernel is
  // recorded and replayed.
  if (Device.getRecordReplay())
    return decline("kernel record and replay is active");

  auto QG = std::make_unique<QueueGraphTy>();
  QG->NumLanes = getNumLanes();

  // Each leaf becomes an item the moment the lowering has placed it, which it
  // does in an order where everything a leaf waits for is placed first.
  struct SinkTy final : TaskGraphLaneSinkTy {
    SinkTy(QueueGraphTy &QG) : QG(QG) {}
    Error place(uint32_t Item, const TaskGraphNode &Leaf, uint32_t Lane,
                ArrayRef<uint32_t> Waits) override {
      assert(Item == QG.Items.size() && "taskgraph items placed out of order");
      QueueItemTy &New = QG.Items.emplace_back();
      New.Leaf = &Leaf;
      New.Lane = Lane;
      New.Waits.assign(Waits.begin(), Waits.end());
      for (uint32_t Wait : Waits)
        QG.Items[Wait].Awaited = true;
      return Error::success();
    }
    QueueGraphTy &QG;
  } Sink(*QG);
  if (Error Err = lowerTaskGraphOntoLanes(Graph, QG->NumLanes, Sink))
    return decline(toString(std::move(Err)).c_str());

  const TaskGraphDataPlanTy &Plan = Graph.Plan;
  QG->RangeIsCopied.assign(Plan.ranges().size(), false);
  for (QueueItemTy &Item : QG->Items) {
    if (const auto *Target = dyn_cast<TaskGraphTargetNode>(Item.Leaf)) {
      Item.Kernel = getDeviceKernelEntry(Graph.DeviceId, Target->HostPtr);
      if (!Item.Kernel)
        return decline("target leaf's kernel is not loaded on this device");
    }
    for (const TaskGraphOpTy &Op : Item.Leaf->ops())
      if (Op.Kind == TaskGraphOpTy::KindTy::CopyIn ||
          Op.Kind == TaskGraphOpTy::KindTy::CopyOut)
        QG->RangeIsCopied[Plan.transfer(*Item.Leaf, Op).HostRange->getId()] =
            true;
  }

  if (is_contained(QG->RangeIsCopied, true)) {
    switch (Device.getInfo<ol_queued_copy_host_access_t>(
        OL_DEVICE_INFO_QUEUED_COPY_HOST_ACCESS)) {
    case OL_QUEUED_COPY_HOST_ACCESS_ALWAYS:
      break;
    case OL_QUEUED_COPY_HOST_ACCESS_REGISTERED:
      QG->RegistersCopiedRanges = true;
      break;
    default:
      return decline("the device may copy host memory before the copy runs");
    }
  }

  return QG;
}

bool QueueGraphTy::prepare(DeviceTy &Device, TaskGraphTy &Graph) {
  QueueGraphTy &QG = *this;
  const TaskGraphDataPlanTy &Plan = Graph.Plan;
  assert(QG.Lanes.empty() && QG.Registered.empty() &&
         "taskgraph replay still in flight");

  auto decline = [&](const Twine &Why) {
    ODBG(ODT_Interface) << "device " << Device.DeviceID
                        << " declined a replay of taskgraph " << &Graph << ": "
                        << Why.str();
    releaseReplay(Device, QG);
    return false;
  };

  for (uint32_t Lane = 0; Lane < QG.NumLanes; ++Lane) {
    QG.Lanes.push_back(std::make_unique<AsyncInfoTy>(Device));
    if (!QG.Lanes.back()->getQueue())
      return decline("no queue for a lane");
  }

  // Registered every replay: the ranges' host memory is only known to be the
  // program's while the graph has them resolved.
  for (const TaskGraphRangeTy &Range : Plan.ranges()) {
    if (!QG.RegistersCopiedRanges || !QG.RangeIsCopied[Range.getId()])
      continue;
    if (!Range.getHostBegin() || !Range.getSize())
      return decline("copy against a range with no host address");
    auto RegisteredOrErr =
        Device.registerMemory(Range.getHostBegin(), Range.getSize());
    if (!RegisteredOrErr)
      return decline("a host range could not be registered with the device: " +
                     toString(RegisteredOrErr.takeError()));
    QG.Registered.push_back(Range.getHostBegin());
  }
  return true;
}

bool QueueGraphTy::replay(DeviceTy &Device, TaskGraphTy &Graph) {
  QueueGraphTy &QG = *this;

  bool Ok = true;
  for (uint32_t I = 0; I < QG.Items.size() && Ok; ++I)
    Ok = issueItem(Device, Graph, QG, I);

  // Drained even after a failure, so that nothing issued is still running when
  // the graph's mappings are released.
  for (std::unique_ptr<AsyncInfoTy> &Lane : QG.Lanes)
    if (Lane->synchronize() != OFFLOAD_SUCCESS)
      Ok = false;
  if (!releaseReplay(Device, QG))
    Ok = false;
  return Ok;
}
