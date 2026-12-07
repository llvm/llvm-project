//===-- TaskGraphPlan.cpp - A taskgraph's mapped data ---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "TaskGraphPlan.h"

#include "APITypes.h"
#include "Helpers.h"
#include "OpenMP/Mapping.h"
#include "PluginManager.h"
#include "Shared/Debug.h"
#include "device.h"
#include "omptarget.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <vector>

using namespace llvm;
using namespace llvm::omp::target;
using namespace llvm::omp::target::debug;

namespace mt = omptarget::maptype;

namespace llvm {
namespace omp {
namespace target {

/// Builds a graph's data plan and keeps it current across replays: everything
/// that reads or writes the plan's own state, which a backend cannot see.
class TaskGraphPlanner {
public:
  static bool buildTaskGraphPlan(DeviceTy &Device, TaskGraphTy &Graph);
  static bool acquireTaskGraphMappings(DeviceTy &Device, TaskGraphTy &Graph);
  static void releaseTaskGraphMappings(DeviceTy &Device, TaskGraphTy &Graph);
  static void releaseTaskGraphPlan(DeviceTy &Device, TaskGraphTy &Graph);

private:
  /// What a map does to its region's reference count, which is what decides
  /// whether the map performs its implicit copies.
  enum class ClaimKindTy : uint8_t {
    /// A `target` region's map: takes a reference for the duration of the
    /// region and gives it back, so one map both creates the mapping and
    /// removes it.
    Balanced,
    /// A map of no extent, which only looks memory up.  The reference count
    /// is not its business.
    Lookup,
  };

  /// One map naming one region, in encounter order, so that the reference count
  /// over each range can be walked once the maps have been gathered.
  struct ClaimTy {
    ClaimKindTy Kind = ClaimKindTy::Lookup;
    /// The argument the map came from.
    TaskGraphArgSlotTy *Arg = nullptr;
    char *Begin = nullptr;
    uint64_t Size = 0;
    int64_t ArgType = 0;
  };

  /// The ranges being gathered while a plan is built, keyed by host begin.
  using RangeMapTy = std::map<char *, TaskGraphRangeTy>;

  static MutableArrayRef<TaskGraphArgSlotTy> argsOf(TaskGraphNode *Node) {
    return {Node->ArgPlan, Node->NumArgPlans};
  }

  static bool hostResidentIfUnmapped(const DeviceTy &Device,
                                     const TaskGraphRangeTy &Range);
  static void reportUnresolvable(DeviceTy &Device,
                                 const TaskGraphRangeTy &Range);
  static TaskGraphRangeTy *
  containingRange(MutableArrayRef<TaskGraphRangeTy> Ranges, char *Begin,
                  uint64_t Size);
  static void gatherClaim(RangeMapTy &Ranges, const ClaimTy &C);
  static void *allocateRangeStorage(DeviceTy &Device,
                                    const TaskGraphRangeTy &Range);
  static bool publishRange(DeviceTy &Device,
                           MappingInfoTy::HDTTMapAccessorTy &HDTTMap,
                           const TaskGraphRangeTy &Range, void *Storage);
  static bool acquireRange(DeviceTy &Device, TaskGraphRangeTy &Range,
                           void *&Address, bool &Inserted, bool &HostResident);
  static void releaseReference(DeviceTy &Device, TaskGraphRangeTy &Range,
                               bool UseHoldRefCount, bool ForceDelete,
                               bool MayRemove);
  static void releaseRange(DeviceTy &Device, TaskGraphRangeTy &Range);
  static bool buildOpsAndParams(TaskGraphTy &Graph);
};

} // namespace target
} // namespace omp
} // namespace llvm

/// Why a map cannot be lowered to a device buffer plus transfers, or null if it
/// can.  Struct members and pointer-and-pointee entries need nothing special:
/// once relocated they are a host address and an extent like any other, and
/// gathering puts a member in the range of its enclosing struct.  Attachments
/// and privatised arguments are classified before this is asked.
static const char *whyUnlowerable(int64_t ArgType, void *Mapper) {
  if (Mapper)
    return "uses a user-defined mapper";
  if (mt::isNonContig(ArgType))
    return "is a non-contiguous transfer";
  return nullptr;
}

/// Whether an argument is the fix-up for a lambda's by-reference capture, which
/// writes the captured variable's device address into the device copy of the
/// lambda.  It looks like a literal, but the plan has no operation that writes
/// into an argument's device copy, so a graph with one cannot be lowered.
static bool isLambdaCaptureFixup(int64_t ArgType) {
  constexpr int64_t Fixup = OMP_TGT_MAPTYPE_PTR_AND_OBJ |
                            OMP_TGT_MAPTYPE_LITERAL | OMP_TGT_MAPTYPE_IMPLICIT;
  return !mt::isTargetParam(ArgType) && (ArgType & Fixup) == Fixup;
}

/// Whether an argument is a pointer attachment: a device pointer to be pointed
/// at a device pointee once both are mapped.  `PRIVATE | ATTACH` is not one; it
/// initialises a privatised pointer, so it is classified as a private.
static bool isAttachment(int64_t ArgType) {
  return mt::isAttach(ArgType) && !mt::isPrivate(ArgType);
}

/// Whether an argument is privatised: storage for the construct alone, which
/// the graph provides rather than maps.
static bool isPrivatised(int64_t ArgType) { return mt::isPrivate(ArgType); }

/// Why the plan cannot place an argument yet, or null if it can.  Each case
/// goes with the patch that teaches the plan about it, and the last of them
/// takes the function with it.
static const char *whyNotYetSupported(int64_t ArgType) {
  if (isAttachment(ArgType))
    return "is a pointer attachment";
  if (isPrivatised(ArgType))
    return "is privatised";
  if (mt::isPresent(ArgType) || mt::isClose(ArgType))
    return "carries a 'present' or 'close' modifier";
  if (mt::isMemberOf(ArgType))
    return "is a member of a mapped struct";
  return nullptr;
}

/// Whether \p Range uses the host memory directly when nothing has mapped it:
/// under `unified_shared_memory` and under automatic zero-copy.  The same rule
/// getTargetPointer applies.
bool TaskGraphPlanner::hostResidentIfUnmapped(const DeviceTy &Device,
                                              const TaskGraphRangeTy &Range) {
  return Device.PM->getRequirements() &
         (OMP_REQ_UNIFIED_SHARED_MEMORY | OMPX_REQ_AUTO_ZERO_COPY);
}

/// A range's end as a void *, so that a report stream prints it as an address
/// rather than as a string.
static void *endOf(const TaskGraphRangeTy &Range) { return Range.end(); }

/// Say why a range could not be resolved.  Looks the range up again, which
/// only the failing path pays for.
void TaskGraphPlanner::reportUnresolvable(DeviceTy &Device,
                                          const TaskGraphRangeTy &Range) {
  MappingInfoTy &MappingInfo = Device.getMappingInfo();
  auto HDTTMap = MappingInfo.HostDataToTargetMap.getExclusiveAccessor();
  LookupResult LR = MappingInfo.lookupMapping(HDTTMap, Range.HostBegin,
                                              static_cast<int64_t>(Range.Size));
  const bool Partial = LR.Flags.ExtendsBefore || LR.Flags.ExtendsAfter;
  LR.TPR.reset();
  HDTTMap.destroy();

  if (Partial) {
    // Outside a graph an explicit map of this shape is refused too.  An
    // implicit one may borrow the existing entry, but a range gathered from
    // several maps has no single map's implicitness to go on.
    REPORT() << "taskgraph maps [" << Range.HostBegin << ", " << endOf(Range)
             << ") which partially overlaps a region mapped outside the graph, "
                "leaving it with neither a device address to share nor one it "
                "can map without aliasing";
    return;
  }
  REPORT() << "taskgraph could not map " << Range.Size << " bytes for ["
           << Range.HostBegin << ", " << endOf(Range) << ")";
}

/// Where a leaf's argument \p Arg currently begins, after relocation.
static char *argBegin(TaskGraphNode *Node, uint32_t Arg) {
  if (auto *TargetNode = dyn_cast<TaskGraphTargetNode>(Node))
    return static_cast<char *>(
        static_cast<KernelArgsTy *>(TargetNode->KernelArgs)->ArgPtrs[Arg]);
  return static_cast<char *>(cast<TaskGraphTargetDataNode>(Node)->Args[Arg]);
}

/// Whether two host extents have to share a range.  Overlap is strict, so
/// extents that merely abut are kept apart.  A zero extent `[p, p)` shares with
/// an extent that contains `p` or begins at it, so that a zero-length array
/// section falls into the range mapping its base.
static bool shareRange(const char *A, uint64_t ASize, const char *B,
                       uint64_t BSize) {
  if (!ASize && !BSize)
    return A == B;
  if (!ASize)
    return B <= A && A < B + BSize;
  if (!BSize)
    return A <= B && B < A + ASize;
  return A < B + BSize && B < A + ASize;
}

/// The range holding all of \p Size bytes at \p Begin, or null if none does.
/// A zero extent is held by a range containing it or beginning at it.  The
/// ranges have to be in host-address order, as they are when the plan is
/// built.
TaskGraphRangeTy *
TaskGraphPlanner::containingRange(MutableArrayRef<TaskGraphRangeTy> Ranges,
                                  char *Begin, uint64_t Size) {
  auto *It =
      llvm::upper_bound(Ranges, Begin, [](char *B, const TaskGraphRangeTy &R) {
        return B < R.begin();
      });
  if (It == Ranges.begin())
    return nullptr;
  TaskGraphRangeTy &Range = *std::prev(It);
  if (!Size)
    return Begin < Range.end() || Begin == Range.begin() ? &Range : nullptr;
  return Begin + Size <= Range.end() ? &Range : nullptr;
}

/// Gather one map into the ranges, merging it with every range it shares host
/// memory with.  This mirrors the mapping table, where a map contained in an
/// existing entry reuses that entry's device memory, so a `target` region
/// mapping part of an enclosing `target data` region joins its range.  Ranges
/// that merely abut stay apart, as separate mappings would.
void TaskGraphPlanner::gatherClaim(RangeMapTy &Ranges, const ClaimTy &C) {
  TaskGraphRangeTy Merged;
  Merged.MayCreate = C.Kind == ClaimKindTy::Balanced;

  char *Lo = C.Begin;
  char *Hi = C.Begin + C.Size;
  // The ranges are disjoint and ordered, so only the one before the insertion
  // point can reach back over the claim's begin, and the ones the claim shares
  // with follow it.  The merged extent may bridge ranges that were apart.
  auto It = Ranges.upper_bound(Lo);
  if (It != Ranges.begin() &&
      shareRange(std::prev(It)->first, std::prev(It)->second.Size, Lo, Hi - Lo))
    --It;
  while (It != Ranges.end() &&
         shareRange(It->first, It->second.Size, Lo, Hi - Lo)) {
    const TaskGraphRangeTy &R = It->second;
    Lo = std::min(Lo, R.begin());
    Hi = std::max(Hi, R.end());
    Merged.MayCreate |= R.MayCreate;
    It = Ranges.erase(It);
  }
  Merged.HostBegin = Lo;
  Merged.Size = Hi - Lo;
  Ranges.emplace(Lo, Merged);
}

/// Device storage for a range the graph maps and finds absent.
void *TaskGraphPlanner::allocateRangeStorage(DeviceTy &Device,
                                             const TaskGraphRangeTy &Range) {
  return Device.allocData(static_cast<int64_t>(Range.Size), Range.HostBegin);
}

/// Publish \p Storage as the mapping of \p Range, found absent under
/// \p HDTTMap, holding the graph's hold reference.
bool TaskGraphPlanner::publishRange(DeviceTy &Device,
                                    MappingInfoTy::HDTTMapAccessorTy &HDTTMap,
                                    const TaskGraphRangeTy &Range,
                                    void *Storage) {
  const uintptr_t Tgt = reinterpret_cast<uintptr_t>(Storage);
  HostDataToTargetTy *Entry = Device.getMappingInfo().insertMapping(
      HDTTMap, /*HstPtrBase=*/Range.HostBegin, Range.HostBegin,
      static_cast<int64_t>(Range.Size), /*TgtAllocBegin=*/Tgt,
      /*TgtPtrBegin=*/Tgt, /*UseHoldRefCount=*/true, /*HstPtrName=*/nullptr);
  if (!Entry)
    return false;
  return true;
}

/// Resolve one range against the mapping table for a replay about to start,
/// mapping it if the graph brings it into the device data environment, and
/// take a hold reference so the mapping cannot be removed while the replay
/// runs.  A mapping the graph creates starts with its hold count at one, which
/// is that reference.
///
/// Sets \p Address to the range's device address for this replay, or null if
/// it is absent and the graph does not map it; \p Inserted if the graph created
/// the mapping or the storage; and \p HostResident if the device uses the host
/// memory directly.
bool TaskGraphPlanner::acquireRange(DeviceTy &Device, TaskGraphRangeTy &Range,
                                    void *&Address, bool &Inserted,
                                    bool &HostResident) {
  MappingInfoTy &MappingInfo = Device.getMappingInfo();
  Address = nullptr;
  Inserted = false;
  HostResident = false;

  const int64_t Size = static_cast<int64_t>(Range.Size);

  // The exclusive accessor is held until the range is borrowed or published, so
  // no other thread can map the range in between.  A range of no extent only
  // ever borrows; lookupMapping finds an entry for it by the entry's extended
  // range, so a section starting before the mapped bytes is still found.
  auto HDTTMap = MappingInfo.HostDataToTargetMap.getExclusiveAccessor();
  LookupResult LR = MappingInfo.lookupMapping(HDTTMap, Range.HostBegin, Size);

  if (LR.Flags.IsContained) {
    HostDataToTargetTy *Entry = LR.TPR.getEntry();
    Entry->incRefCount(/*UseHoldRefCount=*/true);
    Address = reinterpret_cast<void *>(
        Entry->TgtPtrBegin +
        (reinterpret_cast<uintptr_t>(Range.HostBegin) - Entry->HstPtrBegin));
    Range.Held = true;
    HDTTMap.destroy();
    // Whoever mapped the range may still be copying its contents in, and the
    // graph's first reader must not overtake that.
    if (void *Event = Entry->getEvent()) {
      AsyncInfoTy AsyncInfo(Device);
      if (Device.waitEvent(Event, AsyncInfo) != OFFLOAD_SUCCESS ||
          AsyncInfo.synchronize() != OFFLOAD_SUCCESS)
        return false;
    }
    return true;
  }

  // A partial overlap can be neither borrowed nor mapped.
  if (LR.Flags.ExtendsBefore || LR.Flags.ExtendsAfter) {
    LR.TPR.reset();
    HDTTMap.destroy();
    reportUnresolvable(Device, Range);
    return false;
  }
  LR.TPR.reset();

  if (hostResidentIfUnmapped(Device, Range)) {
    HostResident = true;
    Address = Range.HostBegin;
    return true;
  }

  // A range the graph does not map is left absent, and its updates are
  // no-ops.
  if (!Range.Size || !Range.MayCreate)
    return true;

  void *Storage = allocateRangeStorage(Device, Range);
  if (!Storage) {
    REPORT() << "taskgraph could not map " << Range.Size << " bytes for ["
             << Range.HostBegin << ", " << endOf(Range) << ")";
    return false;
  }
  if (!publishRange(Device, HDTTMap, Range, Storage)) {
    HDTTMap.destroy();
    REPORT() << "taskgraph could not publish its mapping of ["
             << Range.HostBegin << ", " << endOf(Range) << ")";
    return false;
  }
  Inserted = true;
  Address = Storage;
  Range.Held = true;
  return true;
}

/// Drop one reference to the mapping covering \p Range and, if that was the
/// last and \p MayRemove is set, remove it.  Follows the protocol of
/// postProcessingTargetDataEnd, so that only the last of several concurrent
/// releasers frees the entry.
void TaskGraphPlanner::releaseReference(DeviceTy &Device,
                                        TaskGraphRangeTy &Range,
                                        bool UseHoldRefCount, bool ForceDelete,
                                        bool MayRemove) {
  MappingInfoTy &MappingInfo = Device.getMappingInfo();
  const int64_t Size = static_cast<int64_t>(Range.Size);

  TargetPointerResultTy TPR = MappingInfo.getTgtPtrBegin(
      Range.HostBegin, Size, /*UpdateRefCount=*/true, UseHoldRefCount,
      /*MustContain=*/true, ForceDelete, /*FromDataEnd=*/true);
  if (!TPR.isPresent() || !TPR.getEntry())
    return;

  bool DelEntry = MayRemove && TPR.Flags.IsLast && !TPR.isHostPointer();
  HostDataToTargetTy *Entry = TPR.getEntry();

  Entry->unlock();
  MappingInfoTy::HDTTMapAccessorTy HDTTMap =
      MappingInfo.HostDataToTargetMap.getExclusiveAccessor();
  Entry->lock();
  const bool NotLastUser = Entry->decDataEndThreadCount() != 0;
  if (DelEntry && (Entry->getTotalRefCount() != 0 || NotLastUser))
    DelEntry = false;
  TPR.setEntry(nullptr);
  if (!DelEntry)
    return;

  int Ret = MappingInfo.eraseMapEntry(HDTTMap, Entry, Size);
  HDTTMap.destroy();
  Ret |= MappingInfo.deallocTgtPtrAndEntry(Entry, Size);
  if (Ret != OFFLOAD_SUCCESS)
    REPORT() << "taskgraph could not release its mapping of ["
             << Range.HostBegin << ", " << endOf(Range) << ")";
}

/// Drop the hold reference acquireRange took on one range, and remove the
/// mapping if the graph created it and nothing in the graph asked for it to
/// stay.
void TaskGraphPlanner::releaseRange(DeviceTy &Device, TaskGraphRangeTy &Range) {
  if (!Range.Held)
    return;
  Range.Held = false;

  // A mapping the graph created and whose maps balance goes with the hold
  // reference, which was its only reference.
  releaseReference(Device, Range, /*UseHoldRefCount=*/true,
                   /*ForceDelete=*/false,
                   /*MayRemove=*/Range.PlanInserted);
  Range.PlanInserted = false;
}

/// How many argument entries a leaf's plan has: one per recorded map argument,
/// for the leaves that carry map arrays.
static uint32_t numPlanArgs(const TaskGraphNode *Node) {
  if (auto *TargetNode = dyn_cast<TaskGraphTargetNode>(Node)) {
    auto *KA = static_cast<KernelArgsTy *>(TargetNode->KernelArgs);
    return KA ? KA->NumArgs : 0;
  }
  if (auto *DataNode = dyn_cast<TaskGraphTargetDataNode>(Node))
    return DataNode->ArgNum;
  return 0;
}

/// Lay out every leaf's operations, in the order the leaf performs them, and
/// every target leaf's kernel parameters.  Returns false for a kernel argument
/// that has no place in the plan, which should not happen.
bool TaskGraphPlanner::buildOpsAndParams(TaskGraphTy &Graph) {
  TaskGraphDataPlanTy &Plan = Graph.Plan;
  using OpKindTy = TaskGraphOpTy::KindTy;
  using ArgKindTy = TaskGraphArgBaseTy::KindTy;
  using ParamKindTy = TaskGraphKernelParamTy::KindTy;

  // Built end to end, and only then pointed at, since the vectors grow.
  SmallVector<std::pair<size_t, size_t>, 16> OpSpans, ParamSpans;
  for (TaskGraphNode *Node : Graph.leaves()) {
    const size_t FirstOp = Plan.Ops.size();
    const size_t FirstParam = Plan.KernelParams.size();
    ArrayRef<TaskGraphArgSlotTy> Args = argsOf(Node);
    auto each = [&](ArgKindTy Kind, auto &&Fn) {
      for (auto [I, S] : llvm::enumerate(Args)) {
        if (const auto *A = dyn_cast<TaskGraphArgBaseTy>(&S.get()))
          if (A->Kind == Kind)
            Fn(static_cast<uint32_t>(I), S);
      }
    };
    auto copies = [&](bool In) {
      each(ArgKindTy::Mapped, [&](uint32_t I, const TaskGraphArgSlotTy &S) {
        const auto *M = cast<TaskGraphMappedArgTy>(&S.get());
        if (In ? M->In.Requested : M->Out.Requested)
          Plan.Ops.push_back({In ? OpKindTy::CopyIn : OpKindTy::CopyOut, I});
      });
    };

    if (isa<TaskGraphTargetDataNode>(Node)) {
      each(ArgKindTy::Mapped, [&](uint32_t I, const TaskGraphArgSlotTy &S) {
        const auto *M = cast<TaskGraphMappedArgTy>(&S.get());
        if (M->In.Requested)
          Plan.Ops.push_back({OpKindTy::CopyIn, I});
        if (M->Out.Requested)
          Plan.Ops.push_back({OpKindTy::CopyOut, I});
      });
    } else {
      auto *Target = cast<TaskGraphTargetNode>(Node);
      copies(/*In=*/true);
      Plan.Ops.push_back({OpKindTy::Launch, 0});
      copies(/*In=*/false);

      // The host appends the launch environment after the last real target
      // parameter, which finalize has checked the recording to be new enough
      // to do.  What remains are the kernel's parameters, in order.
      auto *KA = static_cast<KernelArgsTy *>(Target->KernelArgs);
      int32_t LaunchEnvironment = -1;
      for (uint32_t I = 0; I < KA->NumArgs; ++I)
        if (mt::isTargetParam(KA->ArgTypes[I]))
          LaunchEnvironment = static_cast<int32_t>(I);
      for (uint32_t I = 0; I < KA->NumArgs; ++I) {
        if (!mt::isTargetParam(KA->ArgTypes[I]) ||
            static_cast<int32_t>(I) == LaunchEnvironment)
          continue;
        const TaskGraphArgSlotTy &S = Args[I];
        const TaskGraphArgBaseTy *A = &S.get();
        switch (A->getKind()) {
        case ArgKindTy::Literal:
          Plan.KernelParams.push_back({ParamKindTy::Literal, I, 0});
          break;
        case ArgKindTy::Mapped: {
          char *Base = static_cast<char *>(KA->ArgBasePtrs[I]);
          const auto *M = cast<TaskGraphMappedArgTy>(A);
          // A pointer-and-pointee entry records the address of the pointer as
          // its base, and the kernel is handed what the pointer holds, as in
          // targetKernel.
          if (mt::isPtrAndObj(KA->ArgTypes[I]))
            Base = *reinterpret_cast<char **>(Base);
          Plan.KernelParams.push_back(
              {ParamKindTy::Mapped, I,
               static_cast<int64_t>(M->Offset) +
                   (Base - static_cast<char *>(KA->ArgPtrs[I]))});
          break;
        }
        case ArgKindTy::None:
          assert(false && "kernel parameter with no place in the plan");
          return false;
        }
      }
      if (LaunchEnvironment != -1)
        Plan.KernelParams.push_back({ParamKindTy::LaunchEnvironment, 0, 0});
    }
    OpSpans.push_back({FirstOp, Plan.Ops.size() - FirstOp});
    ParamSpans.push_back({FirstParam, Plan.KernelParams.size() - FirstParam});
  }

  for (auto [Node, Ops, Params] :
       llvm::zip_equal(Graph.leaves(), OpSpans, ParamSpans)) {
    Node->OpPlan = Plan.Ops.data() + Ops.first;
    Node->NumOps = Ops.second;
    if (auto *Target = dyn_cast<TaskGraphTargetNode>(Node)) {
      Target->Params = Plan.KernelParams.data() + Params.first;
      Target->NumParams = Params.second;
    }
  }
  return true;
}

bool TaskGraphPlanner::buildTaskGraphPlan(DeviceTy &Device,
                                          TaskGraphTy &Graph) {
  TaskGraphDataPlanTy &Plan = Graph.Plan;

  // One entry per recorded argument of every leaf, in a single allocation that
  // is never resized, so the leaves can point into it.
  size_t NumArgs = 0;
  for (TaskGraphNode *Node : Graph.leaves())
    NumArgs += numPlanArgs(Node);
  Plan.Args.assign(NumArgs, TaskGraphArgSlotTy{});
  NumArgs = 0;
  for (TaskGraphNode *Node : Graph.leaves()) {
    Node->ArgPlan = Plan.Args.data() + NumArgs;
    Node->NumArgPlans = numPlanArgs(Node);
    NumArgs += Node->NumArgPlans;
  }

  // Classify every argument and collect the maps in encounter order, including
  // maps that move no data: `alloc` and `release` still decide how long a
  // range's mapping lives.  Whether a range is mapped is decided per replay.
  std::vector<ClaimTy> Claims;
  // A graph the plan cannot express is replayed on the host.  Say why, since
  // it is otherwise silent.  There is no taskgraph info category, so this
  // shows under any of them.
  auto decline = [&](uint32_t Leaf, uint32_t Arg, void *Begin,
                     const char *Why) {
    INFO(OMP_INFOTYPE_ALL, Device.DeviceID,
         "taskgraph %" PRIu64 " replays on the host: argument %" PRIu32
         " of leaf %" PRIu32 " (" DPxMOD
         ") %s, which the graph cannot lower onto the device\n",
         static_cast<uint64_t>(Graph.GraphId), Arg, Leaf, DPxPTR(Begin), Why);
    return false;
  };
  auto noteClaim = [&](MutableArrayRef<TaskGraphArgSlotTy> Args, uint32_t I,
                       void *Begin, uint64_t Size, int64_t ArgType,
                       ClaimKindTy Kind) -> TaskGraphMappedArgTy & {
    TaskGraphArgSlotTy &S = Args[I];
    // An entry of no extent, such as `map(p[0:0])`, only looks memory up and
    // takes no part in the reference count.
    if (!Size)
      Kind = ClaimKindTy::Lookup;
    auto &M = S.emplace<TaskGraphMappedArgTy>();
    M.Size = Size;
    Claims.push_back(
        ClaimTy{Kind, &S, static_cast<char *>(Begin), Size, ArgType});
    return M;
  };
  // A map's copies.  `alloc`, `release` and `delete` move no bytes.
  auto noteCopies = [](TaskGraphMappedArgTy &M, mt::TransferDir Dir) {
    if (!M.Size || Dir == mt::TransferDir::None)
      return;
    M.In.Requested =
        Dir == mt::TransferDir::H2D || Dir == mt::TransferDir::Both;
    M.Out.Requested =
        Dir == mt::TransferDir::D2H || Dir == mt::TransferDir::Both;
  };

  for (uint32_t L = 0; L < Graph.leaves().size(); ++L) {
    TaskGraphNode *Node = Graph.leaves()[L];
    MutableArrayRef<TaskGraphArgSlotTy> Args = argsOf(Node);

    // Nothing in the plan performs a data-mapping construct yet.
    if (isa<TaskGraphTargetDataNode>(Node)) {
      INFO(OMP_INFOTYPE_ALL, Device.DeviceID,
           "taskgraph %" PRIu64 " replays on the host: leaf %" PRIu32
           " is a data-mapping construct, which the graph cannot lower onto "
           "the device\n",
           static_cast<uint64_t>(Graph.GraphId), L);
      return false;
    }

    auto *TargetNode = cast<TaskGraphTargetNode>(Node);
    auto *KA = static_cast<KernelArgsTy *>(TargetNode->KernelArgs);
    if (!KA)
      return false;

    for (uint32_t I = 0; I < KA->NumArgs; ++I) {
      TaskGraphArgSlotTy &S = Args[I];
      const int64_t ArgType = KA->ArgTypes[I];
      if (isLambdaCaptureFixup(ArgType))
        return decline(L, I, KA->ArgPtrs[I],
                       "is a lambda's by-reference capture");
      if (mt::isLiteral(ArgType)) {
        // Pass-by-value: the argument is the value, not an address.
        if (mt::isTargetParam(ArgType))
          S.emplace<TaskGraphLiteralArgTy>();
        continue;
      }
      if (const char *Why = whyNotYetSupported(ArgType))
        return decline(L, I, KA->ArgPtrs[I], Why);
      if (const char *Why = whyUnlowerable(
              ArgType, KA->ArgMappers ? KA->ArgMappers[I] : nullptr))
        return decline(L, I, KA->ArgPtrs[I], Why);

      // A `target` region's map balances within the region, but may create
      // the mapping.
      auto &M = noteClaim(Args, I, KA->ArgPtrs[I],
                          static_cast<uint64_t>(KA->ArgSizes[I]), ArgType,
                          ClaimKindTy::Balanced);
      noteCopies(M, mt::transferDir(ArgType));
      M.Always = mt::isAlways(ArgType);
    }
  }

  // Gather the maps into ranges, then lay the ranges out in address order,
  // which numbers them.
  RangeMapTy Gathered;
  for (const ClaimTy &C : Claims)
    gatherClaim(Gathered, C);
  Plan.Ranges.reserve(Gathered.size());
  for (auto &[Key, Range] : Gathered) {
    Range.Id = Plan.Ranges.size();
    Plan.Ranges.push_back(Range);
  }

  // Place every argument in the range holding it.  A map always finds one;
  // a lookup finds one only if some map in the graph covers the memory.
  for (TaskGraphNode *Node : Graph.leaves()) {
    for (auto [I, S] : llvm::enumerate(argsOf(Node))) {
      const uint32_t Arg = static_cast<uint32_t>(I);
      if (auto *M = dyn_cast<TaskGraphMappedArgTy>(&S.get())) {
        char *Begin = argBegin(Node, Arg);
        M->Range = containingRange(Plan.Ranges, Begin, M->Size);
        assert(M->Range && "a gathered map outside every range");
        M->Offset = Begin - M->Range->begin();
      }
    }
  }

  if (!buildOpsAndParams(Graph)) {
    INFO(OMP_INFOTYPE_ALL, Device.DeviceID,
         "taskgraph %" PRIu64 " replays on the host: a kernel argument has no "
         "place in its plan\n",
         static_cast<uint64_t>(Graph.GraphId));
    return false;
  }

  // Decide which map over each range performs its implicit copies.  Outside a
  // graph a map copies in on the reference-count increment that creates the
  // mapping and out on the decrement that removes it.  Walk the recorded maps
  // in order with a simulated count starting at zero; a range the graph did not
  // create is borrowed, and its implicit copies are switched off per replay
  // instead.
  SmallVector<int32_t, 8> Count(Plan.Ranges.size(), 0);
  for (const ClaimTy &C : Claims) {
    auto *Arg = cast<TaskGraphMappedArgTy>(&C.Arg->get());
    int32_t &N = Count[Arg->Range->Id];
    switch (C.Kind) {
    case ClaimKindTy::Balanced:
      // Entry and exit of one region, with nothing in between.
      if (++N == 1)
        Arg->In.Perimeter = true;
      if (--N == 0)
        Arg->Out.Perimeter = true;
      break;
    case ClaimKindTy::Lookup:
      break;
    }
  }

  // A backend launches each kernel many times from one lowering, so what a
  // launch outside a graph works out every time -- the geometry, the dynamic
  // group memory and the launch environment -- is calculated once, here, and
  // cached.  A leaf whose launch cannot be calculated leaves the graph to the
  // host, as a backend meeting something it cannot express does.
  for (TaskGraphNode *Node : Graph.leaves()) {
    auto *Leaf = dyn_cast<TaskGraphTargetNode>(Node);
    if (!Leaf)
      continue;
    // libomptarget's own handle for the kernel, which is what its launch
    // information is kept under.
    void *Kernel = getDeviceKernelEntry(Graph.DeviceId, Leaf->HostPtr);
    if (!Kernel) {
      ODBG(ODT_Device) << "device " << Device.DeviceID << " declined taskgraph "
                       << &Graph
                       << ": target leaf's kernel is not loaded on this device";
      return false;
    }
    SmallVector<void *, 3> Allocations;
    Error Err = Device.cacheKernelLaunch(
        Kernel, *static_cast<const KernelArgsTy *>(Leaf->KernelArgs),
        Leaf->Launch, Allocations);
    llvm::append_range(Plan.LaunchAllocations, Allocations);
    if (Err) {
      ODBG(ODT_Device) << "device " << Device.DeviceID << " declined taskgraph "
                       << &Graph << ": " << toString(std::move(Err));
      return false;
    }
  }
  return true;
}

bool TaskGraphPlanner::acquireTaskGraphMappings(DeviceTy &Device,
                                                TaskGraphTy &Graph) {
  TaskGraphDataPlanTy &Plan = Graph.Plan;
  // libomp holds the record's map_lock for the whole of a replay, so a graph is
  // never acquired twice at once.
  assert(!Plan.MappingsHeld && "taskgraph replay entered twice");

  // The ranges were gathered where the maps recorded their data, and nothing
  // moves them yet, so a replay whose relocation has moved a capture is
  // declined.
  for (TaskGraphNode *Node : Graph.leaves())
    for (auto [I, S] : llvm::enumerate(argsOf(Node)))
      if (const auto *M = dyn_cast<TaskGraphMappedArgTy>(&S.get()))
        if (argBegin(Node, static_cast<uint32_t>(I)) !=
            M->Range->begin() + M->Offset)
          return false;

  // Set before acquiring anything, so that the ranges acquired before a failure
  // are released.
  Plan.MappingsHeld = true;

  for (TaskGraphRangeTy &Range : Plan.Ranges) {
    void *Address = nullptr;
    bool Inserted = false;
    bool HostResident = false;
    if (!acquireRange(Device, Range, Address, Inserted, HostResident))
      return false;

    Range.DevicePtr = Address;
    Range.PlanInserted = Inserted;
    Range.HostResident = HostResident;
  }

  // An implicit transfer runs only if the graph created this replay's mapping
  // (PlanInserted) and this map is the one whose count change performs it.
  // `always` transfers regardless.  A host-resident range has nothing to copy.
  for (TaskGraphArgSlotTy &S : Plan.Args) {
    if (auto *M = dyn_cast<TaskGraphMappedArgTy>(&S.get())) {
      const TaskGraphRangeTy &Range = *M->Range;
      const bool Resolved = !Range.HostResident && Range.DevicePtr;
      auto enable = [&](bool Copies, bool Owns, bool &Enabled) {
        if (!Copies)
          return;
        Enabled = Resolved && (Owns || M->Always);
      };
      enable(M->In.Requested, Range.PlanInserted && M->In.Perimeter,
             M->In.Enabled);
      enable(M->Out.Requested, Range.PlanInserted && M->Out.Perimeter,
             M->Out.Enabled);
    }
  }

  return true;
}

void TaskGraphPlanner::releaseTaskGraphMappings(DeviceTy &Device,
                                                TaskGraphTy &Graph) {
  if (!Graph.Plan.MappingsHeld)
    return;
  Graph.Plan.MappingsHeld = false;
  for (TaskGraphRangeTy &Range : Graph.Plan.Ranges)
    releaseRange(Device, Range);
}

void TaskGraphPlanner::releaseTaskGraphPlan(DeviceTy &Device,
                                            TaskGraphTy &Graph) {
  // A graph is never destroyed mid-replay, but hold references left behind
  // could never be released, so do not rely on it.
  releaseTaskGraphMappings(Device, Graph);
  for (TaskGraphRangeTy &Range : Graph.Plan.Ranges)
    Range.DevicePtr = nullptr;

  for (void *Ptr : Graph.Plan.LaunchAllocations)
    if (Error Err = Device.freeCtxMem(Ptr))
      REPORT() << "taskgraph could not release the device memory of a cached "
                  "kernel launch: "
               << toString(std::move(Err));
  Graph.Plan.LaunchAllocations.clear();
}

bool llvm::omp::target::buildTaskGraphPlan(DeviceTy &Device,
                                           TaskGraphTy &Graph) {
  return TaskGraphPlanner::buildTaskGraphPlan(Device, Graph);
}

bool llvm::omp::target::acquireTaskGraphMappings(DeviceTy &Device,
                                                 TaskGraphTy &Graph) {
  return TaskGraphPlanner::acquireTaskGraphMappings(Device, Graph);
}

void llvm::omp::target::releaseTaskGraphMappings(DeviceTy &Device,
                                                 TaskGraphTy &Graph) {
  TaskGraphPlanner::releaseTaskGraphMappings(Device, Graph);
}

void llvm::omp::target::releaseTaskGraphPlan(DeviceTy &Device,
                                             TaskGraphTy &Graph) {
  TaskGraphPlanner::releaseTaskGraphPlan(Device, Graph);
}
