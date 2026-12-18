//===- ACCRoutineSlotAnalysis.cpp - Slots of OpenACC routine privates -----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// acc-cg-to-gpu places the privates of a gang, worker or vector routine in
// workgroup slots. For that it needs facts about other functions: the slots
// of the routines that a region calls, and whether a routine can be called
// back while its slot is live. It lowers one function at a time, possibly
// while other functions are lowered on other threads, so it may not look
// into them. This module pass computes those facts ahead of time.
//
//===----------------------------------------------------------------------===//

#include "ACCRoutineSlotInfo.h"

#include "mlir/Analysis/CallGraph.h"
#include "mlir/Dialect/OpenACC/OpenACCParMapping.h"
#include "mlir/Dialect/OpenACC/OpenACCUtilsCG.h"
#include "mlir/Dialect/OpenACC/Transforms/Passes.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "llvm/ADT/SCCIterator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <limits>

#define GEN_PASS_DEF_ACCROUTINESLOTANALYSIS
#include "mlir/Dialect/OpenACC/Transforms/Passes.h.inc"

using namespace mlir;
using namespace mlir::acc;

int64_t mlir::acc::getRoutineSlotCapBytes(GPUParallelDimAttr routineDim) {
  if (!routineDim)
    return 0;
  if (routineDim.isThreadX())
    return kMaxRoutineRowSlotBytes * kMaxThreadYRows;
  if (routineDim.isAnyBlock() || routineDim.isThreadY())
    return kMaxRoutineSharedSlotBytes;
  return 0;
}

std::optional<std::pair<int64_t, int64_t>>
mlir::acc::getRoutineSlotSizeAndAlignment(MemRefType baseTy,
                                          GPUParallelDimAttr routineDim,
                                          acc::OpenACCSupport &accSupport,
                                          ModuleOp module) {
  Type elemTy = baseTy.getElementType();
  if (!baseTy.hasStaticShape() || !baseTy.getLayout().isIdentity() ||
      baseTy.getMemorySpace() || isa<BaseMemRefType>(elemTy))
    return std::nullopt;
  // Query without a diagnostic: an unsized type keeps the heap path.
  std::optional<acc::TypeSizeAndAlignment> sizeAndAlignment =
      accSupport.getTypeSizeAndAlignment(elemTy, module);
  if (!sizeAndAlignment)
    return std::nullopt;
  int64_t bytes =
      sizeAndAlignment->first.getFixedValue() * baseTy.getNumElements();
  int64_t alignment = sizeAndAlignment->second.getFixedValue();
  if (bytes <= 0 || !llvm::isPowerOf2_64(alignment))
    return std::nullopt;
  // At least 16, as for the broadcast slot: packed 16-byte stores misalign.
  alignment = std::max(alignment, SharedMemoryBudget::kDefaultAlignmentBytes);
  // ThreadY rows call a ThreadX routine independently: one copy per row.
  if (routineDim.isThreadX())
    bytes = llvm::alignTo(bytes, alignment) * kMaxThreadYRows;
  return std::pair(bytes, alignment);
}

std::optional<int64_t>
mlir::acc::getWorkgroupAttributionBytes(gpu::GPUFuncOp gpuFuncOp,
                                        acc::OpenACCSupport &accSupport,
                                        ModuleOp module) {
  SharedMemoryBudget used(std::numeric_limits<int64_t>::max());
  for (BlockArgument attribution : gpuFuncOp.getWorkgroupAttributionBBArgs()) {
    auto attributionTy = cast<MemRefType>(attribution.getType());
    if (isa<BaseMemRefType>(attributionTy.getElementType()))
      continue;
    std::optional<acc::TypeSizeAndAlignment> sizeAndAlignment =
        accSupport.getTypeSizeAndAlignment(attributionTy.getElementType(),
                                           module);
    if (!sizeAndAlignment)
      return std::nullopt;
    used.tryAllocate(
        sizeAndAlignment->first.getFixedValue() *
            attributionTy.getNumElements(),
        std::max<int64_t>(sizeAndAlignment->second.getFixedValue(),
                          SharedMemoryBudget::kDefaultAlignmentBytes));
  }
  return used.bytesUsed();
}

/// The device copy of the routine \p callee, if it is in this module.
static gpu::GPUFuncOp getDeviceRoutine(StringAttr callee, ModuleOp module) {
  for (gpu::GPUModuleOp gpuModule : module.getOps<gpu::GPUModuleOp>())
    if (auto routine = dyn_cast_if_present<gpu::GPUFuncOp>(
            SymbolTable::lookupSymbolIn(gpuModule, callee));
        routine && isSpecializedAccRoutine(routine))
      return routine;
  return {};
}

/// Slot bytes of a called routine: what its device copy \p routine uses when
/// that is in this module, the cap otherwise.
static int64_t getRoutineSlotBytes(gpu::GPUFuncOp routine,
                                   GPUParallelDimAttr routineDim,
                                   ModuleOp module,
                                   acc::OpenACCSupport &accSupport,
                                   const ACCToGPUMappingPolicy &policy) {
  int64_t cap = getRoutineSlotCapBytes(routineDim);
  if (cap == 0)
    return 0;
  std::optional<int64_t> used;
  if (!routine ||
      !(used = getWorkgroupAttributionBytes(routine, accSupport, module)))
    return cap;
  // Slots it has, and those its privates not lowered yet can take.
  routineDim = getSpecializedRoutineDim(routine, policy);
  cap = getRoutineSlotCapBytes(routineDim);
  SharedMemoryBudget slots(cap, *used);
  // Lowering may skip a private counted here and place a later one that
  // did not fit here, so count the cap once a private does not fit.
  bool allFit = true;
  routine.walk([&](acc::PrivatizeOp privatize) {
    // A ThreadX private lives on the stack.
    if (GPUParallelDimsAttr parDims = privatize.getParDimsAttr())
      if (llvm::any_of(parDims.getArray(),
                       [](GPUParallelDimAttr dim) { return dim.isThreadX(); }))
        return;
    MemRefType baseTy = getPrivateBaseMemRefType(
        cast<acc::PrivateType>(privatize.getType()).getBaseTy(), module);
    if (auto sizeAndAlignment = getRoutineSlotSizeAndAlignment(
            baseTy, routineDim, accSupport, module))
      allFit &=
          slots.tryAllocate(sizeAndAlignment->first, sizeAndAlignment->second);
  });
  return allFit ? slots.bytesUsed() : std::max(cap, *used);
}

RoutineSlotInfo::RoutineSlotInfo(Operation *op, AnalysisManager &am) {
  auto module = cast<ModuleOp>(op);
  auto &accSupport = am.getAnalysis<acc::OpenACCSupport>();
  acc::DefaultACCToGPUMappingPolicy policy;
  // Functions that call a parallel routine defined in another file.
  DenseSet<Operation *> callsUnknownRoutine;
  module->walk([&](CallOpInterface call) {
    auto func = call->getParentOfType<FunctionOpInterface>();
    auto callee =
        dyn_cast_if_present<SymbolRefAttr>(call.getCallableForCallee());
    if (!func)
      return;
    CallKey key{SymbolTable::getNearestSymbolTable(call), callee};
    calls[func].push_back(key);
    // An indirect call may reach anything; it gets no entry in `callees`.
    if (!callee) {
      callsUnknownRoutine.insert(func);
      return;
    }
    StringAttr name = callee.getLeafReference();
    auto calleeFunc =
        SymbolTable::lookupNearestSymbolFrom<FunctionOpInterface>(call, callee);
    if (calleeFunc && calleeFunc.isExternal())
      calleeFunc = nullptr;
    GPUParallelDimAttr calleeDim = getAccRoutineCallParDim(call, policy);
    // A seq routine can only call seq routines.
    if (!calleeFunc && calleeDim && !calleeDim.isSeq())
      callsUnknownRoutine.insert(func);
    auto [it, inserted] = callees.try_emplace(key);
    if (!inserted)
      return;
    // The device copy is what a kernel runs: count the calls it makes.
    gpu::GPUFuncOp device = getDeviceRoutine(name, module);
    // A routine may have a device copy only.
    if (device && !calleeDim)
      calleeDim = getSpecializedRoutineDim(device, policy);
    Operation *definition = calleeFunc ? calleeFunc.getOperation() : nullptr;
    it->second = {
        getRoutineSlotBytes(device, calleeDim, module, accSupport, policy),
        device ? device.getOperation() : definition};
  });

  // Callees come first: a routine may be called back when it is in a cycle
  // or reaches a parallel routine defined in another file.
  const CallGraph callGraph(module);
  DenseSet<const CallGraphNode *> reachesUnknownRoutine;
  for (auto scc = llvm::scc_begin(&callGraph); !scc.isAtEnd(); ++scc) {
    bool reaches = false;
    for (const CallGraphNode *node : *scc) {
      if (node->isExternal())
        continue;
      reaches |= callsUnknownRoutine.contains(
          node->getCallableRegion()->getParentOp());
      for (const CallGraphNode::Edge &edge : *node)
        reaches |= reachesUnknownRoutine.contains(edge.getTarget());
    }
    bool mayBeCalledBack = reaches || scc.hasCycle();
    for (const CallGraphNode *node : *scc) {
      if (node->isExternal())
        continue;
      if (reaches)
        reachesUnknownRoutine.insert(node);
      if (!mayBeCalledBack)
        cannotBeCalledBack.insert(node->getCallableRegion()->getParentOp());
    }
  }
}

std::optional<int64_t>
RoutineSlotInfo::getSlotBytes(acc::ComputeRegionOp region) const {
  DenseSet<StringAttr> seen;
  SmallVector<Operation *> worklist;
  int64_t bytes = 0;
  auto visit = [&](const CallKey &key) {
    auto it = callees.find(key);
    if (it == callees.end())
      return false;
    if (!seen.insert(key.second.getLeafReference()).second)
      return true;
    bytes += it->second.slotBytes;
    // Count the slots of routines the callee calls when it is defined here.
    if (it->second.definition)
      worklist.push_back(it->second.definition);
    return true;
  };
  WalkResult result = region->walk([&](CallOpInterface call) {
    auto callee =
        dyn_cast_if_present<SymbolRefAttr>(call.getCallableForCallee());
    if (!visit({SymbolTable::getNearestSymbolTable(call), callee}))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  if (result.wasInterrupted())
    return std::nullopt;
  while (!worklist.empty()) {
    auto it = calls.find(worklist.pop_back_val());
    if (it == calls.end())
      continue;
    for (const CallKey &key : it->second)
      if (!visit(key))
        return std::nullopt;
  }
  return bytes;
}

namespace {
class ACCRoutineSlotAnalysis
    : public acc::impl::ACCRoutineSlotAnalysisBase<ACCRoutineSlotAnalysis> {
public:
  void runOnOperation() override {
    getAnalysis<RoutineSlotInfo>();
    markAllAnalysesPreserved();
  }
};
} // namespace
