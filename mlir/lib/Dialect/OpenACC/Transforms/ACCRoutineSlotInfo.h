//===- ACCRoutineSlotInfo.h - Slots of OpenACC routine privates -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The rules for the workgroup slots of routine privates, and the module
// analysis that applies them across functions for acc-cg-to-gpu.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_LIB_DIALECT_OPENACC_TRANSFORMS_ACCROUTINESLOTINFO_H
#define MLIR_LIB_DIALECT_OPENACC_TRANSFORMS_ACCROUTINESLOTINFO_H

#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/OpenACC/Analysis/OpenACCSupport.h"
#include "mlir/Dialect/OpenACC/OpenACC.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/AnalysisManager.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include <cstdint>
#include <optional>
#include <utility>

namespace mlir {
namespace acc {
// Each gang or worker routine adds up to this many bytes of private data
// slots, and each vector routine as many per ThreadY row. Callers reserve
// the cap for a routine defined in another file; the routines that one
// calls are not counted.
inline constexpr int64_t kMaxRoutineSharedSlotBytes = 256;
inline constexpr int64_t kMaxRoutineRowSlotBytes = 64;
// A launch that reaches a vector routine has rows of a whole number of
// 32-thread subgroups, so a block of at most 1024 threads has 32 rows.
inline constexpr int64_t kMaxThreadYRows = 32;

/// The most slot bytes a routine of this parallelism may take.
int64_t getRoutineSlotCapBytes(GPUParallelDimAttr routineDim);

/// Slot size and alignment of a routine private, if it can have a slot.
std::optional<std::pair<int64_t, int64_t>>
getRoutineSlotSizeAndAlignment(MemRefType baseTy, GPUParallelDimAttr routineDim,
                               OpenACCSupport &accSupport, ModuleOp module);

/// Bytes of a routine's workgroup attributions, pointer slots aside.
std::optional<int64_t> getWorkgroupAttributionBytes(gpu::GPUFuncOp gpuFuncOp,
                                                    OpenACCSupport &accSupport,
                                                    ModuleOp module);

/// What ACCCGToGPU needs to know about the routines of a module. ACCCGToGPU
/// lowers one function at a time, while the others may be lowered on other
/// threads, so it may not look into them itself.
class RoutineSlotInfo {
public:
  RoutineSlotInfo(Operation *op, AnalysisManager &am);

  /// True if a call made by \p routine may lead back into it, or if the
  /// routine was not analyzed.
  bool mayBeCalledBack(gpu::GPUFuncOp routine) const {
    return !cannotBeCalledBack.contains(routine);
  }

  /// Slot bytes of the distinct routines that calls in \p region reach;
  /// nullopt if one of the calls was not analyzed.
  std::optional<int64_t> getSlotBytes(acc::ComputeRegionOp region) const;

private:
  /// A callee, by the symbol table its call is in and its name.
  using CallKey = std::pair<Operation *, SymbolRefAttr>;
  struct Callee {
    int64_t slotBytes = 0;
    /// The device copy of a routine if there is one, or null for a function
    /// defined in another file. Only a key of `calls`: the function may be
    /// lowered while this is read.
    Operation *definition = nullptr;
  };
  DenseMap<CallKey, Callee> callees;
  /// The callees of each function.
  DenseMap<Operation *, SmallVector<CallKey>> calls;
  DenseSet<Operation *> cannotBeCalledBack;
};
} // namespace acc
} // namespace mlir

#endif // MLIR_LIB_DIALECT_OPENACC_TRANSFORMS_ACCROUTINESLOTINFO_H
