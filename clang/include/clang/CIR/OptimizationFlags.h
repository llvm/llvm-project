//===- OptimizationFlags.h - Optional CIR optimizations ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_OPTIMIZATIONFLAGS_H
#define CLANG_CIR_OPTIMIZATIONFLAGS_H

#include "llvm/ADT/BitmaskEnum.h"

namespace cir {

LLVM_ENABLE_BITMASK_ENUMS_IN_NAMESPACE();

/// Optional optimizations of the CIR pipelines, one bit each. Clang enables
/// them at -O1 and up, minus the ones whose -fclangir-* flag is off.
enum class OptimizationFlags : unsigned {
  None = 0,
  /// Promote scalar stack slots of flat CIR to SSA values (cir-mem2reg).
  Mem2Reg = 1 << 0,
  /// Merge blocks of the LLVM dialect after conversion (llvm-simplify-cfg).
  SimplifyCFG = 1 << 1,
  All = Mem2Reg | SimplifyCFG,
  LLVM_MARK_AS_BITMASK_ENUM(/*LargestValue=*/SimplifyCFG)
};

} // namespace cir

#endif // CLANG_CIR_OPTIMIZATIONFLAGS_H
