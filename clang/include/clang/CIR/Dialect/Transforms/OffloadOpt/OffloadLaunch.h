//===- OffloadLaunch.h - Helpers for cir.offload.launch ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Queries on a linked offload container, shared by the passes that run between
// cir-offload-raise and cir-offload-lower.
//
// A kernel with `nested` visibility is closed: every launch of it is a
// cir.offload.launch in the container. The raise pass sets it; nothing else is
// needed to answer "are all launches visible".
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_CIR_DIALECT_TRANSFORMS_OFFLOADOPT_OFFLOADLAUNCH_H
#define LLVM_CLANG_CIR_DIALECT_TRANSFORMS_OFFLOADOPT_OFFLOADLAUNCH_H

#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallVector.h"

namespace cir {

// x, y and z of a dim3, or null components if not traced.
struct Dim3 {
  mlir::Value x, y, z;
  bool isTraced() const { return x && y && z; }
};

// The values a dim3 was constructed with: the loaded record is followed back
// to its stack slot and the constructor call (or inlined field stores).
Dim3 traceDim3(mlir::Value dim);

// The kernels `launch` runs, one per device module. Empty if any reference
// does not resolve.
llvm::SmallVector<cir::FuncOp> getLaunchedKernels(cir::OffloadLaunchOp launch);

// Launches in `container`, grouped by kernel name, in IR order.
llvm::MapVector<mlir::StringAttr, llvm::SmallVector<cir::OffloadLaunchOp>>
collectLaunches(mlir::ModuleOp container);

// Whether every launch of `kernel` is a cir.offload.launch in its container.
inline bool isClosedKernel(cir::FuncOp kernel) { return kernel.isNested(); }

} // namespace cir

#endif // LLVM_CLANG_CIR_DIALECT_TRANSFORMS_OFFLOADOPT_OFFLOADLAUNCH_H
