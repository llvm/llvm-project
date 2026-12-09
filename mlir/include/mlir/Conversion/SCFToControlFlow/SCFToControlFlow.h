//===- SCFToControlFlow.h - SCF to ControlFlow Pass entrypoint --*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_CONVERSION_SCFTOCONTROLFLOW_SCFTOCONTROLFLOW_H_
#define MLIR_CONVERSION_SCFTOCONTROLFLOW_SCFTOCONTROLFLOW_H_

#include <memory>

namespace mlir {
class Pass;
class RewritePatternSet;
} // namespace mlir

#define GEN_PASS_DECL_SCFTOCONTROLFLOWPASS
#include "mlir/Conversion/Passes.h.inc"

namespace mlir {
/// Collect a set of patterns to convert SCF operations to CFG branch-based
/// operations. `scf.loop` and `scf.if` operations whose branches exit an
/// enclosing `scf.loop` (`scf.break`/`scf.continue`) must be converted
/// together: the `scf.if` lowering leaves the exits in place and the `scf.loop`
/// lowering rewrites them, so both must be marked illegal by the conversion
/// target.
void populateSCFToControlFlowConversionPatterns(RewritePatternSet &patterns);
} // namespace mlir

#endif // MLIR_CONVERSION_SCFTOCONTROLFLOW_SCFTOCONTROLFLOW_H_
