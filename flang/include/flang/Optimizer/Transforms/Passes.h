//===-- Optimizer/Transforms/Passes.h ---------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef FORTRAN_OPTIMIZER_TRANSFORMS_PASSES_H
#define FORTRAN_OPTIMIZER_TRANSFORMS_PASSES_H

#include "flang/Optimizer/Support/AllocationPolicy.h"
#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include <memory>
#include <utility>

namespace mlir {
class IRMapping;
class GreedyRewriteConfig;
class Operation;
class Pass;
class Region;
class ModuleOp;
} // namespace mlir

namespace fir {

/// Controls hoisting of invariant ops from nested regions (e.g. scf.if
/// within loops) in the flang-licm pass.
enum class LICMNestedHoistingMode {
  None,       ///< Do not hoist from nested regions.
  Cheap,      ///< Only hoist cheap ops like fir.convert.
  Aggressive, ///< Hoist all safe invariant ops.
};

} // namespace fir

//===----------------------------------------------------------------------===//
// Passes defined in Passes.td
//===----------------------------------------------------------------------===//

#define GEN_PASS_DECL

#include "flang/Optimizer/Transforms/Passes.h.inc"

namespace fir {

/// Create the allocation-placement pass with the given options and a hook that
/// can override the thresholds per allocation (e.g. for device routines or
/// parallel regions). This complements the tablegen-generated overloads.
std::unique_ptr<mlir::Pass>
createAllocationPlacement(const AllocationPlacementOptions &options,
                          AllocationPlacementHook placementHook);

std::unique_ptr<mlir::Pass> createAffineDemotionPass();
std::unique_ptr<mlir::Pass> createMemDataFlowOptPass();
std::unique_ptr<mlir::Pass> createPromoteToAffinePass();
std::unique_ptr<mlir::Pass>
createAddDebugInfoPass(fir::AddDebugInfoOptions options = {});

std::unique_ptr<mlir::Pass> createAnnotateConstantOperandsPass();
std::unique_ptr<mlir::Pass> createAlgebraicSimplificationPass();
std::unique_ptr<mlir::Pass>
createAlgebraicSimplificationPass(const mlir::GreedyRewriteConfig &config,
                                  bool keepNegativeComplexPowi = true);

std::unique_ptr<mlir::Pass> createVScaleAttrPass();
std::unique_ptr<mlir::Pass>
createVScaleAttrPass(std::pair<unsigned, unsigned> vscaleAttr);

/// Collect canonicalization patterns from loaded dialects and registered ops.
/// When includeCFPatterns is false, omit both dialect-wide and operation-level
/// registrations from the ControlFlow dialect to preserve statement-entry
/// branches after CFG lowering. Other dialects' patterns and folding hooks may
/// still modify control flow. shouldCollect can exclude additional operations.
void populateCanonicalizationPatterns(
    mlir::RewritePatternSet &patterns, bool includeCFPatterns,
    llvm::function_ref<bool(mlir::RegisteredOperationName)> shouldCollect = {});

void populateFIRToSCFRewrites(mlir::RewritePatternSet &patterns,
                              bool parallelUnordered = false,
                              bool setNSW = true);

void populateCfgConversionRewrites(mlir::RewritePatternSet &patterns,
                                   bool forceLoopToExecuteOnce = false,
                                   bool setNSW = true);

void populateSimplifyFIROperationsPatterns(mlir::RewritePatternSet &patterns,
                                           bool preferInlineImplementation);

} // namespace fir

// declarative passes
#define GEN_PASS_REGISTRATION
#include "flang/Optimizer/Transforms/Passes.h.inc"

#endif // FORTRAN_OPTIMIZER_TRANSFORMS_PASSES_H
