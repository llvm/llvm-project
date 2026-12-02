//===- AttachDeclareScope.cpp ---------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A fir.dummy_scope is the SSA identity of one runtime instance of a
// procedure. The declarations of dummy arguments refer to it explicitly via
// their dummy_scope operand. The other declarations (local variables,
// ASSOCIATE names, compiler temporaries, ...) do not, so after inlining the
// optimizer cannot tell which procedure instance owns them. Guessing it from
// the position of the declaration relative to the fir.dummy_scope operations is
// wrong, e.g. for an ASSOCIATE name that follows an inlined call: it would be
// attributed to the inlined callee.
//
// This pass makes the ownership explicit. In a function that has not been
// inlined into yet (i.e. it has exactly one fir.dummy_scope), it sets the
// scope operand of every [hl]fir.declare that does not have the dummy_scope
// operand to the fir.dummy_scope of the function. When the function is later
// inlined into another one, the scope is remapped together with the
// fir.dummy_scope operation, and the declarations keep belonging to the right
// procedure instance regardless of where they end up.
//
// The pass has to run before any transformation that inlines functions.
//
//===----------------------------------------------------------------------===//

#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "flang/Optimizer/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Pass/Pass.h"

namespace fir {
#define GEN_PASS_DEF_ATTACHDECLARESCOPE
#include "flang/Optimizer/Transforms/Passes.h.inc"
} // namespace fir

#define DEBUG_TYPE "fir-attach-declare-scope"

namespace {

/// Return true if a value defined outside of \p parent may not be used inside
/// of it. These operations are outlined to separate functions or to device
/// code by later passes, and such a pass would have to capture or clone the
/// abstract !fir.dscope value. The declarations nested in them keep
/// no explicit scope, i.e. their owner is unknown to the optimizer.
bool isScopeBoundary(mlir::Operation *parent) {
  if (parent->hasTrait<mlir::OpTrait::IsIsolatedFromAbove>())
    return true;
  if (mlir::isa<fir::DoConcurrentOp, fir::DoConcurrentLoopOp>(parent))
    return true;
  llvm::StringRef dialect = parent->getName().getDialectNamespace();
  return dialect == "omp" || dialect == "acc" || dialect == "cuf" ||
         dialect == "gpu";
}

/// Return true if the scope of \p func can be used by the declaration \p op.
bool canUseFunctionScope(mlir::Operation *op, mlir::func::FuncOp func) {
  for (mlir::Operation *parent = op->getParentOp();
       parent && parent != func.getOperation(); parent = parent->getParentOp())
    if (isScopeBoundary(parent))
      return false;
  return true;
}

class AttachDeclareScopePass
    : public fir::impl::AttachDeclareScopeBase<AttachDeclareScopePass> {
public:
  void runOnOperation() override {
    mlir::func::FuncOp func = getOperation();
    if (func.isExternal())
      return;

    // Only a function that has not been inlined into has a single scope that
    // owns all the declarations that are not dummy arguments.
    fir::DummyScopeOp scopeOp;
    unsigned numScopes = 0;
    func.walk([&](fir::DummyScopeOp op) {
      if (numScopes++ == 0)
        scopeOp = op;
    });
    if (numScopes != 1)
      return;

    mlir::DominanceInfo &domInfo = getAnalysis<mlir::DominanceInfo>();
    mlir::Value scope = scopeOp.getResult();

    auto attach = [&](auto declareOp) {
      if (declareOp.getDummyScope() || declareOp.getScope())
        return;
      if (!canUseFunctionScope(declareOp, func) ||
          !domInfo.dominates(scopeOp.getOperation(), declareOp.getOperation()))
        return;
      LLVM_DEBUG(llvm::dbgs() << "Attaching scope to " << declareOp << "\n");
      declareOp.getScopeMutable().assign(scope);
    };
    func.walk([&](mlir::Operation *op) {
      if (auto declareOp = mlir::dyn_cast<hlfir::DeclareOp>(op))
        attach(declareOp);
      else if (auto declareOp = mlir::dyn_cast<fir::DeclareOp>(op))
        attach(declareOp);
    });

    // Only operands have changed, the CFG and the dominance are intact.
    markAllAnalysesPreserved();
  }
};

} // namespace
