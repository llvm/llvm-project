//===- TestAffineWalk.cpp - Pass to test affine walks
//----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

namespace {
/// A test pass for verifying walk interrupts.
struct TestAffineWalk
    : public PassWrapper<TestAffineWalk, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestAffineWalk)

  void runOnOperation() override;
  StringRef getArgument() const final { return "test-affine-walk"; }
  StringRef getDescription() const final { return "Test affine walk method."; }
};

/// A test pass for verifying AffineMap composition and simplification.
struct TestComposeAffineMaps
    : public PassWrapper<TestComposeAffineMaps,
                         InterfacePass<FunctionOpInterface>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestComposeAffineMaps)

  StringRef getArgument() const final { return "test-compose-affine-maps"; }
  StringRef getDescription() const final {
    return "Test AffineMap composition and simplification.";
  }

  void runOnOperation() override {
    FunctionOpInterface func = getOperation();
    if (!llvm::hasSingleElement(func.getFunctionBody()))
      return;

    SmallVector<AffineMap> maps;
    func.walk([&](Operation *op) {
      if (op->getName().getStringRef() == "test_affine_map") {
        AffineMap map =
            cast<AffineMapAttr>(op->getDiscardableAttr("affine_map"))
                .getValue();
        maps.push_back(map);
      }
    });
    if (maps.empty())
      return;

    AffineMap res;
    for (AffineMap map : llvm::reverse(maps))
      res = res ? res.compose(map) : map;

    std::string str;
    llvm::raw_string_ostream outs(str);
    simplifyAffineMap(res).print(outs << "\nComposed map: ");
    emitRemark(UnknownLoc::get(&getContext()), outs.str());
  }
};
} // namespace

/// Emits a remark for the first `map`'s result expression that contains a
/// mod expression.
static void checkMod(AffineMap map, Location loc) {
  for (AffineExpr e : map.getResults()) {
    e.walk([&](AffineExpr s) {
      if (s.getKind() == mlir::AffineExprKind::Mod) {
        emitRemark(loc, "mod expression: ");
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
  }
}

void TestAffineWalk::runOnOperation() {
  auto m = getOperation();
  // Test whether the walk is being correctly interrupted.
  m.walk([](Operation *op) {
    for (NamedAttribute attr : op->getDiscardableAttrDictionary().getValue()) {
      auto mapAttr = dyn_cast<AffineMapAttr>(attr.getValue());
      if (!mapAttr)
        return;
      checkMod(mapAttr.getAffineMap(), op->getLoc());
    }
  });
}

namespace mlir {
void registerTestAffineWalk() {
  PassRegistration<TestAffineWalk>();
  PassRegistration<TestComposeAffineMaps>();
}
} // namespace mlir
