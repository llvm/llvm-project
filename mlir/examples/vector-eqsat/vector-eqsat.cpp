//===- vector-eqsat.cpp - Rank-two transpose exploration ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "llvm/ADT/DenseMap.h"
#include <optional>

using namespace mlir;

namespace {
using Id = unsigned;
using Add = std::pair<Id, Id>;

// Every class i contains transpose(i ^ 1). Store the other alternatives
// explicitly. Pairing classes implements T(T(x)) = x by construction.
struct Class {
  Location loc;
  Value input;
  std::optional<Add> add;
};

enum Choice { Unused, Direct, Transpose };
using Plan = SmallVector<Choice>;
constexpr unsigned transposeCost = 10;
constexpr unsigned addCost = 1;

struct Graph {
  SmallVector<Class> classes;
  llvm::DenseMap<Add, Id> sums;
  SmallVector<Id> roots;
  Plan best;
  unsigned bestCost = 0;
  unsigned budget = 50000;

  // Saturate T(a + b) = T(a) + T(b) as each sum is interned. Children
  // already have stable IDs, so no congruence rebuild is needed.
  Id intern(Add args, Location loc) {
    auto it = sums.find(args);
    if (it != sums.end())
      return it->second;
    Id id = classes.size();
    Add flipped{args.first ^ 1, args.second ^ 1};
    classes.push_back({loc, {}, args});
    classes.push_back({loc, {}, flipped});
    sums[args] = id;
    sums[flipped] = id + 1;
    return id;
  }

  bool import(func::FuncOp func) {
    if (!llvm::hasSingleElement(func.getBody()))
      return false;
    Block &block = func.front();
    auto ret = dyn_cast<func::ReturnOp>(block.getTerminator());
    if (!ret || ret.getNumOperands() > 128 || block.getNumArguments() > 64)
      return false;

    llvm::DenseMap<Value, Id> ids;
    for (Value arg : block.getArguments()) {
      auto type = dyn_cast<VectorType>(arg.getType());
      if (!type || type.getRank() != 2 || type.isScalable() ||
          !type.getElementType().isInteger(32))
        return false;
      ids[arg] = classes.size();
      classes.push_back({arg.getLoc(), arg, std::nullopt});
      classes.push_back({arg.getLoc(), {}, std::nullopt});
    }
    unsigned opCount = 0;
    for (Operation &op : block.without_terminator()) {
      if (++opCount > 128 || !op.getDiscardableAttrs().empty())
        return false;
      if (auto t = dyn_cast<vector::TransposeOp>(op)) {
        if (t.getPermutation() != ArrayRef<int64_t>({1, 0}))
          return false;
        ids[t.getResult()] = ids.lookup(t.getVector()) ^ 1;
        bestCost += transposeCost;
      } else if (auto add = dyn_cast<arith::AddIOp>(op)) {
        if (add.getOverflowFlags() != arith::IntegerOverflowFlags::none)
          return false;
        ids[add.getResult()] = intern(
            {ids.lookup(add.getLhs()), ids.lookup(add.getRhs())}, op.getLoc());
        bestCost += addCost;
      } else {
        return false;
      }
    }
    for (Value v : ret.getOperands())
      roots.push_back(ids.lookup(v));
    return classes.size() <= 128;
  }

  // Expand each demanded class once across all roots. A pair's only possible
  // cycle is choosing both transpose edges. All add edges go to older pairs.
  void search(SmallVector<Id> pending, Plan &plan, unsigned cost) {
    if (cost >= bestCost || !budget)
      return;
    --budget;
    while (!pending.empty() && plan[pending.back()] != Unused)
      pending.pop_back();
    if (pending.empty()) {
      bestCost = cost;
      best = plan;
      return;
    }
    Id id = pending.pop_back_val();
    const Class &c = classes[id];
    plan[id] = Direct;
    if (c.input) {
      search(pending, plan, cost);
    } else if (c.add) {
      pending.push_back(c.add->first);
      pending.push_back(c.add->second);
      search(pending, plan, cost + addCost);
      pending.pop_back();
      pending.pop_back();
    }
    if (!c.input && plan[id ^ 1] != Transpose) {
      plan[id] = Transpose;
      pending.push_back(id ^ 1);
      search(std::move(pending), plan, cost + transposeCost);
    }
    plan[id] = Unused;
  }

  void optimize(func::FuncOp func) {
    if (!import(func))
      return;
    Plan plan(classes.size(), Unused);
    search(roots, plan, 0);
    if (best.empty())
      return;

    Block &block = func.front();
    Operation *ret = block.getTerminator();
    SmallVector<Operation *> old;
    for (Operation &op : block.without_terminator())
      old.push_back(&op);
    OpBuilder builder(ret);
    SmallVector<Value> values(classes.size());
    auto emit = [&](auto &self, Id id) -> Value {
      if (values[id])
        return values[id];
      const Class &c = classes[id];
      if (best[id] == Transpose) {
        values[id] = builder.create<vector::TransposeOp>(
            c.loc, self(self, id ^ 1), ArrayRef<int64_t>({1, 0}));
      } else if (c.input) {
        values[id] = c.input;
      } else {
        Value lhs = self(self, c.add->first);
        Value rhs = self(self, c.add->second);
        values[id] = builder.create<arith::AddIOp>(c.loc, lhs, rhs);
      }
      return values[id];
    };
    for (auto [i, root] : llvm::enumerate(roots))
      ret->setOperand(i, emit(emit, root));
    for (Operation *op : llvm::reverse(old))
      op->erase();
  }
};

struct VectorEqSat : PassWrapper<VectorEqSat, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VectorEqSat)
  StringRef getArgument() const override { return "vector-eqsat"; }
  StringRef getDescription() const override {
    return "Explore transpose placement across rank-two integer additions";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, vector::VectorDialect>();
  }
  void runOnOperation() override { Graph().optimize(getOperation()); }
};
} // namespace

int main(int argc, char **argv) {
  PassRegistration<VectorEqSat>();
  DialectRegistry registry;
  registry
      .insert<func::FuncDialect, arith::ArithDialect, vector::VectorDialect>();
  return asMainReturnCode(MlirOptMain(argc, argv, "Vector EqSat\n", registry));
}
