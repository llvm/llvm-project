//===- DoConcurrentForwarding.cpp -- forward values within an iteration ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "flang/Optimizer/Transforms/DoConcurrentForwarding.h"
#include "flang/Optimizer/Analysis/AliasAnalysis.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace {
// What one iteration of a `do concurrent` loop is known to hold in memory at
// the current point of its body, and the address computations seen so far.
struct IterationState {
  // `addr` holds `value`: `value` was the last value stored to `addr` or
  // loaded from it, and nothing since may have written `addr`.
  struct KnownContent {
    mlir::Value addr;
    mlir::Value value;
  };

  llvm::SmallVector<KnownContent> contents;
  // Ops without memory effects seen so far. A later op equivalent to one of
  // them is replaced by it. This makes an address that the body computes
  // several times, e.g. `scratch(l)` from separate loads of `l`, one SSA
  // value, so loads and stores of the same address can be matched by
  // comparing their address operands.
  llvm::SmallVector<mlir::Operation *> pureOps;
};

// Forwards stored values within one iteration of a `do concurrent` loop.
//
// A load whose value is known from earlier in the iteration is replaced by
// that value, so the iteration no longer reads the location back. A load of a
// value already loaded earlier in the iteration is replaced too, so that an
// address computed from it (e.g. from an index read from an array, or from an
// allocatable's descriptor) is recognized as the same address.
//
// For example, with `l` local and `scratch` shared:
//
//   do concurrent (i = 1:n) local(l)
//     l = land(i)
//     scratch(l) = val(i)
//     flux(i) = scratch(l)
//   end do
//
// the body
//
//   fir.store %land_i to %l
//   %l1 = fir.load %l
//   %p1 = fir.array_coor %scratch(%shape) %l1
//   fir.store %val_i to %p1
//   %l2 = fir.load %l
//   %p2 = fir.array_coor %scratch(%shape) %l2
//   %s = fir.load %p2
//   fir.store %s to %flux_i
//
// becomes
//
//   fir.store %land_i to %l
//   %p1 = fir.array_coor %scratch(%shape) %land_i
//   fir.store %val_i to %p1
//   fir.store %val_i to %flux_i
//
// TODO Nothing here is specific to `do concurrent`: expose the forwarding as
// a FIR utility that takes a region, with forwardStoredValuesInDoConcurrent
// as a wrapper around it. It could then also back a general FIR forwarding
// pass in place of fir-memref-dataflow-opt.
class IterationLocalForwarding {
public:
  IterationLocalForwarding(fir::DoConcurrentOp doConcurrent,
                           mlir::RewriterBase &rewriter)
      : loop(mlir::cast<fir::DoConcurrentLoopOp>(
            doConcurrent.getRegion().back().getTerminator())),
        rewriter(rewriter) {}

  void run() { forwardInBlock(*loop.getBody(), IterationState{}); }

private:
  // Forwards within `block`, starting from `state`, and returns what is known
  // at its end.
  IterationState forwardInBlock(mlir::Block &block, IterationState state) {
    for (mlir::Operation &op : llvm::make_early_inc_range(block))
      forwardInOp(&op, state);
    return state;
  }

  void forwardInOp(mlir::Operation *op, IterationState &state) {
    // An op without memory effects computes its results from its operands
    // and attributes only, so an equivalent op seen earlier, which dominates
    // this one, computes the same values.
    if (op->getNumRegions() == 0 && op->getNumResults() > 0 &&
        mlir::isMemoryEffectFree(op)) {
      for (mlir::Operation *prev : state.pureOps) {
        if (mlir::OperationEquivalence::isEquivalentTo(
                prev, op, mlir::OperationEquivalence::IgnoreLocations)) {
          rewriter.replaceOp(op, prev->getResults());
          return;
        }
      }
      state.pureOps.push_back(op);
      return;
    }

    if (auto load = mlir::dyn_cast<fir::LoadOp>(op)) {
      mlir::Value addr = load.getMemref();
      if (fir::isa_volatile_type(addr.getType()))
        return;
      for (auto &[knownAddr, knownValue] : state.contents) {
        if (knownAddr == addr && knownValue.getType() == load.getType()) {
          rewriter.replaceOp(load, knownValue);
          return;
        }
      }
      state.contents.push_back({addr, load.getResult()});
      return;
    }

    // Any other op may write memory: drop what it may overwrite.
    llvm::erase_if(state.contents, [&](const IterationState::KnownContent &c) {
      return aa.getModRef(op, c.addr).isMod();
    });

    if (auto store = mlir::dyn_cast<fir::StoreOp>(op)) {
      mlir::Value addr = store.getMemref();
      if (!fir::isa_volatile_type(addr.getType()))
        state.contents.push_back({addr, store.getValue()});
      return;
    }

    // An hlfir.assign of a value of trivial type to a reference of that type
    // only stores the value, like a fir.store.
    if (auto assign = mlir::dyn_cast<hlfir::AssignOp>(op)) {
      mlir::Value addr = assign.getLhs();
      mlir::Type valueType = assign.getRhs().getType();
      if (fir::isa_trivial(valueType) &&
          addr.getType() == fir::ReferenceType::get(valueType) &&
          !assign.isTemporaryLHS())
        state.contents.push_back({addr, assign.getRhs()});
      return;
    }

    // What is still known now is not written anywhere inside `op`, so it
    // holds at the start of each of its regions, however often they run.
    // The entry block of each region starts from it: no branch can lead to
    // it, so control reaches it only from `op`. Another block of the region
    // may be reached through branches from blocks that write memory, and what
    // it holds at its start is not known without a data-flow analysis, so it
    // starts with no known contents. Its ops without memory effects can still
    // be merged with those before `op` and those of the entry block, which
    // dominate it. Nothing learned inside a region is kept after `op`.
    if (op->getNumRegions() != 0 &&
        !op->hasTrait<mlir::OpTrait::IsIsolatedFromAbove>()) {
      for (mlir::Region &region : op->getRegions()) {
        if (region.empty())
          continue;
        IterationState otherBlockState;
        otherBlockState.pureOps = forwardInBlock(region.front(), state).pureOps;
        for (mlir::Block &block : llvm::drop_begin(region))
          forwardInBlock(block, otherBlockState);
      }
    }
  }

  fir::DoConcurrentLoopOp loop;
  mlir::RewriterBase &rewriter;
  fir::AliasAnalysis aa;
};
} // namespace

void fir::forwardStoredValuesInDoConcurrent(fir::DoConcurrentOp doConcurrent,
                                            mlir::RewriterBase &rewriter) {
  IterationLocalForwarding(doConcurrent, rewriter).run();
}
