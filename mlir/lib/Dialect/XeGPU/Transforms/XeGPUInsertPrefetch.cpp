//===- XeGPUInsertPrefetch.cpp - Insert prefetch_nd for loop loads -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Prefetches the tiles read by xegpu.load_nd ops inside an scf.for loop a
// user-chosen number of iterations ahead. The distance is given by the
// discardable attribute `xegpu.prefetch_distance` on the loop, optionally
// overridden per load_nd.
//
//===----------------------------------------------------------------------===//

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/XeGPU/IR/XeGPU.h"
#include "mlir/Dialect/XeGPU/Transforms/Passes.h"
#include "mlir/Dialect/XeGPU/Transforms/XeGPULayoutImpl.h"
#include "mlir/Dialect/XeGPU/Utils/XeGPUUtils.h"
#include "mlir/Dialect/XeGPU/uArch/uArchCommon.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/Debug.h"

namespace mlir {
namespace xegpu {
#define GEN_PASS_DEF_XEGPUINSERTPREFETCH
#include "mlir/Dialect/XeGPU/Transforms/Passes.h.inc"
} // namespace xegpu
} // namespace mlir

#define DEBUG_TYPE "xegpu-insert-prefetch"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")

using namespace mlir;

static constexpr llvm::StringLiteral kPrefetchDistanceAttr =
    "xegpu.prefetch_distance";

/// Returns the prefetch distance attached to `op`, if any.
static std::optional<int64_t> getPrefetchDistance(Operation *op) {
  if (auto attr = op->getAttrOfType<IntegerAttr>(kPrefetchDistanceAttr))
    return attr.getInt();
  return std::nullopt;
}

/// Secondary induction variables of `forOp`: iter_args whose yielded value is
/// `iter_arg + inc` with `inc` defined outside the loop. Maps each such
/// iter_arg to its increment.
static DenseMap<Value, Value> findSecondaryIVs(scf::ForOp forOp,
                                               DominanceInfo &dom) {
  DenseMap<Value, Value> ivs;
  auto yield = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
  for (auto [arg, yielded] :
       llvm::zip_equal(forOp.getRegionIterArgs(), yield.getOperands())) {
    auto add = yielded.getDefiningOp<arith::AddIOp>();
    if (!add)
      continue;
    Value other;
    if (add.getLhs() == arg)
      other = add.getRhs();
    else if (add.getRhs() == arg)
      other = add.getLhs();
    if (other && dom.properlyDominates(other, forOp))
      ivs[arg] = other;
  }
  return ivs;
}

namespace {
/// Offset computation of one load_nd, in a form that can be replayed for any
/// iteration.
struct PrefetchCandidate {
  xegpu::LoadNdOp load;
  xegpu::CreateNdDescOp desc;
  int64_t distance;
  /// Loop-body ops computing the dynamic offsets, in topological order.
  SetVector<Operation *> slice;
  /// Induction variables (primary or secondary) the offsets depend on.
  SmallVector<Value> ivs;
};
} // namespace

/// Returns false if the target is known and its 2D block prefetch cannot
/// cover the tile read by `load`, e.g. a tile narrower than the minimum block
/// width. Uses the same layout selection as layout propagation, so a prefetch
/// is only inserted when propagation will be able to give it a layout.
static bool isPrefetchable(xegpu::LoadNdOp load) {
  std::optional<std::string> chip = xegpu::getChipStr(load);
  const xegpu::uArch::uArch *uArch =
      chip ? xegpu::uArch::getUArch(*chip) : nullptr;
  if (!uArch)
    return true;
  xegpu::TensorDescType tdescTy = load.getTensorDescType().dropLayouts();
  // The block shape alone, independent of how the tile is split.
  if (!xegpu::setupPrefetchNdAnchorLayout(xegpu::LayoutKind::InstData, tdescTy,
                                          /*numSg=*/0, uArch))
    return false;
  // The subgroup count comes from known_block_size, as in layout propagation.
  FailureOr<int64_t> numSg =
      xegpu::getNumSubgroupsFromBlockSize(load, uArch->getSubgroupSize());
  if (failed(numSg))
    return true;
  return xegpu::setupPrefetchNdAnchorLayout(xegpu::LayoutKind::Subgroup,
                                            tdescTy, *numSg, uArch) != nullptr;
}

/// Checks whether the offsets of `load` can be recomputed for an arbitrary
/// iteration and fills `cand` if so.
static bool analyzeLoad(scf::ForOp forOp, xegpu::LoadNdOp load,
                        const DenseMap<Value, Value> &secondaryIVs,
                        DominanceInfo &dom, PrefetchCandidate &cand) {
  if (load.getMixedOffsets().empty()) {
    LLVM_DEBUG(DBGS() << "skip, load has no offsets: " << load << "\n");
    return false;
  }
  auto desc = load.getTensorDesc().getDefiningOp<xegpu::CreateNdDescOp>();
  if (!desc || !dom.properlyDominates(desc.getResult(), forOp)) {
    LLVM_DEBUG(DBGS() << "skip, descriptor is not a loop-invariant "
                         "create_nd_tdesc: "
                      << load << "\n");
    return false;
  }

  if (!isPrefetchable(load)) {
    LLVM_DEBUG(DBGS() << "skip, tile cannot be block prefetched: " << load
                      << "\n");
    return false;
  }

  // Collect the loop-body ops the dynamic offsets are computed from, in
  // topological order. The slice stops at block arguments (the induction
  // variable and iter_args) and at values defined outside the loop body.
  Block *body = forOp.getBody();
  BackwardSliceOptions options;
  options.inclusive = true;
  options.omitBlockArguments = true;
  options.filter = [&](Operation *op) { return op->getBlock() == body; };
  SetVector<Operation *> slice;
  for (Value offset : load.getOffsets())
    if (failed(getBackwardSlice(offset, &slice, options)))
      return false;

  // Every leaf of the offset computation must be the induction variable, a
  // secondary induction variable, a value from the slice, or loop invariant.
  auto isReplayable = [&](Value v) {
    if (v == forOp.getInductionVar() || secondaryIVs.contains(v))
      return true;
    if (Operation *def = v.getDefiningOp(); def && slice.contains(def))
      return true;
    return dom.properlyDominates(v, forOp);
  };
  for (Operation *op : slice) {
    if (!isPure(op) || op->getNumRegions() != 0 ||
        !llvm::all_of(op->getOperands(), isReplayable)) {
      LLVM_DEBUG(DBGS() << "skip, offset computation not replayable: " << *op
                        << "\n");
      return false;
    }
  }
  if (!llvm::all_of(load.getOffsets(), isReplayable))
    return false;

  SetVector<Value> ivs;
  auto collectIVs = [&](ValueRange values) {
    for (Value v : values)
      if (v == forOp.getInductionVar() || secondaryIVs.contains(v))
        ivs.insert(v);
  };
  collectIVs(load.getOffsets());
  for (Operation *op : slice)
    collectIVs(op->getOperands());

  cand.load = load;
  cand.desc = desc;
  cand.ivs = ivs.takeVector();
  cand.slice = std::move(slice);
  return true;
}

/// Returns `base + k * inc`. Folds to a single constant when `base` and `inc`
/// are constants.
static Value advance(OpBuilder &b, Location loc, Value base, Value inc,
                     int64_t k) {
  if (k == 0)
    return base;
  Type ty = base.getType();
  std::optional<int64_t> cBase = getConstantIntValue(base);
  std::optional<int64_t> cInc = getConstantIntValue(inc);
  auto makeConst = [&](int64_t v) -> Value {
    return arith::ConstantOp::create(b, loc, ty, b.getIntegerAttr(ty, v));
  };
  if (cBase && cInc)
    return makeConst(*cBase + k * *cInc);
  Value scaled = cInc     ? makeConst(k * *cInc)
                 : k == 1 ? inc
                          : arith::MulIOp::create(b, loc, makeConst(k), inc);
  return arith::AddIOp::create(b, loc, base, scaled);
}

namespace {
/// Values of the (primary and secondary) induction variables at one
/// iteration, materialized on first use so loads that do not depend on an
/// induction variable do not get dead address arithmetic.
class IterationValues {
public:
  /// `bases` maps every induction variable to the value it is advanced from,
  /// `incs` to its per-iteration increment.
  IterationValues(OpBuilder &b, Location loc, DenseMap<Value, Value> bases,
                  DenseMap<Value, Value> incs, int64_t k)
      : b(b), loc(loc), bases(std::move(bases)), incs(std::move(incs)), k(k) {}

  void mapInto(IRMapping &mapping, ArrayRef<Value> ivs) {
    for (Value iv : ivs) {
      Value &v = cache[iv];
      if (!v)
        v = advance(b, loc, bases.lookup(iv), incs.lookup(iv), k);
      mapping.map(iv, v);
    }
  }

private:
  OpBuilder &b;
  Location loc;
  DenseMap<Value, Value> bases, incs, cache;
  int64_t k;
};
} // namespace

/// Emits a prefetch_nd for `cand` with its induction variables taken from
/// `iteration`.
static void emitPrefetch(OpBuilder &b, PrefetchCandidate &cand,
                         Value prefetchDesc, IterationValues &iteration) {
  IRMapping mapping;
  iteration.mapInto(mapping, cand.ivs);
  for (Operation *op : cand.slice)
    b.clone(*op, mapping);

  SmallVector<Value> dynOffsets =
      llvm::map_to_vector(cand.load.getOffsets(),
                          [&](Value v) { return mapping.lookupOrDefault(v); });
  SmallVector<OpFoldResult> offsets =
      getMixedValues(cand.load.getConstOffsets(), dynOffsets, b.getContext());
  auto cached =
      xegpu::CachePolicyAttr::get(b.getContext(), xegpu::CachePolicy::CACHED);
  xegpu::PrefetchNdOp::create(b, cand.load.getLoc(), prefetchDesc, offsets,
                              cached, cached, cached, /*layout=*/nullptr);
}

static void insertPrefetches(scf::ForOp forOp, DominanceInfo &dom) {
  std::optional<int64_t> loopDistance = getPrefetchDistance(forOp);
  forOp->removeAttr(kPrefetchDistanceAttr);

  DenseMap<Value, Value> secondaryIVs = findSecondaryIVs(forOp, dom);

  SmallVector<PrefetchCandidate> candidates;
  for (auto load : forOp.getBody()->getOps<xegpu::LoadNdOp>()) {
    std::optional<int64_t> distance = getPrefetchDistance(load);
    load->removeAttr(kPrefetchDistanceAttr);
    if (!distance)
      distance = loopDistance;
    if (!distance || *distance <= 0)
      continue;
    PrefetchCandidate cand;
    if (!analyzeLoad(forOp, load, secondaryIVs, dom, cand))
      continue;
    cand.distance = *distance;
    candidates.push_back(std::move(cand));
  }
  if (candidates.empty())
    return;

  Location loc = forOp.getLoc();
  OpBuilder b(forOp);

  // Every induction variable with its increment, its value on loop entry, and
  // its value in the current iteration.
  DenseMap<Value, Value> incs = secondaryIVs;
  incs[forOp.getInductionVar()] = forOp.getStep();
  DenseMap<Value, Value> entryValues, bodyValues;
  entryValues[forOp.getInductionVar()] = forOp.getLowerBound();
  bodyValues[forOp.getInductionVar()] = forOp.getInductionVar();
  for (auto [arg, init] :
       llvm::zip_equal(forOp.getRegionIterArgs(), forOp.getInitArgs())) {
    if (!secondaryIVs.contains(arg))
      continue;
    entryValues[arg] = init;
    bodyValues[arg] = arg;
  }

  // A separate descriptor without layout per prefetched load, so layout
  // propagation can give the prefetch its own layout instead of the load's.
  SmallVector<Value> prefetchDescs;
  for (PrefetchCandidate &cand : candidates) {
    auto desc = cast<xegpu::CreateNdDescOp>(b.clone(*cand.desc.getOperation()));
    desc.getResult().setType(cand.desc.getType().dropLayouts());
    prefetchDescs.push_back(desc.getResult());
  }

  // Prologue: iterations 0 .. distance-1, iteration by iteration. With a
  // static trip count, iterations the loop does not execute are not
  // prefetched.
  int64_t maxDistance = 0;
  for (PrefetchCandidate &cand : candidates)
    maxDistance = std::max(maxDistance, cand.distance);
  if (std::optional<APInt> tripCount = forOp.getStaticTripCount())
    maxDistance = std::min<uint64_t>(maxDistance, tripCount->getZExtValue());
  for (int64_t j = 0; j < maxDistance; ++j) {
    IterationValues iteration(b, loc, entryValues, incs, j);
    for (auto [cand, desc] : llvm::zip_equal(candidates, prefetchDescs))
      if (j < cand.distance)
        emitPrefetch(b, cand, desc, iteration);
  }

  // Steady state: iteration `iv + distance`, right before the load. Loads are
  // visited in program order, so values materialized for one load dominate
  // the later loads that reuse them.
  DenseMap<int64_t, std::unique_ptr<IterationValues>> ahead;
  for (auto [cand, desc] : llvm::zip_equal(candidates, prefetchDescs)) {
    b.setInsertionPoint(cand.load);
    auto &iteration = ahead[cand.distance];
    if (!iteration)
      iteration = std::make_unique<IterationValues>(b, loc, bodyValues, incs,
                                                    cand.distance);
    emitPrefetch(b, cand, desc, *iteration);
  }
}

namespace {
struct XeGPUInsertPrefetchPass final
    : public xegpu::impl::XeGPUInsertPrefetchBase<XeGPUInsertPrefetchPass> {
  void runOnOperation() override {
    SmallVector<scf::ForOp> loops;
    getOperation()->walk([&](scf::ForOp forOp) {
      if (forOp->hasAttr(kPrefetchDistanceAttr) ||
          llvm::any_of(
              forOp.getBody()->getOps<xegpu::LoadNdOp>(),
              [](auto load) { return load->hasAttr(kPrefetchDistanceAttr); }))
        loops.push_back(forOp);
    });
    DominanceInfo dom(getOperation());
    for (scf::ForOp forOp : loops)
      insertPrefetches(forOp, dom);
  }
};
} // namespace
