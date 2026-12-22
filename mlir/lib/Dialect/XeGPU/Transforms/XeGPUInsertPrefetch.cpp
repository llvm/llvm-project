//===- XeGPUInsertPrefetch.cpp - Insert prefetch_nd for loop loads -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Prefetches the tiles read by xegpu.load_nd ops inside an scf.for loop a
// user-chosen number of iterations ahead. The discardable attribute
// `xegpu.prefetch`, a #xegpu.prefetch_policy, configures the prefetches on
// the loop. A load_nd may carry its own policy to override the loop's.
//
//===----------------------------------------------------------------------===//

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/XeGPU/IR/XeGPU.h"
#include "mlir/Dialect/XeGPU/Transforms/Passes.h"
#include "mlir/Dialect/XeGPU/Transforms/Transforms.h"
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

#define GEN_PASS_DEF_XEGPUINSERTPREFETCH
#include "mlir/Dialect/XeGPU/Transforms/Passes.h.inc"

#define DEBUG_TYPE "xegpu-insert-prefetch"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")

using namespace mlir;

static constexpr llvm::StringLiteral kPrefetchPolicyAttr = "xegpu.prefetch";

namespace {
/// The effective policy of one load: the loop's policy with the load's fields
/// applied on top.
struct PrefetchPolicy {
  /// Unset if neither the loop nor the load has a policy.
  std::optional<int64_t> distance;
  xegpu::PrefetchPlacement placement = xegpu::PrefetchPlacement::NearLoad;
  /// Workgroup layout of the prefetches. If null, layout propagation assigns
  /// one.
  xegpu::LayoutAttr layout;
};
} // namespace

/// Reads and removes the `xegpu.prefetch` attribute of `op` and applies its
/// fields on top of `policy`. Returns `policy` if the attribute is absent.
static FailureOr<PrefetchPolicy>
consumePrefetchPolicy(Operation *op, PrefetchPolicy policy = {}) {
  Attribute attr = op->removeAttr(kPrefetchPolicyAttr);
  if (!attr)
    return policy;
  auto explicitPolicy = dyn_cast<xegpu::PrefetchPolicyAttr>(attr);
  if (!explicitPolicy)
    return op->emitOpError() << "expected " << kPrefetchPolicyAttr
                             << " to be a #xegpu.prefetch_policy";
  if (isa<scf::ForOp>(op) && explicitPolicy.getLayout())
    return op->emitOpError() << "expected the " << kPrefetchPolicyAttr
                             << " layout on a load_nd, not on the loop";
  // Attaching a policy asks for prefetching, so its distance defaults to 1.
  if (std::optional<int64_t> distance = explicitPolicy.getDistance())
    policy.distance = distance;
  else if (!policy.distance)
    policy.distance = 1;
  policy.placement = explicitPolicy.getPlacement().value_or(policy.placement);
  policy.layout = explicitPolicy.getLayout();
  return policy;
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
    if (!arg.getType().isIntOrIndex())
      continue;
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
/// Offset computation of one load_nd, in a form that can be recomputed for
/// any iteration.
struct PrefetchCandidate {
  xegpu::LoadNdOp load;
  xegpu::CreateNdDescOp desc;
  /// Layout-free copy of `desc` that the prefetches use.
  Value prefetchDesc;
  PrefetchPolicy policy;
  /// If the policy layout covers fewer subgroups than execute the load, the
  /// `[start, end)` subgroup ids that issue the prefetches.
  std::optional<std::pair<int64_t, int64_t>> issuingSubgroups;
  /// Loop-body ops computing the dynamic offsets, in topological order.
  SetVector<Operation *> slice;
  /// Induction variables (primary or secondary) the offsets depend on.
  SmallVector<Value> ivs;
};
} // namespace

/// Returns the `[start, end)` ids of the subgroups that execute `op`: the
/// enclosing `sg_id_range` if there is one, otherwise all subgroups of the
/// kernel.
static std::pair<int64_t, int64_t> getExecutingSubgroups(Operation *op,
                                                         int64_t numSg) {
  if (xegpu::RangeAttr range = xegpu::getEnclosingSgIdRange(op))
    return {range.getStart().getInt(), range.getEnd().getInt()};
  return {0, numSg};
}

/// Checks whether the tile read by `load` can be block prefetched: with
/// `layout` if given, otherwise with a layout the target can infer. Returns
/// the reason if not, and an empty string otherwise. Sets `issuingSubgroups` if
/// `layout` covers only some of the executing subgroups.
static StringRef checkPrefetchable(
    xegpu::LoadNdOp load, xegpu::LayoutAttr layout,
    std::optional<std::pair<int64_t, int64_t>> &issuingSubgroups) {
  xegpu::TensorDescType tdescTy = load.getTensorDescType();
  if (tdescTy.getRank() < 2)
    return "the tile has rank below two";
  std::optional<std::string> chip = xegpu::getChipStr(load);
  const xegpu::uArch::uArch *uArch =
      chip ? xegpu::uArch::getUArch(*chip) : nullptr;
  if (!uArch)
    return "the number of subgroups is unknown without a supported Xe target";
  FailureOr<int64_t> numSg =
      xegpu::getNumSubgroupsFromBlockSize(load, uArch->getSubgroupSize());
  if (failed(numSg))
    return "the number of subgroups is unknown without a valid "
           "known_block_size on the kernel";
  if (!layout) {
    if (!xegpu::setupPrefetchNdAnchorLayout(
            xegpu::LayoutKind::Subgroup, tdescTy.dropLayouts(), *numSg, uArch))
      return "no block prefetch layout for the tile on the target";
    return "";
  }

  // The layout may cover fewer subgroups than execute the load. The first ones
  // then issue the prefetches, so that the others do not repeat them.
  auto [start, end] = getExecutingSubgroups(load, *numSg);
  int64_t layoutSg = layout.getNumSubgroups();
  if (layoutSg > end - start || layout.getRank() != tdescTy.getRank() ||
      !cast<xegpu::DistributeLayoutAttr>(layout).isDistributable(
          llvm::to_vector(tdescTy.getShape())))
    return "the prefetch layout does not match the tile or the available "
           "subgroups";
  if (layoutSg < end - start)
    issuingSubgroups = std::make_pair(start, start + layoutSg);
  return "";
}

/// Checks whether the tile read by `load` can be prefetched with `layout`
/// (null to let layout propagation pick one) and its offsets recomputed for an
/// arbitrary iteration, and fills `cand` if so. If `reportFailure` is set,
/// emits an error on `load` explaining why not.
static bool analyzeLoad(scf::ForOp forOp, xegpu::LoadNdOp load,
                        xegpu::LayoutAttr layout,
                        const DenseMap<Value, Value> &secondaryIVs,
                        DominanceInfo &dom, PrefetchCandidate &cand,
                        bool reportFailure = false) {
  auto skip = [&](const Twine &reason) {
    if (reportFailure)
      load.emitOpError("cannot be prefetched: ") << reason;
    LLVM_DEBUG(DBGS() << "skip, " << reason << ": " << load << "\n");
    return false;
  };
  if (load.getMixedOffsets().empty())
    return skip("load has no offsets");
  auto desc = load.getTensorDesc().getDefiningOp<xegpu::CreateNdDescOp>();
  if (!desc || !dom.properlyDominates(desc.getResult(), forOp))
    return skip("descriptor is not a loop-invariant create_nd_tdesc");

  if (StringRef reason = checkPrefetchable(load, layout, cand.issuingSubgroups);
      !reason.empty())
    return skip(reason);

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
      return skip("offsets cannot be recomputed for a later iteration");

  // Every leaf of the offset computation must be the induction variable, a
  // secondary induction variable, a value from the slice, or loop invariant.
  auto isRecomputable = [&](Value v) {
    if (v == forOp.getInductionVar() || secondaryIVs.contains(v))
      return true;
    if (Operation *def = v.getDefiningOp(); def && slice.contains(def))
      return true;
    return dom.properlyDominates(v, forOp);
  };
  for (Operation *op : slice)
    if (!isPure(op) || op->getNumRegions() != 0 ||
        !llvm::all_of(op->getOperands(), isRecomputable))
      return skip("offsets cannot be recomputed for a later iteration");
  if (!llvm::all_of(load.getOffsets(), isRecomputable))
    return skip("offsets cannot be recomputed for a later iteration");

  SetVector<Value> ivs;
  auto collectIVs = [&](ValueRange values) {
    for (Value v : values)
      if (v == forOp.getInductionVar() || secondaryIVs.contains(v))
        ivs.insert(v);
  };
  collectIVs(load.getOffsets());
  for (Operation *op : slice)
    collectIVs(op->getOperands());
  // A tile that does not move with the loop is in cache after the first load.
  if (ivs.empty())
    return skip("offsets are loop invariant");

  cand.load = load;
  cand.desc = desc;
  cand.ivs = ivs.takeVector();
  cand.slice = std::move(slice);
  return true;
}

bool xegpu::canPrefetchAhead(scf::ForOp forOp, xegpu::LoadNdOp load) {
  if (load->getBlock() != forOp.getBody())
    return false;
  DominanceInfo dom;
  PrefetchCandidate cand;
  return analyzeLoad(forOp, load, /*layout=*/nullptr,
                     findSecondaryIVs(forOp, dom), dom, cand);
}

/// Returns `base + k * inc`. Folds to a single constant when `base` and `inc`
/// are constants.
static Value advance(OpBuilder &b, Location loc, Value base, Value inc,
                     int64_t k) {
  if (k == 0)
    return base;
  if (k != 1) {
    Value factor =
        arith::ConstantOp::create(b, loc, b.getIntegerAttr(inc.getType(), k));
    inc = b.createOrFold<arith::MulIOp>(loc, inc, factor);
  }
  return b.createOrFold<arith::AddIOp>(loc, base, inc);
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

/// The `scf.if` ops guarding prefetches, with the `[start, end)` subgroup ids
/// that execute them.
using PrefetchGuards = DenseMap<Operation *, std::pair<int64_t, int64_t>>;

/// Emits a prefetch_nd for `cand` with its induction variables taken from
/// `iteration`.
static void emitPrefetch(OpBuilder &b, PrefetchCandidate &cand,
                         IterationValues &iteration, PrefetchGuards &guards) {
  // Consecutive prefetches issued by the same subgroups share one guard.
  // Canonicalization would merge separate ones and drop their `sg_id_range`.
  OpBuilder::InsertionGuard insertionGuard(b);
  scf::IfOp guard;
  if (cand.issuingSubgroups &&
      b.getInsertionPoint() != b.getInsertionBlock()->begin()) {
    Operation *prev = &*std::prev(b.getInsertionPoint());
    auto it = guards.find(prev);
    if (it != guards.end() && it->second == *cand.issuingSubgroups) {
      guard = cast<scf::IfOp>(prev);
      b.setInsertionPoint(guard);
    }
  }

  // The offsets are computed outside the guard, since later prefetches may
  // reuse the induction variable values.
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
  Location loc = cand.load.getLoc();
  if (cand.issuingSubgroups && !guard) {
    // Subgroups below `start` do not execute the load, so checking the upper
    // bound is enough.
    auto [start, end] = *cand.issuingSubgroups;
    Value sgId = gpu::SubgroupIdOp::create(b, loc, /*upper_bound=*/nullptr);
    Value issues =
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult, sgId,
                              arith::ConstantIndexOp::create(b, loc, end));
    guard = scf::IfOp::create(b, loc, issues, /*withElseRegion=*/false);
    guard->setDiscardableAttr("sg_id_range",
                              xegpu::RangeAttr::get(b.getContext(),
                                                    b.getI64IntegerAttr(start),
                                                    b.getI64IntegerAttr(end)));
    guards[guard] = *cand.issuingSubgroups;
  }
  if (guard)
    b.setInsertionPoint(guard.thenBlock()->getTerminator());
  xegpu::PrefetchNdOp::create(b, loc, cand.prefetchDesc, offsets, cached,
                              cached, cached, cand.policy.layout);
}

static LogicalResult insertPrefetches(scf::ForOp forOp, DominanceInfo &dom) {
  FailureOr<PrefetchPolicy> loopPolicy = consumePrefetchPolicy(forOp);
  if (failed(loopPolicy))
    return failure();

  DenseMap<Value, Value> secondaryIVs = findSecondaryIVs(forOp, dom);

  SmallVector<PrefetchCandidate> candidates;
  for (auto load : forOp.getBody()->getOps<xegpu::LoadNdOp>()) {
    // A load that asks for a prefetch itself, by a distance or a layout, must
    // get one; an inherited loop policy only applies where it can.
    auto loadPolicy =
        load->getAttrOfType<xegpu::PrefetchPolicyAttr>(kPrefetchPolicyAttr);
    bool required =
        loadPolicy && (loadPolicy.getDistance() || loadPolicy.getLayout());
    FailureOr<PrefetchPolicy> policy = consumePrefetchPolicy(load, *loopPolicy);
    if (failed(policy))
      return failure();
    if (policy->distance.value_or(0) == 0)
      continue;
    PrefetchCandidate cand;
    if (!analyzeLoad(forOp, load, policy->layout, secondaryIVs, dom, cand,
                     required)) {
      if (required)
        return failure();
      continue;
    }
    cand.policy = *policy;
    candidates.push_back(std::move(cand));
  }
  std::optional<APInt> tripCount = forOp.getStaticTripCount();
  if (candidates.empty() || (tripCount && tripCount->isZero()))
    return success();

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

  // A separate descriptor without layout per prefetched load, so the prefetch
  // gets its own layout instead of the load's.
  for (PrefetchCandidate &cand : candidates) {
    auto desc = cast<xegpu::CreateNdDescOp>(b.clone(*cand.desc.getOperation()));
    desc.getResult().setType(cand.desc.getType().dropLayouts());
    cand.prefetchDesc = desc.getResult();
  }

  // Prologue: iterations 0 .. distance-1, iteration by iteration. With a
  // static trip count, iterations the loop does not execute are not
  // prefetched.
  int64_t maxDistance = 0;
  for (PrefetchCandidate &cand : candidates)
    maxDistance = std::max(maxDistance, *cand.policy.distance);
  if (tripCount)
    maxDistance = tripCount->getLimitedValue(maxDistance);
  PrefetchGuards guards;
  for (int64_t j = 0; j < maxDistance; ++j) {
    IterationValues iteration(b, loc, entryValues, incs, j);
    for (PrefetchCandidate &cand : candidates)
      if (j < *cand.policy.distance)
        emitPrefetch(b, cand, iteration, guards);
  }

  // Steady state: iteration `iv + distance`, at the start of the loop body or
  // right before the load. Induction variable values are materialized once
  // per distance and reused, so all loop-start prefetches are emitted first,
  // then the near-load ones in program order.
  SmallVector<PrefetchCandidate *> loopStart, nearLoad;
  for (PrefetchCandidate &cand : candidates) {
    if (tripCount && tripCount->ule(*cand.policy.distance))
      continue;
    if (cand.policy.placement == xegpu::PrefetchPlacement::LoopStart)
      loopStart.push_back(&cand);
    else
      nearLoad.push_back(&cand);
  }
  DenseMap<int64_t, std::unique_ptr<IterationValues>> ahead;
  auto emitAhead = [&](PrefetchCandidate &cand) {
    int64_t distance = *cand.policy.distance;
    auto &iteration = ahead[distance];
    if (!iteration)
      iteration =
          std::make_unique<IterationValues>(b, loc, bodyValues, incs, distance);
    emitPrefetch(b, cand, *iteration, guards);
  };
  b.setInsertionPointToStart(forOp.getBody());
  for (PrefetchCandidate *cand : loopStart)
    emitAhead(*cand);
  for (PrefetchCandidate *cand : nearLoad) {
    b.setInsertionPoint(cand->load);
    emitAhead(*cand);
  }
  return success();
}

namespace {
struct XeGPUInsertPrefetchPass final
    : public xegpu::impl::XeGPUInsertPrefetchBase<XeGPUInsertPrefetchPass> {
  void runOnOperation() override {
    SmallVector<scf::ForOp> loops;
    getOperation()->walk([&](scf::ForOp forOp) {
      if (forOp->hasAttr(kPrefetchPolicyAttr) ||
          llvm::any_of(
              forOp.getBody()->getOps<xegpu::LoadNdOp>(),
              [](auto load) { return load->hasAttr(kPrefetchPolicyAttr); }))
        loops.push_back(forOp);
    });
    DominanceInfo dom(getOperation());
    for (scf::ForOp forOp : loops)
      if (failed(insertPrefetches(forOp, dom)))
        return signalPassFailure();
    // Policies on loads outside the direct body of an scf.for, e.g. inside an
    // scf.if, are not consumed above.
    getOperation()->walk([](xegpu::LoadNdOp load) {
      if (!load->hasAttr(kPrefetchPolicyAttr))
        return;
      load->emitWarning() << kPrefetchPolicyAttr
                          << " is ignored: the load is not directly in the "
                             "body of an scf.for";
      load->removeAttr(kPrefetchPolicyAttr);
    });
  }
};
} // namespace
