//===- OptimizedBufferization.cpp - special cases for bufferization -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// In some special cases we can bufferize hlfir expressions in a more optimal
// way so as to avoid creating temporaries. This pass handles these. It should
// be run before the catch-all bufferization pass.
//
// This requires constant subexpression elimination to have already been run.
//===----------------------------------------------------------------------===//

#include "flang/Optimizer/Analysis/AliasAnalysis.h"
#include "flang/Optimizer/Analysis/ArraySectionAnalyzer.h"
#include "flang/Optimizer/Builder/FIRBuilder.h"
#include "flang/Optimizer/Builder/HLFIRTools.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIRDialect.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "flang/Optimizer/HLFIR/Passes.h"
#include "flang/Optimizer/OpenMP/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/TypeSwitch.h"
#include <iterator>
#include <memory>
#include <mlir/Analysis/AliasAnalysis.h>
#include <optional>

#define GEN_PASS_DEF_OPTIMIZEDBUFFERIZATION
#include "flang/Optimizer/HLFIR/Passes.h.inc"

#define DEBUG_TYPE "opt-bufferization"

namespace {

/// This transformation should match in place modification of arrays.
/// It should match code of the form
/// %array = some.operation // array has shape %shape
/// %expr = hlfir.elemental %shape : [...] {
/// bb0(%arg0: index)
///   %0 = hlfir.designate %array(%arg0)
///   [...] // no other reads or writes to %array
///   hlfir.yield_element %element
/// }
/// hlfir.assign %expr to %array
/// hlfir.destroy %expr
///
/// Or
///
/// %read_array = some.operation // shape %shape
/// %expr = hlfir.elemental %shape : [...] {
/// bb0(%arg0: index)
///   %0 = hlfir.designate %read_array(%arg0)
///   [...]
///   hlfir.yield_element %element
/// }
/// %write_array = some.operation // with shape %shape
/// [...] // operations which don't effect write_array
/// hlfir.assign %expr to %write_array
/// hlfir.destroy %expr
///
/// In these cases, it is safe to turn the elemental into a do loop and modify
/// elements of %array in place without creating an extra temporary for the
/// elemental. We must check that there are no reads from the array at indexes
/// which might conflict with the assignment or any writes. For now we will keep
/// that strict and say that all reads must be at the elemental index (it is
/// probably safe to read from higher indices if lowering to an ordered loop).
class ElementalAssignBufferization
    : public mlir::OpRewritePattern<hlfir::ElementalOp> {
private:
  struct MatchInfo {
    mlir::Value array;
    hlfir::AssignOp assign;
    hlfir::DestroyOp destroy;
  };
  /// determines if the transformation can be applied to this elemental
  std::optional<MatchInfo> findMatch(hlfir::ElementalOp elemental) const;

  mlir::AliasAnalysis &aliasAnalysis;

public:
  using mlir::OpRewritePattern<hlfir::ElementalOp>::OpRewritePattern;

  ElementalAssignBufferization(mlir::MLIRContext *ctx,
                               mlir::AliasAnalysis &aliasAnalysis)
      : OpRewritePattern{ctx}, aliasAnalysis{aliasAnalysis} {}

  llvm::LogicalResult
  matchAndRewrite(hlfir::ElementalOp elemental,
                  mlir::PatternRewriter &rewriter) const override;
};

/// recursively collect all effects between start and end (including start, not
/// including end) start must properly dominate end, start and end must be in
/// the same block. If any operations with unknown effects are found,
/// std::nullopt is returned
static std::optional<mlir::SmallVector<mlir::MemoryEffects::EffectInstance>>
getEffectsBetween(mlir::Operation *start, mlir::Operation *end) {
  mlir::SmallVector<mlir::MemoryEffects::EffectInstance> ret;
  if (start == end)
    return ret;
  assert(start->getBlock() && end->getBlock() && "TODO: block arguments");
  assert(start->getBlock() == end->getBlock());
  assert(mlir::DominanceInfo{}.properlyDominates(start, end));

  mlir::Operation *nextOp = start;
  while (nextOp && nextOp != end) {
    std::optional<mlir::SmallVector<mlir::MemoryEffects::EffectInstance>>
        effects = mlir::getEffectsRecursively(nextOp);
    if (!effects)
      return std::nullopt;
    ret.append(*effects);
    nextOp = nextOp->getNextNode();
  }
  return ret;
}

/// Given two sets of memory effects checks if they contain
/// conflicting effects on overlapping non-addressable resources.
/// Only read-read effects are not conflicting.
/// If any of the given sets is std::nullopt, the result is true.
static bool haveNonAddressableEffectsConflict(
    const std::optional<mlir::SmallVector<mlir::MemoryEffects::EffectInstance>>
        &effects1,
    const std::optional<mlir::SmallVector<mlir::MemoryEffects::EffectInstance>>
        &effects2) {
  if (!effects1 || !effects2)
    return true;
  auto splitEffects =
      [](const mlir::SmallVector<mlir::MemoryEffects::EffectInstance> &effects)
      -> std::pair<llvm::SmallPtrSet<mlir::SideEffects::Resource *, 4>,
                   llvm::SmallPtrSet<mlir::SideEffects::Resource *, 4>> {
    llvm::SmallPtrSet<mlir::SideEffects::Resource *, 4> reads;
    llvm::SmallPtrSet<mlir::SideEffects::Resource *, 4> others;
    for (const mlir::MemoryEffects::EffectInstance &effect : effects) {
      mlir::SideEffects::Resource *resource = effect.getResource();
      if (!resource->isAddressable()) {
        if (mlir::isa<mlir::MemoryEffects::Read>(effect.getEffect()))
          reads.insert(resource);
        else
          others.insert(resource);
      }
    }
    return {std::move(reads), std::move(others)};
  };
  auto [reads1, others1] = splitEffects(*effects1);
  auto [reads2, others2] = splitEffects(*effects2);

  auto accessSameResource =
      [](const llvm::SmallPtrSetImpl<mlir::SideEffects::Resource *> &set1,
         const llvm::SmallPtrSetImpl<mlir::SideEffects::Resource *> &set2) {
        if (set1.empty() || set2.empty())
          return false;
        for (const auto *r1 : set1) {
          for (const auto *r2 : set2) {
            if (!r1->isDisjointFrom(r2)) {
              LLVM_DEBUG(llvm::dbgs()
                         << "resources " << r1->getName() << " and "
                         << r2->getName() << " are not disjoint\n");
              return true;
            }
          }
        }
        return false;
      };
  if (accessSameResource(reads1, others2) ||
      accessSameResource(reads2, others1) ||
      accessSameResource(others1, others2)) {
    LLVM_DEBUG(
        llvm::dbgs()
        << "conflicting effects on overlapping non-addressable resources\n");
    return true;
  }
  return false;
}

/// If effect is a read or write on val, return whether it aliases.
/// Otherwise return mlir::AliasResult::NoAlias
static mlir::AliasResult
containsReadOrWriteEffectOn(const mlir::MemoryEffects::EffectInstance &effect,
                            mlir::Value val,
                            mlir::AliasAnalysis &aliasAnalysis) {
  if (mlir::isa<mlir::MemoryEffects::Read, mlir::MemoryEffects::Write>(
          effect.getEffect())) {
    mlir::Value accessedVal = effect.getValue();
    if (!effect.getResource()->isAddressable())
      return mlir::AliasResult::NoAlias;
    if (!accessedVal)
      return mlir::AliasResult::MayAlias;
    if (accessedVal == val)
      return mlir::AliasResult::MustAlias;

    // if the accessed value might alias val
    mlir::AliasResult res = aliasAnalysis.alias(val, accessedVal);
    if (!res.isNo())
      return res;

    // FIXME: alias analysis of fir.load
    // follow this common pattern:
    // %ref = hlfir.designate %array(%index)
    // %val = fir.load $ref
    if (auto designate = accessedVal.getDefiningOp<hlfir::DesignateOp>()) {
      if (designate.getMemref() == val)
        return mlir::AliasResult::MustAlias;

      // if the designate is into an array that might alias val
      res = aliasAnalysis.alias(val, designate.getMemref());
      if (!res.isNo())
        return res;
    }
  }
  return mlir::AliasResult::NoAlias;
}

std::optional<ElementalAssignBufferization::MatchInfo>
ElementalAssignBufferization::findMatch(hlfir::ElementalOp elemental) const {
  mlir::Operation::user_range users = elemental->getUsers();
  // the only uses of the elemental should be the assignment and the destroy
  if (std::distance(users.begin(), users.end()) != 2) {
    LLVM_DEBUG(llvm::dbgs() << "Too many uses of the elemental\n");
    return std::nullopt;
  }

  // If the ElementalOp must produce a temporary (e.g. for
  // finalization purposes), then we cannot inline it.
  if (hlfir::elementalOpMustProduceTemp(elemental)) {
    LLVM_DEBUG(llvm::dbgs() << "ElementalOp must produce a temp\n");
    return std::nullopt;
  }

  MatchInfo match;
  for (mlir::Operation *user : users)
    mlir::TypeSwitch<mlir::Operation *, void>(user)
        .Case([&](hlfir::AssignOp op) { match.assign = op; })
        .Case([&](hlfir::DestroyOp op) { match.destroy = op; });

  if (!match.assign || !match.destroy) {
    LLVM_DEBUG(llvm::dbgs() << "Couldn't find assign or destroy\n");
    return std::nullopt;
  }

  // the array is what the elemental is assigned into
  // TODO: this could be extended to also allow hlfir.expr by first bufferizing
  // the incoming expression
  match.array = match.assign.getLhs();
  mlir::Type arrayType = mlir::dyn_cast<fir::SequenceType>(
      fir::unwrapPassByRefType(match.array.getType()));
  if (!arrayType) {
    LLVM_DEBUG(llvm::dbgs() << "AssignOp's result is not an array\n");
    return std::nullopt;
  }

  // require that the array elements are trivial
  // TODO: this is just to make the pass easier to think about. Not an inherent
  // limitation
  mlir::Type eleTy = hlfir::getFortranElementType(arrayType);
  if (!fir::isa_trivial(eleTy)) {
    LLVM_DEBUG(llvm::dbgs() << "AssignOp's data type is not trivial\n");
    return std::nullopt;
  }

  // The array must have the same shape as the elemental.
  //
  // f2018 10.2.1.2 (3) requires the lhs and rhs of an assignment to be
  // conformable unless the lhs is an allocatable array. In HLFIR we can
  // see this from the presence or absence of the realloc attribute on
  // hlfir.assign. If it is not a realloc assignment, we can trust that
  // the shapes do conform.
  //
  // TODO: the lhs's shape is dynamic, so it is hard to prove that
  // there is no reallocation of the lhs due to the assignment.
  // We can probably try generating multiple versions of the code
  // with checking for the shape match, length parameters match, etc.
  if (match.assign.isAllocatableAssignment()) {
    LLVM_DEBUG(llvm::dbgs() << "AssignOp may involve (re)allocation of LHS\n");
    return std::nullopt;
  }

  // the transformation wants to apply the elemental in a do-loop at the
  // hlfir.assign, check there are no effects which make this unsafe

  // keep track of any values written to in the elemental, as these can't be
  // read from or written to between the elemental and the assignment
  mlir::SmallVector<mlir::Value, 1> notToBeAccessedBeforeAssign;
  // likewise, values read in the elemental cannot be written to between the
  // elemental and the assign
  mlir::SmallVector<mlir::Value, 1> notToBeWrittenBeforeAssign;

  // 1) side effects in the elemental body - it isn't sufficient to just look
  // for ordered elementals because we also cannot support out of order reads.
  // We can use mlir::getEffectsRecursively(), because the hlfir.elemental's
  // MemAlloc effect will effectively be ignored below.
  std::optional<mlir::SmallVector<mlir::MemoryEffects::EffectInstance>>
      elementalEffects = mlir::getEffectsRecursively(elemental);
  if (!elementalEffects) {
    LLVM_DEBUG(llvm::dbgs()
               << "operation with unknown effects inside elemental\n");
    return std::nullopt;
  }
  std::optional<mlir::SmallVector<mlir::MemoryEffects::EffectInstance>>
      assignEffects = mlir::getEffectsRecursively(match.assign);
  if (haveNonAddressableEffectsConflict(elementalEffects, assignEffects)) {
    LLVM_DEBUG(llvm::dbgs() << "the elemental and assign have conflicting "
                               "effects on non-addressable resources\n");
    return std::nullopt;
  }

  for (const mlir::MemoryEffects::EffectInstance &effect : *elementalEffects) {
    // TODO: we should probably use AliasAnalysis::getModRef() here,
    // because it might be more precise in identifying no aliases.
    mlir::AliasResult res =
        containsReadOrWriteEffectOn(effect, match.array, aliasAnalysis);
    if (res.isNo()) {
      if (effect.getValue()) {
        if (mlir::isa<mlir::MemoryEffects::Write>(effect.getEffect()))
          notToBeAccessedBeforeAssign.push_back(effect.getValue());
        else if (mlir::isa<mlir::MemoryEffects::Read>(effect.getEffect()))
          notToBeWrittenBeforeAssign.push_back(effect.getValue());
      }

      // this is safe in the elemental
      continue;
    }

    // don't allow any aliasing writes in the elemental
    if (mlir::isa<mlir::MemoryEffects::Write>(effect.getEffect())) {
      LLVM_DEBUG(llvm::dbgs() << "write inside the elemental body\n");
      return std::nullopt;
    }

    if (effect.getValue() == nullptr) {
      LLVM_DEBUG(llvm::dbgs()
                 << "side-effect with no value, cannot analyze further\n");
      return std::nullopt;
    }

    // allow if and only if the reads are from the elemental indices, in order
    // => each iteration doesn't read values written by other iterations
    // don't allow reads from a different value which may alias: fir alias
    // analysis isn't precise enough to tell us if two aliasing arrays overlap
    // exactly or only partially. If they overlap partially, a designate at the
    // elemental indices could be accessing different elements: e.g. we could
    // designate two slices of the same array at different start indexes. These
    // two MustAlias but index 1 of one array isn't the same element as index 1
    // of the other array.
    if (!res.isPartial()) {
      if (auto designate =
              effect.getValue().getDefiningOp<hlfir::DesignateOp>()) {
        fir::ArraySectionAnalyzer::SlicesOverlapKind overlap =
            fir::ArraySectionAnalyzer::analyze(match.array,
                                               designate.getMemref());
        if (overlap ==
            fir::ArraySectionAnalyzer::SlicesOverlapKind::DefinitelyDisjoint)
          continue;

        if (overlap == fir::ArraySectionAnalyzer::SlicesOverlapKind::Unknown) {
          LLVM_DEBUG(llvm::dbgs() << "possible read conflict: " << designate
                                  << " at " << elemental.getLoc() << "\n");
          return std::nullopt;
        }
        if (fir::ArraySectionAnalyzer::isDesignatingArrayInOrder(designate,
                                                                 elemental))
          continue;

        LLVM_DEBUG(llvm::dbgs() << "possible read conflict: " << designate
                                << " at " << elemental.getLoc() << "\n");
        return std::nullopt;
      }
    }
    LLVM_DEBUG(llvm::dbgs() << "disallowed side-effect: " << effect.getValue()
                            << " for " << elemental.getLoc() << "\n");
    return std::nullopt;
  }

  // 2) look for conflicting effects between the elemental and the assignment
  std::optional<mlir::SmallVector<mlir::MemoryEffects::EffectInstance>>
      effects = getEffectsBetween(elemental->getNextNode(), match.assign);
  if (!effects) {
    LLVM_DEBUG(
        llvm::dbgs()
        << "operation with unknown effects between elemental and assign\n");
    return std::nullopt;
  }
  if (haveNonAddressableEffectsConflict(elementalEffects, effects)) {
    LLVM_DEBUG(llvm::dbgs()
               << "the elemental and an operation between elemental and assign "
                  "have conflicting effects on non-addressable resources\n");
    return std::nullopt;
  }
  for (const mlir::MemoryEffects::EffectInstance &effect : *effects) {
    // A deallocation between the elemental and the assignment would invalidate
    // memory accessed by the elemental once its evaluation is moved down to the
    // assignment. containsReadOrWriteEffectOn only covers Read/Write effects,
    // so MemoryEffects::Free is checked explicitly here.
    if (mlir::isa<mlir::MemoryEffects::Free>(effect.getEffect())) {
      mlir::Value freed = effect.getValue();
      auto mayAccessFreed = [&](llvm::ArrayRef<mlir::Value> vals) {
        if (!freed)
          return true; // unknown freed memory - be conservative
        for (mlir::Value val : vals)
          if (!aliasAnalysis.alias(val, freed).isNo())
            return true;
        return false;
      };
      if (mayAccessFreed(notToBeWrittenBeforeAssign) ||
          mayAccessFreed(notToBeAccessedBeforeAssign)) {
        LLVM_DEBUG(llvm::dbgs()
                   << "disallowed deallocation between elemental and assign: "
                   << freed << " for " << elemental.getLoc() << "\n");
        return std::nullopt;
      }
    }
    // not safe to access anything written in the elemental as this write
    // will be moved to the assignment
    for (mlir::Value val : notToBeAccessedBeforeAssign) {
      mlir::AliasResult res =
          containsReadOrWriteEffectOn(effect, val, aliasAnalysis);
      if (!res.isNo()) {
        LLVM_DEBUG(llvm::dbgs()
                   << "disallowed side-effect: " << effect.getValue() << " for "
                   << elemental.getLoc() << "\n");
        return std::nullopt;
      }
    }
    // Anything that is read inside the elemental can only be safely read
    // between the elemental and the assignment.
    for (mlir::Value val : notToBeWrittenBeforeAssign) {
      mlir::AliasResult res =
          containsReadOrWriteEffectOn(effect, val, aliasAnalysis);
      if (!res.isNo() &&
          !mlir::isa<mlir::MemoryEffects::Read>(effect.getEffect())) {
        LLVM_DEBUG(llvm::dbgs()
                   << "disallowed non-read side-effect: " << effect.getValue()
                   << " for " << elemental.getLoc() << "\n");
        return std::nullopt;
      }
    }
  }

  return match;
}

llvm::LogicalResult ElementalAssignBufferization::matchAndRewrite(
    hlfir::ElementalOp elemental, mlir::PatternRewriter &rewriter) const {
  std::optional<MatchInfo> match = findMatch(elemental);
  if (!match)
    return rewriter.notifyMatchFailure(
        elemental, "cannot prove safety of ElementalAssignBufferization");

  mlir::Location loc = elemental->getLoc();
  fir::FirOpBuilder builder(rewriter, elemental.getOperation());
  auto rhsExtents = hlfir::getIndexExtents(loc, builder, elemental.getShape());

  // create the loop at the assignment
  builder.setInsertionPoint(match->assign);
  hlfir::Entity lhs{match->array};
  lhs = hlfir::derefPointersAndAllocatables(loc, builder, lhs);
  mlir::Value lhsShape = hlfir::genShape(loc, builder, lhs);
  llvm::SmallVector<mlir::Value> lhsExtents =
      hlfir::getIndexExtents(loc, builder, lhsShape);
  llvm::SmallVector<mlir::Value> extents =
      fir::factory::deduceOptimalExtents(rhsExtents, lhsExtents);

  // Generate a loop nest looping around the hlfir.elemental shape and clone
  // hlfir.elemental region inside the inner loop
  hlfir::LoopNest loopNest =
      hlfir::genLoopNest(loc, builder, extents, !elemental.isOrdered(),
                         flangomp::shouldUseWorkshareLowering(elemental));
  builder.setInsertionPointToStart(loopNest.body);
  auto yield = hlfir::inlineElementalOp(loc, builder, elemental,
                                        loopNest.oneBasedIndices);
  hlfir::Entity elementValue{yield.getElementValue()};

  // Assign the element value to the array element for this iteration.
  auto arrayElement =
      hlfir::getElementAt(loc, builder, lhs, loopNest.oneBasedIndices);
  auto newAssign = hlfir::AssignOp::create(
      builder, loc, elementValue, arrayElement, /*realloc=*/false,
      /*keep_lhs_length_if_realloc=*/false, match->assign.getTemporaryLhs());
  if (auto accessGroups =
          match->assign.getOperation()->getAttrOfType<mlir::ArrayAttr>(
              fir::getAccessGroupsAttrName()))
    newAssign->setAttr(fir::getAccessGroupsAttrName(), accessGroups);

  if (!yield.getCleanup().empty()) {
    mlir::IRMapping cleanupMapper;
    for (auto &op : yield.getCleanup().front().without_terminator())
      builder.clone(op, cleanupMapper);
  }
  rewriter.eraseOp(yield);

  rewriter.eraseOp(match->assign);
  rewriter.eraseOp(match->destroy);
  rewriter.eraseOp(elemental);
  return mlir::success();
}

/// Expand hlfir.assign of a scalar RHS to array LHS into a loop nest
/// of element-by-element assignments:
///   hlfir.assign %cst to %0 : f32, !fir.ref<!fir.array<6x6xf32>>
/// into:
///   fir.do_loop %arg0 = %c1 to %c6 step %c1 unordered {
///     fir.do_loop %arg1 = %c1 to %c6 step %c1 unordered {
///       %1 = hlfir.designate %0 (%arg1, %arg0)  :
///       (!fir.ref<!fir.array<6x6xf32>>, index, index) -> !fir.ref<f32>
///       hlfir.assign %cst to %1 : f32, !fir.ref<f32>
///     }
///   }
class BroadcastAssignBufferization
    : public mlir::OpRewritePattern<hlfir::AssignOp> {
private:
public:
  using mlir::OpRewritePattern<hlfir::AssignOp>::OpRewritePattern;

  llvm::LogicalResult
  matchAndRewrite(hlfir::AssignOp assign,
                  mlir::PatternRewriter &rewriter) const override;
};

llvm::LogicalResult BroadcastAssignBufferization::matchAndRewrite(
    hlfir::AssignOp assign, mlir::PatternRewriter &rewriter) const {
  // Since RHS is a scalar and LHS is an array, LHS must be allocated
  // in a conforming Fortran program, and LHS cannot be reallocated
  // as a result of the assignment. So we can ignore isAllocatableAssignment
  // and do the transformation always.
  mlir::Value rhs = assign.getRhs();
  if (!fir::isa_trivial(rhs.getType()))
    return rewriter.notifyMatchFailure(
        assign, "AssignOp's RHS is not a trivial scalar");

  hlfir::Entity lhs{assign.getLhs()};
  if (!lhs.isArray())
    return rewriter.notifyMatchFailure(assign,
                                       "AssignOp's LHS is not an array");

  mlir::Type eleTy = lhs.getFortranElementType();
  if (!fir::isa_trivial(eleTy))
    return rewriter.notifyMatchFailure(
        assign, "AssignOp's LHS data type is not trivial");

  mlir::Location loc = assign->getLoc();
  fir::FirOpBuilder builder(rewriter, assign.getOperation());
  builder.setInsertionPoint(assign);
  lhs = hlfir::derefPointersAndAllocatables(loc, builder, lhs);
  mlir::Value shape = hlfir::genShape(loc, builder, lhs);
  llvm::SmallVector<mlir::Value> extents =
      hlfir::getIndexExtents(loc, builder, shape);

  mlir::ArrayAttr accessGroups;
  if (auto attrs = assign.getOperation()->getAttrOfType<mlir::ArrayAttr>(
          fir::getAccessGroupsAttrName()))
    accessGroups = attrs;

  if (lhs.isSimplyContiguous() && extents.size() > 1) {
    // Flatten the array to use a single assign loop, that can be better
    // optimized.
    mlir::Value n = extents[0];
    for (size_t i = 1; i < extents.size(); ++i)
      n = mlir::arith::MulIOp::create(builder, loc, n, extents[i]);
    llvm::SmallVector<mlir::Value> flatExtents = {n};

    mlir::Type flatArrayType;
    mlir::Value flatArray = lhs.getBase();
    if (mlir::isa<fir::BoxType>(lhs.getType())) {
      shape = builder.genShape(loc, flatExtents);
      flatArrayType = fir::BoxType::get(fir::SequenceType::get(eleTy, 1));
      flatArray = fir::ReboxOp::create(builder, loc, flatArrayType, flatArray,
                                       shape, /*slice=*/mlir::Value{});
    } else {
      // Array references must have fixed shape, when used in assignments.
      auto seqTy =
          mlir::cast<fir::SequenceType>(fir::unwrapRefType(lhs.getType()));
      llvm::ArrayRef<int64_t> fixedShape = seqTy.getShape();
      int64_t flatExtent = 1;
      for (int64_t extent : fixedShape)
        flatExtent *= extent;
      flatArrayType =
          fir::ReferenceType::get(fir::SequenceType::get({flatExtent}, eleTy));
      flatArray = builder.createConvert(loc, flatArrayType, flatArray);
    }

    hlfir::LoopNest loopNest =
        hlfir::genLoopNest(loc, builder, flatExtents, /*isUnordered=*/true,
                           flangomp::shouldUseWorkshareLowering(assign));
    builder.setInsertionPointToStart(loopNest.body);

    mlir::Value arrayElement =
        hlfir::DesignateOp::create(builder, loc, fir::ReferenceType::get(eleTy),
                                   flatArray, loopNest.oneBasedIndices);
    auto newAssign = hlfir::AssignOp::create(builder, loc, rhs, arrayElement);
    if (accessGroups)
      newAssign->setAttr(fir::getAccessGroupsAttrName(), accessGroups);
  } else {
    hlfir::LoopNest loopNest =
        hlfir::genLoopNest(loc, builder, extents, /*isUnordered=*/true,
                           flangomp::shouldUseWorkshareLowering(assign));
    builder.setInsertionPointToStart(loopNest.body);
    auto arrayElement =
        hlfir::getElementAt(loc, builder, lhs, loopNest.oneBasedIndices);
    auto newAssign = hlfir::AssignOp::create(builder, loc, rhs, arrayElement);
    if (accessGroups)
      newAssign->setAttr(fir::getAccessGroupsAttrName(), accessGroups);
  }

  rewriter.eraseOp(assign);
  return mlir::success();
}

class EvaluateIntoMemoryAssignBufferization
    : public mlir::OpRewritePattern<hlfir::EvaluateInMemoryOp> {

public:
  using mlir::OpRewritePattern<hlfir::EvaluateInMemoryOp>::OpRewritePattern;

  EvaluateIntoMemoryAssignBufferization(mlir::MLIRContext *ctx,
                                        mlir::AliasAnalysis &aliasAnalysis)
      : OpRewritePattern{ctx}, aliasAnalysis{aliasAnalysis} {}

  llvm::LogicalResult
  matchAndRewrite(hlfir::EvaluateInMemoryOp,
                  mlir::PatternRewriter &rewriter) const override;

private:
  mlir::AliasAnalysis &aliasAnalysis;
};

/// Return the shape operand of the hlfir.eval_in_mem or hlfir.elemental that
/// defines the expression \p shape is the hlfir.shape_of of, otherwise \p
/// shape.
static mlir::Value lookThroughShapeOf(mlir::Value shape) {
  auto shapeOf = shape.getDefiningOp<hlfir::ShapeOfOp>();
  if (!shapeOf)
    return shape;
  mlir::Operation *expr = shapeOf.getExpr().getDefiningOp();
  if (auto evalInMem = mlir::dyn_cast_or_null<hlfir::EvaluateInMemoryOp>(expr))
    return evalInMem.getShape() ? evalInMem.getShape() : shape;
  if (auto elemental = mlir::dyn_cast_or_null<hlfir::ElementalOp>(expr))
    return elemental.getShape();
  return shape;
}

/// Return true if \p lhs and \p rhs are known to be the same shape: they are
/// the same value, or fir.shape with extents that are the same values or equal
/// constants (looking through hlfir.shape_of of an hlfir.eval_in_mem or
/// hlfir.elemental). A false result means the shapes are not known to be the
/// same.
static bool knownSameShape(mlir::Value lhs, mlir::Value rhs) {
  lhs = lookThroughShapeOf(lhs);
  rhs = lookThroughShapeOf(rhs);
  if (lhs == rhs)
    return true;
  auto lhsShape = lhs.getDefiningOp<fir::ShapeOp>();
  auto rhsShape = rhs.getDefiningOp<fir::ShapeOp>();
  if (!lhsShape || !rhsShape ||
      lhsShape.getExtents().size() != rhsShape.getExtents().size())
    return false;
  for (auto [lhsExtent, rhsExtent] :
       llvm::zip(lhsShape.getExtents(), rhsShape.getExtents())) {
    if (lhsExtent == rhsExtent)
      continue;
    std::optional<llvm::APInt> lhsCst = fir::getIntIfConstant(lhsExtent);
    std::optional<llvm::APInt> rhsCst = fir::getIntIfConstant(rhsExtent);
    if (!lhsCst || !rhsCst || lhsCst->getSExtValue() != rhsCst->getSExtValue())
      return false;
  }
  return true;
}

static llvm::LogicalResult
tryUsingAssignLhsDirectly(hlfir::EvaluateInMemoryOp evalInMem,
                          mlir::PatternRewriter &rewriter,
                          mlir::AliasAnalysis &aliasAnalysis) {
  mlir::Location loc = evalInMem.getLoc();
  hlfir::DestroyOp destroy;
  hlfir::AssignOp assign;
  // To evaluate the hlfir.eval_in_mem directly into the LHS, its result must
  // only be used in the assignment, in a destroy, and in hlfir.shape_of (which
  // can be replaced by a direct use of the shape operand).
  // It may alternatively be read element-wise, at the elemental indices, by a
  // single hlfir.elemental that is itself assigned to the LHS (e.g. in
  // x = s * matmul(a, b)). The hlfir.apply are then replaced by loads from the
  // LHS, and ElementalAssignBufferization can turn the elemental into an
  // in-place update of the LHS.
  llvm::SmallVector<hlfir::ShapeOfOp> shapeOfs;
  llvm::SmallVector<hlfir::ApplyOp> applies;
  hlfir::ElementalOp elemental;
  for (mlir::Operation *user : evalInMem->getUsers()) {
    if (auto op = mlir::dyn_cast<hlfir::AssignOp>(user)) {
      if (assign)
        return mlir::failure();
      assign = op;
    } else if (auto op = mlir::dyn_cast<hlfir::DestroyOp>(user)) {
      if (destroy)
        return mlir::failure();
      destroy = op;
    } else if (auto op = mlir::dyn_cast<hlfir::ShapeOfOp>(user)) {
      shapeOfs.push_back(op);
    } else if (auto op = mlir::dyn_cast<hlfir::ApplyOp>(user)) {
      auto parent = mlir::dyn_cast<hlfir::ElementalOp>(op->getParentOp());
      if (!parent || (elemental && parent != elemental))
        return mlir::failure();
      // Each element must only be read at the elemental indices.
      if (!llvm::equal(op.getIndices(), parent.getIndices()))
        return mlir::failure();
      elemental = parent;
      applies.push_back(op);
    } else {
      return mlir::failure();
    }
  }
  if (!destroy || destroy.mustFinalizeExpr())
    return mlir::failure();
  if (!shapeOfs.empty() && !evalInMem.getShape())
    return mlir::failure();

  if (elemental) {
    // The elemental must only be used by the assignment to the variable.
    if (assign || hlfir::elementalOpMustProduceTemp(elemental))
      return mlir::failure();
    // The elemental only accesses the hlfir.eval_in_mem at its own indices, but
    // it is not required to cover all of it (e.g. reshape of a larger array).
    // Evaluating the hlfir.eval_in_mem into the LHS would then write past it.
    if (!evalInMem.getShape() ||
        !knownSameShape(elemental.getShape(), evalInMem.getShape()))
      return mlir::failure();
    hlfir::DestroyOp elementalDestroy;
    for (mlir::Operation *user : elemental->getUsers()) {
      if (auto op = mlir::dyn_cast<hlfir::AssignOp>(user)) {
        if (assign)
          return mlir::failure();
        assign = op;
      } else if (auto op = mlir::dyn_cast<hlfir::DestroyOp>(user)) {
        if (elementalDestroy)
          return mlir::failure();
        elementalDestroy = op;
      } else {
        return mlir::failure();
      }
    }
    if (!assign || !elementalDestroy ||
        assign.getRhs() != elemental.getResult())
      return mlir::failure();
    // The operations between the elemental and the assignment are inspected
    // below, which requires them to be in the same block.
    if (elemental->getBlock() != assign->getBlock())
      return mlir::failure();
    // The loads from the LHS would index it with the lower bounds added,
    // which ElementalAssignBufferization cannot see through to turn the
    // elemental into an in-place update. The temporary is then still needed
    // for the elemental, so keep the original form for variables that may
    // have such bounds.
    hlfir::Entity lhs{assign.getLhs()};
    if (lhs.mayHaveNonDefaultLowerBounds())
      return mlir::failure();
    // The hlfir.apply are replaced by loads of the elements from the LHS,
    // which requires a trivial element type that the hlfir.apply also yield
    // (the elemental may convert them to the element type of the LHS).
    mlir::Type eleTy = lhs.getFortranElementType();
    if (!fir::isa_trivial(eleTy) ||
        llvm::any_of(applies, [&](hlfir::ApplyOp apply) {
          return apply.getType() != eleTy;
        }))
      return mlir::failure();
    // The LHS will be used at the elemental, so it must be defined before it.
    if (!mlir::DominanceInfo{}.properlyDominates(lhs, elemental))
      return mlir::failure();
  }
  if (!assign || assign.isAllocatableAssignment())
    return mlir::failure();

  hlfir::Entity lhs{assign.getLhs()};
  // Evaluating the expression in the LHS stores to it with non-volatile
  // accesses, and in the elemental case it also adds stores of intermediate
  // values. Neither is allowed for a volatile LHS.
  if (fir::isa_volatile_type(lhs.getType()))
    return mlir::failure();
  // The assignment of a derived type may finalize the LHS (F2023 7.5.6.3) and
  // may call type-bound defined assignments for its components (F2023
  // 10.2.1.3). These calls would be skipped if the value was evaluated in the
  // LHS.
  if (auto recordType =
          mlir::dyn_cast<fir::RecordType>(lhs.getFortranElementType()))
    if (!fir::factory::canAssignRecordWithCopy(
            recordType, evalInMem->getParentOfType<mlir::ModuleOp>(),
            /*needFinalization=*/!assign.isTemporaryLHS()))
      return mlir::failure();
  hlfir::Entity rhs{evalInMem.getResult()};
  // A scalar may be assigned to an array (broadcast).
  if (lhs.getRank() != rhs.getRank())
    return mlir::failure();
  // EvaluateInMemoryOp memory is contiguous, so in general, it can only be
  // replace by the LHS if the LHS is contiguous.
  if (!lhs.isSimplyContiguous())
    return mlir::failure();
  // Character assignment may involves truncation/padding, so the LHS
  // cannot be used to evaluate RHS in place without proving the LHS and
  // RHS lengths are the same.
  if (lhs.isCharacter() && !hlfir::knownSameLength(lhs, rhs))
    return mlir::failure();
  // The region must not read or write the LHS.
  // Note that getModRef is used instead of mlir::MemoryEffects because
  // EvaluateInMemoryOp is typically expected to hold fir.calls and that
  // Fortran calls cannot be modeled in a useful way with mlir::MemoryEffects:
  // it is hard/impossible to list all the read/written SSA values in a call,
  // but it is often possible to tell that an SSA value cannot be accessed,
  // hence getModRef is needed here and below. Also note that getModRef uses
  // mlir::MemoryEffects for operations that do not have special handling in
  // getModRef.
  if (aliasAnalysis.getModRef(evalInMem, lhs).isModOrRef())
    return mlir::failure();

  // The region is evaluated where the hlfir.eval_in_mem result is consumed:
  // at the assignment, or at the elemental.
  mlir::Operation *consumer =
      elemental ? elemental.getOperation() : assign.getOperation();
  // getEffectsBetween requires the hlfir.eval_in_mem and its consumer to be in
  // the same block.
  if (evalInMem->getBlock() != consumer->getBlock())
    return mlir::failure();
  if (elemental) {
    // The LHS holds the evaluated expression from the elemental on, instead of
    // from the assignment on. Neither the elemental nor the operations between
    // it and the assignment may therefore access the LHS, or they would see the
    // new value. For the elemental, the hlfir.apply have no memory effects, so
    // these are the effects of the other values it reads.
    for (mlir::Operation *op = elemental; op && op != assign;
         op = op->getNextNode())
      if (aliasAnalysis.getModRef(op, lhs).isModOrRef())
        return mlir::failure();
  }
  // Any variables affected between the hlfir.evalInMem and the consumer must
  // not be read or written inside the region since it will be moved to the
  // consumer insertion point.
  auto effects = getEffectsBetween(evalInMem->getNextNode(), consumer);
  if (!effects) {
    LLVM_DEBUG(
        llvm::dbgs()
        << "operation with unknown effects between eval_in_mem and consumer\n");
    return mlir::failure();
  }
  for (const mlir::MemoryEffects::EffectInstance &effect : *effects) {
    mlir::Value affected = effect.getValue();
    if (!affected || aliasAnalysis.getModRef(evalInMem, affected).isModOrRef())
      return mlir::failure();
  }

  rewriter.setInsertionPoint(consumer);
  fir::FirOpBuilder builder(rewriter, evalInMem.getOperation());
  mlir::Value rawLhs = hlfir::genVariableRawAddress(loc, builder, lhs);
  hlfir::computeEvaluateOpIn(loc, builder, evalInMem, rawLhs);
  for (hlfir::ApplyOp apply : applies) {
    builder.setInsertionPoint(apply);
    hlfir::Entity element =
        hlfir::loadElementAt(apply.getLoc(), builder, lhs, apply.getIndices());
    rewriter.replaceOp(apply, element);
  }
  // Redirect shape_of users to the shape operand so the eval_in_mem can be
  // erased without leaving dangling uses.
  for (hlfir::ShapeOfOp shapeOf : shapeOfs)
    rewriter.replaceOp(shapeOf, evalInMem.getShape());
  if (!elemental)
    rewriter.eraseOp(assign);
  rewriter.eraseOp(destroy);
  rewriter.eraseOp(evalInMem);
  return mlir::success();
}

llvm::LogicalResult EvaluateIntoMemoryAssignBufferization::matchAndRewrite(
    hlfir::EvaluateInMemoryOp evalInMem,
    mlir::PatternRewriter &rewriter) const {
  if (mlir::succeeded(
          tryUsingAssignLhsDirectly(evalInMem, rewriter, aliasAnalysis)))
    return mlir::success();
  // Rewrite to temp + as_expr here so that the assign + as_expr pattern can
  // kick-in for simple types and at least implement the assignment inline
  // instead of call Assign runtime.
  fir::FirOpBuilder builder(rewriter, evalInMem.getOperation());
  mlir::Location loc = evalInMem.getLoc();
  auto [temp, isHeapAllocated] = hlfir::computeEvaluateOpInNewTemp(
      loc, builder, evalInMem, evalInMem.getShape(), evalInMem.getTypeparams());
  rewriter.replaceOpWithNewOp<hlfir::AsExprOp>(
      evalInMem, temp, /*mustFree=*/builder.createBool(loc, isHeapAllocated));
  return mlir::success();
}

/// Build a temporary's value directly in the assignment destination
///   %tmp_raw = fir.allocmem !fir.array<>
///   %tmp = hlfir.declare %tmp_raw
///   ... initialize elements of %tmp ...
///   %expr = hlfir.as_expr %tmp move %mustFree
///   hlfir.assign %expr to %dest
///   hlfir.destroy %expr
/// Replacing %tmp with %dest creates earlier direct writes to %dest. This is
/// safe only if the temporary does not escape and the destination is available
/// and remains untouched and live from allocation through assignment. The
/// checks below also restrict the types so the final assignment needs no
/// conversion, reallocation, or finalization.
class TemporaryAssignBufferization
    : public mlir::OpRewritePattern<hlfir::AssignOp> {
public:
  TemporaryAssignBufferization(mlir::MLIRContext *ctx,
                               mlir::AliasAnalysis &aliasAnalysis)
      : OpRewritePattern{ctx}, aliasAnalysis{aliasAnalysis} {}

  llvm::LogicalResult
  matchAndRewrite(hlfir::AssignOp assign,
                  mlir::PatternRewriter &rewriter) const override;

private:
  mlir::AliasAnalysis &aliasAnalysis;
};

/// Follow declarations and designators beginning from alloc. Permit
/// only stores and assignments to this storage. Every use of the storage
/// must lie strictly between alloc and asExpr. The caller must establish
/// that alloc precedes asExpr in the same block.
static bool hasOnlySupportedTemporaryUses(fir::AllocMemOp alloc,
                                          hlfir::AsExprOp asExpr,
                                          mlir::Type elementType,
                                          hlfir::DeclareOp expectedDeclare) {
  llvm::SmallVector<mlir::Value> worklist{alloc.getResult()};
  llvm::SmallPtrSet<mlir::Operation *, 4> visited;
  auto enqueueResults = [&](mlir::Operation *op) {
    if (visited.insert(op).second)
      // Check every result of the operation, including both results of a
      // hlfir.declare.
      llvm::append_range(worklist, op->getResults());
  };
  while (!worklist.empty()) {
    mlir::Value value = worklist.pop_back_val();
    for (mlir::Operation *user : value.getUsers()) {
      if (user == asExpr.getOperation())
        continue;
      // For a nested use, compare the enclosing operation in alloc's block
      // (e.g. the loop containing an element store) with the endpoints.
      mlir::Operation *ancestor =
          alloc->getBlock()->findAncestorOpInBlock(*user);
      if (!ancestor || !alloc->isBeforeInBlock(ancestor) ||
          !ancestor->isBeforeInBlock(asExpr))
        return false;
      if (auto declare = mlir::dyn_cast<hlfir::DeclareOp>(user)) {
        // Ensure only a single declare consumes anything encountered while
        // following uses of alloc through declarations and designators.
        if (declare != expectedDeclare)
          return false;
        enqueueResults(user);
        continue;
      }

      if (auto designate = mlir::dyn_cast<hlfir::DesignateOp>(user)) {
        if (designate.getMemref() != value ||
            (designate.getType() != fir::ReferenceType::get(elementType) &&
             designate.getType() != fir::BoxType::get(elementType)))
          return false;
        enqueueResults(user);
        continue;
      }

      if (auto store =
              mlir::dyn_cast<fir::FortranObjectStoreOpInterface>(user)) {
        llvm::SmallVector<fir::StoredValue, 1> stored;
        store.getStoredValues(stored);
        if (stored.size() != 1)
          return false;

        const fir::StoredValue &write = stored.front();
        if (write.source.kind != fir::StoredSourceKind::Operand ||
            write.locations.size() != 1 ||
            !write.locations.front().destination ||
            write.locations.front().destination->get() != value)
          return false;

        mlir::Type sourceType = write.source.operand->get().getType();
        if (auto assign = mlir::dyn_cast<hlfir::AssignOp>(user)) {
          if ((!fir::isa_trivial(sourceType) ||
               assign.isAllocatableAssignment()))
            return false;
        } else if (sourceType != elementType) {
          return false;
        }
        continue;
      }
      return false;
    }
  }
  return true;
}

/// Check that the destination is neither accessed nor freed strictly between
/// alloc and assign. Unknown effects are rejected as well.
static bool isDestinationUntouchedAndLive(fir::AllocMemOp alloc,
                                          hlfir::AssignOp assign,
                                          mlir::Value dest,
                                          mlir::AliasAnalysis &aliasAnalysis) {
  for (mlir::Operation *op = alloc->getNextNode(); op != assign;
       op = op->getNextNode()) {
    if (aliasAnalysis.getModRef(op, dest).isModOrRef())
      return false;
    // ModRef ignores free effects. Reject deallocation so the destination
    // remains live throughout.
    auto effects = mlir::getEffectsRecursively(op);
    if (!effects)
      return false;
    for (const auto &effect : *effects)
      if (mlir::isa<mlir::MemoryEffects::Free>(effect.getEffect()) &&
          (!effect.getValue() ||
           !aliasAnalysis.alias(effect.getValue(), dest).isNo()))
        return false;
  }
  return true;
}

/// Recursively check if the operation and its operands can be moved before
/// anchor in the same block.
/// Return the operations to be hoisted in the order they should be hoisted.
/// E.G. in the following code:
/// 1: %1:2 = hlfir.declare
/// 2: %2 = fir.allocmem
/// 3: %3 = fir.shape
/// 4: %4 = hlfir.designate %1#0 (...)  shape %3
/// Trying to hoist operation 4 to before operation 2 would return:
/// [operation 3, operation 4].
/// An empty return value indicates the operation cannot be hoisted.
llvm::SmallSetVector<mlir::Operation *, 8>
canHoistOpBefore(mlir::Operation *op, mlir::Operation *anchor,
                 mlir::DominanceInfo &dominance, int depthLimit) {
  if (depthLimit <= 0)
    return {};

  if (op == anchor || op->getBlock() != anchor->getBlock() ||
      !dominance.properlyDominates(anchor, op))
    return {};

  // Region-bearing operations may capture values that are not explicit
  // operands.
  if (op->getNumRegions() != 0 || op->hasTrait<mlir::OpTrait::IsTerminator>() ||
      !mlir::isMemoryEffectFree(op))
    return {};

  // Every operand must be available immediately before anchor or hoistable to
  // there.
  llvm::SmallSetVector<mlir::Operation *, 8> toHoist;
  for (mlir::Value operand : op->getOperands()) {
    if (!dominance.properlyDominates(operand, anchor)) {
      llvm::SmallSetVector<mlir::Operation *, 8> result = canHoistOpBefore(
          operand.getDefiningOp(), anchor, dominance, depthLimit - 1);
      if (result.empty())
        return {};
      toHoist.insert(result.begin(), result.end());
    }
  }
  toHoist.insert(op);
  return toHoist;
}

llvm::LogicalResult TemporaryAssignBufferization::matchAndRewrite(
    hlfir::AssignOp assign, mlir::PatternRewriter &rewriter) const {
  if (assign.isAllocatableAssignment())
    return rewriter.notifyMatchFailure(assign,
                                       "Assign op must be non-allocatable");
  auto asExpr = assign.getRhs().getDefiningOp<hlfir::AsExprOp>();
  if (!asExpr || !asExpr.isMove())
    return rewriter.notifyMatchFailure(assign,
                                       "Assign op does not have a preceding "
                                       "as_expr move op");

  // Find the alloc creating the temporary.
  auto declare = asExpr.getVar().getDefiningOp<hlfir::DeclareOp>();
  if (!declare)
    return rewriter.notifyMatchFailure(assign,
                                       "expected temporary declaration");

  // The temporary array must have default lower bounds.
  if (hlfir::Entity{declare.getBase()}.mayHaveNonDefaultLowerBounds()) {
    return rewriter.notifyMatchFailure(
        assign, "expected temporary with default lower bounds");
  }

  mlir::Value storage = declare.getMemref();
  auto alloc = storage.getDefiningOp<fir::AllocMemOp>();
  if (!alloc || !alloc.getResult().hasOneUse())
    return rewriter.notifyMatchFailure(
        assign, "expected allocation used only by temporary declaration");

  // Ensure the temporary is a trivial type with known shape and non-dynamic
  // extents.
  auto tempArrayType =
      mlir::dyn_cast<fir::SequenceType>(fir::unwrapRefType(storage.getType()));
  auto lhsType = assign.getLhs().getType();
  if (!tempArrayType || fir::sequenceWithNonConstantShape(tempArrayType) ||
      !fir::isa_trivial(tempArrayType.getEleTy()) ||
      (lhsType != fir::ReferenceType::get(tempArrayType) &&
       lhsType != fir::BoxType::get(tempArrayType)))
    return rewriter.notifyMatchFailure(
        assign, "expected matching array reference or box destination");

  // Only the assign given as argument and one destroy may consume the result
  // of as_expr.
  hlfir::DestroyOp destroy;
  for (mlir::Operation *user : asExpr->getUsers()) {
    if (auto candidate = mlir::dyn_cast<hlfir::DestroyOp>(user)) {
      if (destroy)
        return rewriter.notifyMatchFailure(
            assign, "as_expr result has multiple destroy users");
      destroy = candidate;
    } else if (user != assign.getOperation()) {
      return rewriter.notifyMatchFailure(
          assign,
          "as_expr result has a user other than the assignment or destroy");
    }
  }
  if (!destroy)
    return rewriter.notifyMatchFailure(
        assign, "expected as_expr result to be consumed by a destroy");

  // Ensure the lifetime endpoints are in the same block so helper functions
  // can easily check bounds. Construction of the temporary itself may occur
  // in nested regions, such as loops.
  if (alloc->getBlock() != assign->getBlock() ||
      asExpr->getBlock() != assign->getBlock() ||
      destroy->getBlock() != assign->getBlock())
    return rewriter.notifyMatchFailure(
        assign, "temporary lifetime endpoints are not in the same block");

  mlir::DominanceInfo dominance;
  if (!dominance.properlyDominates(alloc.getOperation(), asExpr) ||
      !dominance.properlyDominates(asExpr.getOperation(), assign) ||
      !dominance.properlyDominates(assign, destroy))
    return rewriter.notifyMatchFailure(
        assign, "expected temporary lifetime order: alloc, as_expr, assign, "
                "destroy");

  hlfir::DesignateOp designateToHoist;
  llvm::SmallSetVector<mlir::Operation *, 8> opsToHoist;
  mlir::Value dest = assign.getLhs();
  // The destination address must be available when the temporary is
  // allocated.
  if (!dominance.properlyDominates(assign.getLhs(), alloc.getOperation())) {
    // Constructors for sections of an array may produce patterns of the form:
    //   %dest:2 = hlfir.declare
    //   ... initialize elements of %tmp ...
    //   %expr = hlfir.as_expr %tmp move %mustFree
    //   %section = hlfir.designate %dest#0
    //   hlfir.assign %expr to %section
    //   hlfir.destroy %expr
    // Hoisting the designate (and its eligible operands) to directly before the
    // alloc creating the temporary may allow this pattern to apply.
    auto destDesignate = assign.getLhs().getDefiningOp<hlfir::DesignateOp>();
    if (!destDesignate)
      return rewriter.notifyMatchFailure(
          assign, "expected destination to properly dominate the temporary");

    hlfir::DeclareOp destDeclare =
        destDesignate.getMemref().getDefiningOp<hlfir::DeclareOp>();
    opsToHoist =
        canHoistOpBefore(destDesignate, alloc.getOperation(), dominance, 3);
    if (!destDeclare || opsToHoist.empty())
      return rewriter.notifyMatchFailure(
          assign, "expected destination to properly dominate the temporary");

    designateToHoist = destDesignate;
    dest = destDeclare.getBase();
  }

  if (!hasOnlySupportedTemporaryUses(alloc, asExpr, tempArrayType.getEleTy(),
                                     declare))
    return rewriter.notifyMatchFailure(
        assign, "temporary has unsupported uses or uses outside its "
                "construction interval");
  if (!isDestinationUntouchedAndLive(alloc, assign, dest, aliasAnalysis))
    return rewriter.notifyMatchFailure(
        assign, "cannot prove destination remains untouched and live between "
                "temporary allocation and assignment");

  // Matching has succeeded.

  if (!opsToHoist.empty()) {
    for (mlir::Operation *operation : opsToHoist)
      rewriter.moveOpBefore(operation, alloc);
  }
  // To account for destination arrays which have non-default lower bounds,
  // create a view which rebases their lower bounds to the default, matching
  // the temporary.
  mlir::Location loc = alloc.getLoc();
  fir::FirOpBuilder builder(rewriter, alloc.getOperation());
  builder.setInsertionPoint(alloc);

  // Create a boxed reference value, which is accepted by fir.box
  mlir::Value box =
      designateToHoist
          ? hlfir::genVariableBox(loc, builder,
                                  hlfir::Entity{designateToHoist.getResult()})
          : hlfir::genVariableBox(loc, builder, hlfir::Entity{dest});

  // Rebase every dimension to lower bound 1.
  mlir::Value one =
      builder.createIntegerConstant(loc, builder.getIndexType(), 1);
  unsigned rank = hlfir::Entity{box}.getRank();
  llvm::SmallVector<mlir::Value> lowerBounds(rank, one);
  mlir::Value shift = builder.genShift(loc, lowerBounds);

  mlir::Value rebased = fir::ReboxOp::create(builder, loc, box.getType(), box,
                                             shift, /*slice=*/mlir::Value{});

  rewriter.replaceOp(declare, {rebased, rebased});
  rewriter.eraseOp(alloc);
  rewriter.eraseOp(assign);
  rewriter.eraseOp(destroy);
  rewriter.eraseOp(asExpr);

  return mlir::success();
}

class OptimizedBufferizationPass
    : public hlfir::impl::OptimizedBufferizationBase<
          OptimizedBufferizationPass> {
public:
  void runOnOperation() override {
    auto &aliasAnalysis = getAnalysis<mlir::AliasAnalysis>();
    aliasAnalysis.addAnalysisImplementation(fir::AliasAnalysis{});

    mlir::MLIRContext *context = &getContext();

    mlir::GreedyRewriteConfig config;
    // Prevent the pattern driver from merging blocks
    config.setRegionSimplificationLevel(
        mlir::GreedySimplifyRegionLevel::Disabled);
    config.setUseTopDownTraversal(true);

    mlir::RewritePatternSet patterns(context);
    // TODO: right now there's one conflict between ElementalAssignBufferization
    // and EvaluateIntoMemoryAssignBufferization that requires the pass order to
    // be top-down, but it might be better to run this pass on hlfir.assign
    // operations and decide which transformation to apply
    // at one place (e.g. we may use some heuristics and
    // choose different optimization strategies).
    // This requires small code reordering in ElementalAssignBufferization.
    patterns.insert<ElementalAssignBufferization>(context, aliasAnalysis);
    patterns.insert<BroadcastAssignBufferization>(context);
    patterns.insert<EvaluateIntoMemoryAssignBufferization>(context,
                                                           aliasAnalysis);
    patterns.insert<TemporaryAssignBufferization>(context, aliasAnalysis);

    if (mlir::failed(mlir::applyPatternsGreedily(
            getOperation(), std::move(patterns), config))) {
      mlir::emitError(getOperation()->getLoc(),
                      "failure in HLFIR optimized bufferization");
      signalPassFailure();
    }
  }
};
} // namespace
