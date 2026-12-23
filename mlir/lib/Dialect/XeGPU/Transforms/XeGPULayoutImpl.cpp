//===---- XeGPULayoutImpl.cpp - MLIR Utilities for XeGPUOps
//------------------===//
//
// Part of the MLIR Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements layout utility functions for XeGPU dialect
// transformation.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/XeGPU/Transforms/XeGPULayoutImpl.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/XeGPU/IR/XeGPU.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/FormatVariadic.h"
#include <cstdint>
#include <functional>
#include <numeric>

using namespace mlir;

SmallVector<NamedAttribute>
xegpu::dropSgLayoutAndDataOnAttrs(ArrayRef<NamedAttribute> attrs) {
  SmallVector<NamedAttribute> out;
  out.reserve(attrs.size());

  for (auto attr : attrs) {
    if (auto dist = dyn_cast<xegpu::DistributeLayoutAttr>(attr.getValue())) {
      auto newLayout = dist.dropSgLayoutAndData();
      if (newLayout)
        out.emplace_back(attr.getName(), newLayout);
    } else {
      out.push_back(attr);
    }
  }

  return out;
}

SmallVector<NamedAttribute>
xegpu::dropInstDataOnAttrs(ArrayRef<NamedAttribute> attrs) {
  SmallVector<NamedAttribute> out;
  out.reserve(attrs.size());

  for (auto attr : attrs) {
    if (auto dist = dyn_cast<xegpu::DistributeLayoutAttr>(attr.getValue())) {
      auto newLayout = dist.dropInstData();
      if (newLayout)
        out.emplace_back(attr.getName(), newLayout);
    } else {
      out.push_back(attr);
    }
  }

  return out;
}

void xegpu::dropInstDataOnInherentAttrs(Operation *op) {
  op->getName().walkInherentAttrs(op, [](StringRef, Attribute &attr) {
    if (auto dist = dyn_cast<xegpu::DistributeLayoutAttr>(attr))
      attr = dist.dropInstData();
  });
}

/// Return whether every target recorded for `region` has been visited.
static bool isReady(Region *region,
                    const DenseMap<Region *, SmallPtrSet<Region *, 2>> &targets,
                    const SetVector<Region *> &visitedRegions) {
  auto it = targets.find(region);
  if (it == targets.end())
    return true;
  for (Region *target : it->second)
    if (!visitedRegions.contains(target))
      return false;
  return true;
}

/// Order regions for walkBackward, preferring successors before predecessors
/// and breaking ties by reverse region order.
static SmallVector<Region *> getBackwardRegionOrder(Operation *op) {
  SmallVector<Region *> regions;
  for (Region &region : llvm::reverse(op->getRegions()))
    regions.push_back(&region);
  auto regionOp = dyn_cast<RegionBranchOpInterface>(op);
  if (!regionOp)
    return regions;

  // Track inter-region edges and exits to the parent op. Ignore self-edges.
  DenseMap<Region *, SmallPtrSet<Region *, 2>> targets;
  SmallPtrSet<Region *, 2> exits;
  for (Region *region : regions) {
    SmallVector<RegionSuccessor> successors;
    regionOp.getSuccessorRegions(*region, successors);
    for (const RegionSuccessor &successor : successors) {
      if (successor.isOperation())
        exits.insert(region);
      else if (successor.getSuccessor() != region)
        targets[region].insert(successor.getSuccessor());
    }
  }

  SetVector<Region *> visitedRegions;
  while (visitedRegions.size() < regions.size()) {
    // If no region is ready, every unvisited region is on a cycle (e.g.
    // scf.while before <-> after). Break it at an exit region when possible:
    // its consumers outside the op are already visited, and its in-cycle
    // successor is then visited after it, like a use across a loop back edge.
    // Returns the first unvisited region that satisfies `pred`, or null.
    auto findFirst = [&](auto pred) -> Region * {
      for (Region *region : regions)
        if (!visitedRegions.contains(region) && pred(region))
          return region;
      return nullptr;
    };
    Region *chosen = findFirst([&](Region *region) {
      return isReady(region, targets, visitedRegions);
    });
    if (!chosen)
      chosen =
          findFirst([&](Region *region) { return exits.contains(region); });
    if (!chosen)
      chosen = findFirst([](Region *) { return true; });
    visitedRegions.insert(chosen);
  }
  return visitedRegions.takeVector();
}

/// Visits the ops of `region` backward; see xegpu::walkBackward.
static void walkRegionBackward(Region &region,
                               xegpu::BackwardLayoutVisitor &visitor) {
  if (region.empty())
    return;
  // CFG post-order visits successor blocks first, except across back edges.
  llvm::ReversePostOrderTraversal<Region *> rpot(&region);
  SmallVector<Block *> blocks(rpot.begin(), rpot.end());
  for (Block *block : llvm::reverse(blocks)) {
    for (Operation &op : llvm::reverse(*block)) {
      auto walkNestedRegions = [&]() {
        for (Region *nested : getBackwardRegionOrder(&op))
          walkRegionBackward(*nested, visitor);
      };
      walkNestedRegions();
      auto terminator = dyn_cast<RegionBranchTerminatorOpInterface>(&op);
      if (terminator && isa<RegionBranchOpInterface>(op.getParentOp())) {
        visitor.visitTerminator(terminator);
      } else if (auto regionOp = dyn_cast<RegionBranchOpInterface>(&op)) {
        visitor.visitRegionOp(regionOp);
        // Pipelined loops pass values along iter_arg chains; each walk moves a
        // layout request back one iter_arg: allow region args + 1 walks.
        unsigned numRegionArgs = 0;
        for (Region &region : op.getRegions())
          numRegionArgs += region.getNumArguments();
        for (unsigned i = 0;
             i < numRegionArgs + 1 && visitor.shouldRevisitRegions(regionOp);
             ++i) {
          walkNestedRegions();
          visitor.visitRegionOp(regionOp);
        }
      } else {
        visitor.visitRegularOp(&op);
      }
    }
  }
}

void xegpu::walkBackward(Operation *root, BackwardLayoutVisitor &visitor) {
  root->walk([&](FunctionOpInterface funcOp) {
    if (!funcOp.isExternal())
      walkRegionBackward(funcOp.getFunctionBody(), visitor);
  });
}

static xegpu::DistributeLayoutAttr getLayoutFromUsePoints(Value result) {
  xegpu::DistributeLayoutAttr layout = nullptr;
  for (OpOperand &use : result.getUses()) {
    if (auto tmpLayout = xegpu::getDistributeLayoutAttr(use)) {
      if (!layout)
        layout = tmpLayout;
      break;
    }
  }
  return layout;
}

static xegpu::DistributeLayoutAttr
getSliceParentOnDims(xegpu::SliceAttr sliceLayout,
                     ArrayRef<int64_t> reductionDims);

static constexpr unsigned kMaxRematerializableChainOps = 16;

/// Accept pure vector generators and elementwise ops that preserve vector
/// shape. Generators have no vector operands; elementwise ops share their
/// result layout with their vector operands, so the chain needs no layout
/// inference.
static bool isLayoutPreservingVectorProducer(Operation *op) {
  if (op->getNumResults() != 1 || op->getNumRegions() != 0 ||
      !isa<VectorType>(op->getResult(0).getType()) || !isMemoryEffectFree(op))
    return false;
  if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
    auto value = dyn_cast<DenseElementsAttr>(constant.getValue());
    return value && value.isSplat();
  }
  if (isa<vector::StepOp, vector::CreateMaskOp>(op))
    return true;
  if (auto broadcast = dyn_cast<vector::BroadcastOp>(op))
    return !isa<VectorType>(broadcast.getSource().getType());
  return OpTrait::hasElementwiseMappableTraits(op);
}

/// Collect each eligible producer once, producers first, for cloning with an
/// IRMapping. Reject chains exceeding the duplication limit or reaching an
/// unsupported producer or vector block argument.
static bool collectRematerializableChain(Operation *root,
                                         SmallVectorImpl<Operation *> &chain) {
  // Re-push each op below its producers to obtain an iterative post-order walk.
  SmallVector<std::pair<Operation *, bool>> worklist{{root, false}};
  DenseSet<Operation *> visited;
  while (!worklist.empty()) {
    auto [op, expanded] = worklist.pop_back_val();
    if (expanded) {
      chain.push_back(op);
      continue;
    }
    if (!visited.insert(op).second)
      continue;
    if (visited.size() > kMaxRematerializableChainOps ||
        !isLayoutPreservingVectorProducer(op))
      return false;
    worklist.emplace_back(op, true);
    for (Value operand : op->getOperands()) {
      if (!isa<VectorType>(operand.getType()))
        continue;
      Operation *producer = operand.getDefiningOp();
      if (!producer)
        return false;
      if (!visited.contains(producer))
        worklist.emplace_back(producer, false);
    }
  }
  return true;
}

bool xegpu::isTriviallyRematerializable(Operation *op) {
  if (!op)
    return false;
  SmallVector<Operation *> chain;
  return collectRematerializableChain(op, chain);
}

Value xegpu::rematerialize(OpBuilder &builder, Value value) {
  Operation *producer = value.getDefiningOp();
  SmallVector<Operation *> chain;
  if (!producer || !collectRematerializableChain(producer, chain))
    return nullptr;
  // Clone producers first so vector operands map to clones; scalars stay
  // shared.
  OpBuilder::InsertionGuard guard(builder);
  IRMapping mapping;
  for (Operation *op : chain) {
    builder.setInsertionPointAfter(op);
    Operation *clone = builder.clone(*op, mapping);
    removeLayoutAttrs(clone);
  }
  return mapping.lookup(value);
}

// For regular operations: First the result layouts are propagated from uses.
// Then the result layouts are propagated to uses (operands).
static void propagateResultsToRegularOperands(Operation *op) {
  if (op->getNumResults() == 0)
    return;
  if (op->getNumResults() > 1 && !isa<vector::DeinterleaveOp>(op))
    return;
  OpResult result = op->getResult(0);
  xegpu::DistributeLayoutAttr resLayout = getLayoutFromUsePoints(result);
  Type resultType = result.getType();

  if (!resLayout)
    return;

  // A reduction result is sliced on the reduction dims, but its use may slice
  // the same layout on other dims: a shape_cast from 1x16 to 1x1x16 does not
  // tell which unit dim was expanded. Permute the parent to match the op.
  auto reduction = dyn_cast<vector::MultiDimReductionOp>(op);
  if (reduction) {
    ArrayRef<int64_t> reductionDims = reduction.getReductionDims();
    auto slice = dyn_cast<xegpu::SliceAttr>(resLayout);
    if (!slice)
      return;
    if (slice.getDims().asArrayRef() != reductionDims) {
      xegpu::DistributeLayoutAttr parent =
          getSliceParentOnDims(slice, reductionDims);
      if (!parent ||
          parent.getRank() != reduction.getSourceVectorType().getRank())
        return;
      resLayout = xegpu::SliceAttr::get(
          op->getContext(), parent,
          DenseI64ArrayAttr::get(op->getContext(), reductionDims));
    }
  }

  // Recover layout for TensorDesc type results by updating the type to include
  // the layout.
  if (auto tdescTy = dyn_cast<xegpu::TensorDescType>(resultType);
      tdescTy && !tdescTy.getLayoutAttr())
    xegpu::setTensorDescLayout(result, resLayout);

  // Recover layout for vector type results, or for multi-reduction ops which
  // may reduce to a scalar that still needs a layout.
  if (isa<VectorType>(resultType) || reduction)
    xegpu::setTemporaryLayout(result, resLayout);

  if (isa<vector::DeinterleaveOp>(op))
    xegpu::setTemporaryLayout(op->getResult(1), resLayout);

  for (OpOperand &opr : op->getOpOperands()) {
    xegpu::DistributeLayoutAttr operandLayout =
        xegpu::inferSourceLayoutFromResultForNonAnchorOp(opr, resLayout);
    // The scalar accumulator of a reduction may be the result of another one,
    // which needs the layout too.
    if ((isa<VectorType>(opr.get().getType()) || reduction) && operandLayout)
      xegpu::setTemporaryLayout(opr, operandLayout);
  }
}

void xegpu::propagateRegionResultsToYieldOperands(
    RegionBranchTerminatorOpInterface terminator,
    GetLayoutFnTy getLayoutOfValue, SetOperandLayoutFnTy setOperandLayout) {
  auto regionOp = dyn_cast<RegionBranchOpInterface>(terminator->getParentOp());
  if (!regionOp)
    return;
  RegionBranchSuccessorMapping mapping;
  regionOp.getSuccessorOperandInputMapping(mapping,
                                           RegionBranchPoint(terminator));
  for (const auto &[successorOperand, successorInputs] : mapping) {
    if (!xegpu::isLayoutCarrierType(successorOperand->get().getType()))
      continue;
    // Prefer the layout of a region argument, e.g. a loop's iter_arg.
    xegpu::DistributeLayoutAttr layout;
    for (auto arg : llvm::make_isa_range<BlockArgument>(successorInputs))
      if ((layout = getLayoutOfValue(arg)))
        break;
    // Otherwise the region result's (an operand feeds at most one).
    if (!layout)
      for (Value input : successorInputs)
        if (isa<OpResult>(input))
          layout = getLayoutOfValue(input);
    setOperandLayout(*successorOperand, layout);
  }
}

// Propagate layout from region arguments to region op's init operands. This
// sets the temporary layout for region arguments and init operands.
LogicalResult
xegpu::propagateRegionArgsToInits(mlir::RegionBranchOpInterface regionOp,
                                  xegpu::GetLayoutFnTy getLayoutOfValue,
                                  SetOperandLayoutFnTy setOperandLayout,
                                  SetTDescArgLayoutFnTy setTDescArgLayout) {
  // Iterate all regions of the region op. For each block argument that has a
  // layout (obtained via `getLayoutOfValue`), trace back to find the
  // corresponding init operand of the regionOp and set the layout on it.
  // This works generically for scf.for, scf.while, and other
  // RegionBranchOpInterface ops.
  for (Region &region : regionOp->getRegions()) {
    RegionSuccessor regionSuccessor(&region);
    // Use getSuccessorInputs to get the block arguments that correspond to
    // predecessor operands. This correctly handles ops like scf.for where
    // the induction variable is a block arg but not a successor input.
    ValueRange successorInputs = regionOp.getSuccessorInputs(regionSuccessor);
    for (auto [inputIdx, regionArg] : llvm::enumerate(successorInputs)) {
      auto layout = getLayoutOfValue(regionArg);
      if (!layout)
        continue;

      // Pass on the layout of tensor_desc block args (it ends up in the type).
      if (auto tdescTy = dyn_cast<xegpu::TensorDescType>(regionArg.getType());
          tdescTy && !tdescTy.getLayoutAttr())
        setTDescArgLayout(cast<BlockArgument>(regionArg), layout);

      // Pass on the layout of region op operands, like scf.for's init operands.
      // Find all predecessor values that flow into this block argument.
      SmallVector<Value> predValues;
      regionOp.getPredecessorValues(regionSuccessor, inputIdx, predValues);
      for (Value predVal : predValues) {
        // Match predecessor value to an operand of the regionOp.
        for (OpOperand &operand : regionOp->getOpOperands()) {
          if (operand.get() == predVal)
            setOperandLayout(operand, layout);
        }
      }
    }
  }
  return success();
}

// Prerequisite for Layout Recovery
// It relies on the following invariant:
// 1. there is no layout conflict between different uses of the same definition.
// 2. each definition has a well-defined layout requirement at its use point.
//     - Every definition must have at least one use that appears after it in
//     topological order.
//     - TODO: If a definition has no such use (e.g., a loop result or region
//     output), an explicit convert_layout operation is inserted to create a
//     use.
//     - Only the result of convert_layout is permitted to have no subsequent
//     use.
//
// The recovery proceeds by scanning the operation in reverse topological order
// as follows:
//    For regular operations: First the result layouts are propagated from uses.
//      Then the result layouts are propagated to operands.
//
//    For region operations (e.g., loops):
//       - A terminator operand takes the layout of the region argument it
//       feeds (from while op's cond region), or else of the region result
//       (from their use points).
//       - The region op, visited after its regions, sets its result layouts
//       from their use points and its init operands from the region
//       arguments.
namespace {
/// Recover temporary layouts through the shared backward walk.
struct LayoutRecovery final : public xegpu::BackwardLayoutVisitor {
  void visitTerminator(RegionBranchTerminatorOpInterface terminator) override {
    xegpu::propagateRegionResultsToYieldOperands(
        terminator, getLayoutFromUsePoints,
        xegpu::setTemporaryLayout<OpOperand>);
  }
  void visitRegionOp(RegionBranchOpInterface regionOp) override {
    // The region results take the layout of their uses.
    for (OpResult result : regionOp->getResults()) {
      xegpu::DistributeLayoutAttr layout = getLayoutFromUsePoints(result);
      if (!layout)
        continue;
      xegpu::setTemporaryLayout(result, layout);
      if (auto tdescTy = dyn_cast<xegpu::TensorDescType>(result.getType());
          tdescTy && !tdescTy.getLayoutAttr())
        xegpu::setTensorDescLayout(result, layout);
    }
    (void)xegpu::propagateRegionArgsToInits(
        regionOp, getLayoutFromUsePoints, xegpu::setTemporaryLayout<OpOperand>,
        xegpu::setTensorDescLayout);
  }
  void visitRegularOp(Operation *op) override {
    if (!isa<xegpu::AnchorLayoutInterface>(op))
      propagateResultsToRegularOperands(op);
  }
};
} // namespace

bool xegpu::recoverTemporaryLayouts(Operation *rootOp) {
  removeTemporaryLayoutAttrs(rootOp);
  LayoutRecovery recovery;
  walkBackward(rootOp, recovery);
  return true;
}

template <typename T, typename>
void xegpu::removeLayoutAttr(const T &operandOrResult) {
  Operation *owner = operandOrResult.getOwner();
  std::string name = xegpu::getTemporaryLayoutName(operandOrResult);
  if (owner->hasDiscardableAttrOfType<DistributeLayoutAttr>(name))
    owner->removeDiscardableAttr(name);
}

// Explicit instantiation for OpResult
template void
xegpu::removeLayoutAttr<mlir::OpResult>(const mlir::OpResult &result);

// Explicit instantiation for OpOperand
template void
xegpu::removeLayoutAttr<mlir::OpOperand>(const mlir::OpOperand &operand);

void xegpu::removeLayoutAttrs(Operation *op) {
  op->walk([&](Operation *nestOp) {
    // Remove all attributes of DistributeLayoutAttr type
    SmallVector<StringAttr> attrsToRemove;
    for (auto namedAttr : nestOp->getDiscardableAttrDictionary().getValue()) {
      if (isa<DistributeLayoutAttr>(namedAttr.getValue()))
        attrsToRemove.push_back(namedAttr.getName());
    }
    for (auto attrName : attrsToRemove)
      nestOp->removeDiscardableAttr(attrName);
  });
}

void xegpu::removeTemporaryLayoutAttrs(Operation *op) {
  op->walk([&](Operation *nestOp) {
    SmallVector<StringAttr> attrsToRemove;
    for (auto namedAttr : nestOp->getDiscardableAttrDictionary().getValue()) {
      if (isa<xegpu::DistributeLayoutAttr>(namedAttr.getValue()))
        attrsToRemove.push_back(namedAttr.getName());
    }
    for (auto attrName : attrsToRemove)
      nestOp->removeDiscardableAttr(attrName);
  });
}

static xegpu::LayoutAttr buildInstDataLayoutWithLane(
    mlir::MLIRContext *context, ArrayRef<int64_t> instData,
    ArrayRef<int64_t> laneLayout, ArrayRef<int64_t> laneData,
    DenseI32ArrayAttr orderAttr = nullptr) {
  auto toI32Attr = [&](auto range) {
    SmallVector<int32_t> v(range.begin(), range.end());
    return DenseI32ArrayAttr::get(context, v);
  };
  return xegpu::LayoutAttr::get(context, /*sg_layout=*/nullptr,
                                /*sg_data=*/nullptr, toI32Attr(instData),
                                toI32Attr(laneLayout), toI32Attr(laneData),
                                orderAttr);
}

static bool isValidLaneLayout(ArrayRef<int64_t> dataShape,
                              ArrayRef<int64_t> laneLayout,
                              ArrayRef<int64_t> laneData) {
  return !llvm::any_of(llvm::seq<int>(0, dataShape.size()), [&](int dim) {
    return dataShape[dim] % (laneLayout[dim] * laneData[dim]) != 0;
  });
}

static xegpu::LayoutAttr
buildLaneLayout(mlir::MLIRContext *context, ArrayRef<int64_t> laneLayout,
                ArrayRef<int64_t> laneData,
                DenseI32ArrayAttr orderAttr = nullptr) {
  auto toI32Attr = [&](auto range) {
    SmallVector<int32_t> v(range.begin(), range.end());
    return DenseI32ArrayAttr::get(context, v);
  };
  return xegpu::LayoutAttr::get(context, /*sg_layout=*/nullptr,
                                /*sg_data=*/nullptr,
                                /*inst_data=*/nullptr, toI32Attr(laneLayout),
                                toI32Attr(laneData), orderAttr);
}

static xegpu::LayoutAttr
buildLayout(mlir::MLIRContext *context, ArrayRef<int64_t> sgLayout,
            ArrayRef<int64_t> sgData, ArrayRef<int64_t> instData,
            ArrayRef<int64_t> laneLayout, ArrayRef<int64_t> laneData,
            DenseI32ArrayAttr orderAttr = nullptr) {
  auto toI32Attr = [&](auto range) {
    SmallVector<int32_t> v(range.begin(), range.end());
    return DenseI32ArrayAttr::get(context, v);
  };
  return xegpu::LayoutAttr::get(
      context, sgLayout.empty() ? nullptr : toI32Attr(sgLayout),
      sgData.empty() ? nullptr : toI32Attr(sgData),
      instData.empty() ? nullptr : toI32Attr(instData),
      laneLayout.empty() ? nullptr : toI32Attr(laneLayout),
      laneData.empty() ? nullptr : toI32Attr(laneData), orderAttr);
}

static xegpu::LayoutAttr buildSgLayout(mlir::MLIRContext *context,
                                       ArrayRef<int64_t> wgTileShape,
                                       ArrayRef<int64_t> sgLayout,
                                       int dimK = -1,
                                       DenseI32ArrayAttr orderAttr = nullptr) {
  SmallVector<int64_t> sgData(sgLayout.size());
  for (int dim = 0; dim < (int)sgLayout.size(); ++dim) {
    if (dim == dimK)
      sgData[dim] = wgTileShape[dim];
    else
      sgData[dim] = wgTileShape[dim] / sgLayout[dim];
  }
  return buildLayout(context, sgLayout, sgData,
                     /*inst_data=*/{}, /*lane_layout=*/{},
                     /*lane_data=*/{}, /*order=*/nullptr);
}

/// Builds a layout from `sgLayout` and the given inst_data / lane_layout /
/// lane_data, the lane fields being optional. Returns null if a subgroup tile
/// of `sgLayout` is not a whole number of instruction tiles.
static xegpu::DistributeLayoutAttr buildSgLayoutWithInstData(
    xegpu::DistributeLayoutAttr sgLayout, ArrayRef<int64_t> instData,
    ArrayRef<int64_t> laneLayout, ArrayRef<int64_t> laneData) {
  SmallVector<int64_t> sgData = sgLayout.getEffectiveSgDataAsInt();
  if (sgData.size() != instData.size() ||
      !llvm::all_of(llvm::zip_equal(sgData, instData), [](auto sizes) {
        return std::get<0>(sizes) % std::get<1>(sizes) == 0;
      }))
    return nullptr;
  auto layout = sgLayout.setInstData(instData);
  // The lane fields of `sgLayout`, if any, are for its own inst_data.
  if (laneLayout.empty())
    return layout.dropLaneLayoutAndData();
  return layout.setLaneLayoutAndData(laneLayout, laneData);
}

/// Returns true if the lane_layout of `layout` numbers its lanes the same way
/// with the order of `other`. The position of unit dims in an order does not
/// matter: for lane_layout = [1, 16], [0, 1] and [1, 0] are equivalent. Without
/// a lane_layout, any order is.
static bool hasEquivalentLaneOrder(xegpu::DistributeLayoutAttr layout,
                                   xegpu::DistributeLayoutAttr other) {
  SmallVector<int64_t> laneLayout = layout.getEffectiveLaneLayoutAsInt();
  if (laneLayout.empty())
    return true;
  if (layout.getRank() != other.getRank())
    return false;
  auto isUnitDim = [&](int64_t dim) { return laneLayout[dim] == 1; };
  SmallVector<int64_t> order = layout.getEffectiveOrderAsInt();
  SmallVector<int64_t> otherOrder = other.getEffectiveOrderAsInt();
  llvm::erase_if(order, isUnitDim);
  llvm::erase_if(otherOrder, isUnitDim);
  return order == otherOrder;
}

/// Infers the source layout attribute for a broadcast operation given the
/// result layout attribute, result shape, source shape.
xegpu::DistributeLayoutAttr
xegpu::inferBroadcastSourceLayout(xegpu::DistributeLayoutAttr resLayout,
                                  ArrayRef<int64_t> resShape,
                                  ArrayRef<int64_t> srcShape) {

  SmallVector<int64_t> bcastDims;
  size_t dimDiff = resShape.size() - srcShape.size();
  auto bcastSourceLayout = resLayout;

  // Right-aligned source in result, look for stretched unit dims.
  for (size_t i = dimDiff; i < resShape.size(); i++) {
    if ((srcShape[i - dimDiff] == 1) && (resShape[i] != 1))
      bcastDims.push_back(i);
  }

  // Case UnitDimStretch (e.g., 1x4 -> 4x4): the source layout data field must
  // be 1.
  if (!bcastDims.empty())
    bcastSourceLayout = bcastSourceLayout.setUnitDimData(bcastDims);

  // Case RankDiff:
  if (dimDiff) {
    SmallVector<int64_t> sliceDims;
    bool isOuterDimDiffUnitDims = llvm::all_of(
        resShape.take_front(dimDiff), [&](int64_t dim) { return dim == 1; });
    if (dimDiff && bcastDims.size() == dimDiff && isOuterDimDiffUnitDims) {
      // Case RankDiffInnerDims (e.g., 1x4 -> 1x16x4):
      //  slice the expanded inner dims
      sliceDims.assign(bcastDims.begin(), bcastDims.end());
    } else {
      // Case RankDiffOuterDims (e.g., 1x4 -> 1x1x4):
      //  slice the outer dims
      llvm::append_range(sliceDims, llvm::seq<int64_t>(0, dimDiff));
    }
    bcastSourceLayout = xegpu::SliceAttr::get(
        resLayout.getContext(), bcastSourceLayout,
        DenseI64ArrayAttr::get(resLayout.getContext(), sliceDims));
  }
  return bcastSourceLayout;
}

/// Infers the source layout attribute for a reduction operation given the
/// result layout attribute and reduced dims.
xegpu::DistributeLayoutAttr
xegpu::inferMultiReductionSourceLayout(xegpu::DistributeLayoutAttr resLayout,
                                       SmallVector<int64_t> reduceDims) {

  assert(isa<xegpu::SliceAttr>(resLayout) &&
         "reduction result layout must be slice layout");

  xegpu::SliceAttr sliceLayout = dyn_cast<xegpu::SliceAttr>(resLayout);

  assert((reduceDims == sliceLayout.getDims().asArrayRef()) &&
         "reduction dims must match with slice dims");

  return sliceLayout.getParent();
}

xegpu::DistributeLayoutAttr
xegpu::inferReductionSourceLayout(xegpu::DistributeLayoutAttr resLayout) {
  return xegpu::inferMultiReductionSourceLayout(resLayout, {0});
}

/// Infers the source layout attribute for a transpose operation given the
/// result layout attribute and permutation.
///
/// vector.transpose semantics is `result[i] = source[permutation[i]]`, so
/// `result_layout[i] = source_layout[permutation[i]]`. To recover the source
/// layout from the result layout we must apply the inverse permutation.
xegpu::DistributeLayoutAttr
xegpu::inferTransposeSourceLayout(xegpu::DistributeLayoutAttr resLayout,
                                  ArrayRef<int64_t> permutation) {
  SmallVector<int64_t> inversePermutation =
      invertPermutationVector(permutation);
  return resLayout.transposeDims(inversePermutation);
}

/// Infers the source layout attribute for a bitcast operation given the
/// result layout attribute, result element type bitwidth, and source element
/// type bitwidth.
xegpu::DistributeLayoutAttr
xegpu::inferBitCastSourceLayout(xegpu::DistributeLayoutAttr resLayout,
                                int resElemTyBitWidth, int srcElemTyBitWidth) {

  SmallVector<int64_t> sgData = resLayout.getEffectiveSgDataAsInt();
  SmallVector<int64_t> instData = resLayout.getEffectiveInstDataAsInt();
  SmallVector<int64_t> laneData = resLayout.getEffectiveLaneDataAsInt();
  size_t sgDataSize = sgData.size();
  size_t instDataSize = instData.size();
  size_t laneDataSize = laneData.size();
  int64_t sgDataValue = -1;
  int64_t instDataValue = -1;
  int64_t laneDataValue = -1;
  int64_t dim = resLayout.getRank() - 1;

  if (srcElemTyBitWidth <= resElemTyBitWidth) {
    int bitWidthRatio = resElemTyBitWidth / srcElemTyBitWidth;
    if (sgDataSize)
      sgDataValue = sgData.back() * bitWidthRatio;
    if (instDataSize)
      instDataValue = instData.back() * bitWidthRatio;
    if (laneDataSize)
      laneDataValue = laneData.back() * bitWidthRatio;
  } else {
    int bitWidthRatio = srcElemTyBitWidth / resElemTyBitWidth;
    if (sgDataSize) {
      assert((sgData.back() % bitWidthRatio) == 0 &&
             "sgData not divisible by bitWidthRatio");
      sgDataValue = sgData.back() / bitWidthRatio;
    }
    if (instDataSize) {
      assert((instData.back() % bitWidthRatio) == 0 &&
             "instData not divisible by bitWidthRatio");
      instDataValue = instData.back() / bitWidthRatio;
    }
    if (laneDataSize) {
      assert((laneData.back() % bitWidthRatio) == 0 &&
             "laneData not divisible by bitWidthRatio");
      laneDataValue = laneData.back() / bitWidthRatio;
    }
  }

  xegpu::DistributeLayoutAttr finalSrcLayout;
  finalSrcLayout =
      resLayout.setDimData(dim, sgDataValue, instDataValue, laneDataValue);

  return finalSrcLayout;
}

/// Infers the source layout attribute for an interleave operation given the
/// result layout attribute. Interleave doubles the size of the innermost
/// dimension, so the layout inference is similar to bitcast where the source
/// element type is larger than the result element type (ratio = 2).
xegpu::DistributeLayoutAttr
xegpu::inferInterleaveSourceLayout(xegpu::DistributeLayoutAttr resLayout) {

  SmallVector<int64_t> sgData = resLayout.getEffectiveSgDataAsInt();
  SmallVector<int64_t> instData = resLayout.getEffectiveInstDataAsInt();
  SmallVector<int64_t> laneData = resLayout.getEffectiveLaneDataAsInt();
  size_t sgDataSize = sgData.size();
  size_t instDataSize = instData.size();
  size_t laneDataSize = laneData.size();
  int64_t sgDataValue = -1;
  int64_t instDataValue = -1;
  int64_t laneDataValue = -1;
  int64_t dim = resLayout.getRank() - 1;

  // Interleave doubles the innermost dimension, so we need to halve the
  // layout values (similar to bitcast with ratio = 2)
  constexpr int ratio = 2;
  if (sgDataSize) {
    assert((sgData.back() % ratio) == 0 &&
           "sgData not divisible by interleave ratio");
    sgDataValue = sgData.back() / ratio;
  }
  if (instDataSize) {
    assert((instData.back() % ratio) == 0 &&
           "instData not divisible by interleave ratio");
    instDataValue = instData.back() / ratio;
  }
  if (laneDataSize) {
    assert((laneData.back() % ratio) == 0 &&
           "laneData not divisible by interleave ratio");
    laneDataValue = laneData.back() / ratio;
  }

  return resLayout.setDimData(dim, sgDataValue, instDataValue, laneDataValue);
}

/// Infers the source layout attribute for a deinterleave operation given the
/// result layout attribute. Deinterleave halves the size of the innermost
/// dimension, so the layout inference is similar to bitcast where the source
/// element type is smaller than the result element type (ratio = 2).
xegpu::DistributeLayoutAttr
xegpu::inferDeinterleaveSourceLayout(xegpu::DistributeLayoutAttr resLayout) {

  SmallVector<int64_t> sgData = resLayout.getEffectiveSgDataAsInt();
  SmallVector<int64_t> instData = resLayout.getEffectiveInstDataAsInt();
  SmallVector<int64_t> laneData = resLayout.getEffectiveLaneDataAsInt();
  size_t sgDataSize = sgData.size();
  size_t instDataSize = instData.size();
  size_t laneDataSize = laneData.size();
  int64_t sgDataValue = -1;
  int64_t instDataValue = -1;
  int64_t laneDataValue = -1;
  int64_t dim = resLayout.getRank() - 1;

  // Deinterleave halves the innermost dimension, so we need to double the
  // layout values (similar to bitcast with ratio = 2)
  constexpr int ratio = 2;
  if (sgDataSize)
    sgDataValue = sgData.back() * ratio;
  if (instDataSize)
    instDataValue = instData.back() * ratio;
  if (laneDataSize)
    laneDataValue = laneData.back() * ratio;

  return resLayout.setDimData(dim, sgDataValue, instDataValue, laneDataValue);
}

/// Infers the source layout attribute for an insert strided slice operation
/// given the result layout attribute, result shape, and source shape. Removes
/// leading dimensions from the result layout to match the source shape size.
xegpu::DistributeLayoutAttr xegpu::inferInsertStridedSliceSourceLayout(
    xegpu::DistributeLayoutAttr resLayout, ArrayRef<int64_t> resShape,
    ArrayRef<int64_t> srcShape) {

  int srcShapeSize = srcShape.size();
  int resShapeSize = resShape.size();
  int dimDiff = resShapeSize - srcShapeSize;

  if (dimDiff > 0) {
    // assert that the leading dimensions being sliced off are not distributed
    // (i.e. sg_layout and lane_layout for those dimensions are all 1)
    auto resSgLayout = resLayout.getEffectiveSgLayoutAsInt();
    auto resLaneLayout = resLayout.getEffectiveLaneLayoutAsInt();
    for (int i = 0; i < dimDiff; i++) {
      assert((resSgLayout.size() == 0 || resSgLayout[i] == 1) &&
             (resLaneLayout.size() == 0 || resLaneLayout[i] == 1) &&
             "Leading dimensions being sliced off must not be distributed");
    }
    resLayout =
        resLayout.dropDims(llvm::to_vector(llvm::seq<int64_t>(0, dimDiff)));
  }

  // The inserted slice may be smaller than an instruction tile of the result.
  // Shrink inst_data to fit it, but not below what the lanes hold.
  SmallVector<int64_t> instData = resLayout.getEffectiveInstDataAsInt();
  SmallVector<int64_t> laneLayout = resLayout.getEffectiveLaneLayoutAsInt();
  SmallVector<int64_t> laneData = resLayout.getEffectiveLaneDataAsInt();
  if (instData.empty() || laneLayout.empty() || laneData.empty())
    return resLayout;
  for (auto [dim, size] : llvm::enumerate(srcShape))
    if (size % instData[dim] != 0)
      resLayout = resLayout.setDimData(dim, /*sgData=*/-1,
                                       laneLayout[dim] * laneData[dim],
                                       /*laneData=*/-1);
  return resLayout;
}

/// Infers the source layout attribute for an insert operation
/// given the result layout attribute, result shape, and source shape. Removes
/// leading dimensions from the result layout to match the source shape size.
// TODO: add propagation support for insert op
xegpu::DistributeLayoutAttr
xegpu::inferInsertSourceLayout(xegpu::DistributeLayoutAttr resLayout,
                               ArrayRef<int64_t> resShape,
                               ArrayRef<int64_t> srcShape) {

  int srcShapeSize = srcShape.size();
  int resShapeSize = resShape.size();
  int dimDiff = resShapeSize - srcShapeSize;

  if (dimDiff > 0) {
    // assert that the leading dimensions being sliced off are not distributed
    // (i.e. sg_layout and lane_layout for those dimensions are all 1)
    auto resSgLayout = resLayout.getEffectiveSgLayoutAsInt();
    auto resLaneLayout = resLayout.getEffectiveLaneLayoutAsInt();
    for (int i = 0; i < dimDiff; i++) {
      assert((resSgLayout.size() == 0 || resSgLayout[i] == 1) &&
             (resLaneLayout.size() == 0 || resLaneLayout[i] == 1) &&
             "Leading dimensions being sliced off must not be distributed");
    }
    return resLayout.dropDims(llvm::to_vector(llvm::seq<int64_t>(0, dimDiff)));
  }
  return resLayout;
}

/// Infers the source layout attribute for extract operation
/// given the result layout attribute, result shape, and source shape. Adds
/// leading dimensions to the source layout to match the source shape size.
// TODO: add layout attribute interface: expandDim() and use it here.
// TODO: add propagation support for extract op
xegpu::DistributeLayoutAttr
xegpu::inferExtractSourceLayout(xegpu::DistributeLayoutAttr resLayout,
                                ArrayRef<int64_t> resShape,
                                ArrayRef<int64_t> srcShape) {

  int srcShapeSize = srcShape.size();
  int resShapeSize = resShape.size();
  int dimDiff = srcShapeSize - resShapeSize;
  auto context = resLayout.getContext();
  // For a slice, add the leading dims to its parent and shift the slice dims.
  // Rebuilding a plain layout from the sliced fields would lose the position
  // of the sliced dims in the order.
  if (auto slice = dyn_cast<xegpu::SliceAttr>(resLayout);
      slice && dimDiff > 0) {
    xegpu::SliceAttr flattened = slice.flatten();
    xegpu::DistributeLayoutAttr parent = flattened.getParent();
    SmallVector<int64_t> parentShape(parent.getRank(), 1);
    SmallVector<int64_t> srcParentShape(parent.getRank() + dimDiff, 1);
    SmallVector<int64_t> dims(flattened.getDims().asArrayRef());
    for (int64_t &dim : dims)
      dim += dimDiff;
    return xegpu::SliceAttr::get(
        context, inferExtractSourceLayout(parent, parentShape, srcParentShape),
        DenseI64ArrayAttr::get(context, dims));
  }
  // construct the source layout by adding unit dimensions to the front of
  // result layout
  if (dimDiff > 0) {
    auto sgLayout = resLayout.getEffectiveSgLayoutAsInt();
    auto sgData = resLayout.getEffectiveSgDataAsInt();
    auto instData = resLayout.getEffectiveInstDataAsInt();
    auto laneLayout = resLayout.getEffectiveLaneLayoutAsInt();
    auto laneData = resLayout.getEffectiveLaneDataAsInt();
    auto order = resLayout.getEffectiveOrderAsInt();

    // Example: result shape is 3D with order [1, 2, 0], source shape is 5D
    // (adding 2 leading dimensions). Expected source order: [3, 4, 2, 1, 0]
    // Step 1: shift existing order by dimDiff: [1, 2, 0] -> [3, 4, 2]
    // Step 2: append new leading dims in reverse (slowest first): [3, 4, 2, 1,
    // 0]

    // Shift existing dimension indices in order by dimDiff to account for the
    // new leading dimensions being added to the source shape
    for (auto &o : order)
      o += dimDiff;

    // Add unit dimensions to the front of non-empty layout vectors and append
    // the new dimension indices to the order array in reverse (slowest
    // dimension has the lowest index and appears last in the order array)
    for (int i = 0; i < dimDiff; i++) {
      if (!sgLayout.empty())
        sgLayout.insert(sgLayout.begin(), 1);
      if (!sgData.empty())
        sgData.insert(sgData.begin(), 1);
      if (!instData.empty())
        instData.insert(instData.begin(), 1);
      if (!laneLayout.empty())
        laneLayout.insert(laneLayout.begin(), 1);
      if (!laneData.empty())
        laneData.insert(laneData.begin(), 1);
      order.push_back(dimDiff - 1 - i);
    }

    DenseI32ArrayAttr orderAttr = DenseI32ArrayAttr::get(
        context, SmallVector<int32_t>(order.begin(), order.end()));
    if (!resLayout.getOrder())
      orderAttr = nullptr;

    return buildLayout(context, sgLayout, sgData, instData, laneLayout,
                       laneData, orderAttr);
  }
  return resLayout;
}

/// Infers the source layout attribute for a shape cast operation given the
/// result layout attribute, result shape, and source shape.
xegpu::DistributeLayoutAttr
xegpu::inferShapeCastSourceLayout(xegpu::DistributeLayoutAttr resLayout,
                                  ArrayRef<int64_t> resShape,
                                  ArrayRef<int64_t> srcShape) {

  // There are three use cases:
  // 1. expand dims of low-rank dimensions (e.g., 1D to 2D): to set up the
  // tensor before broadcast
  // 2. split dim of a high-rank dimension (e.g., 1D to 2D): to setup tensor
  // for multi-stage reduction
  // 3. combines all dims to a single dim and put in the innermost dim in 2d as
  // [1, combinedData] or [combinedData]. Say, [2, 4, 8] -> [1, 64] or [64]
  // Use cases are only supported after workgroup distribution,
  // like cross-sg reduction saves multidimension data to
  // 1D slm buffer, shapecast inserted by cse/canonicalization passes.

  // Use case 1: Shapes only differ by expanding unit dimensions, for broadcast
  SmallVector<int64_t> expandedUnitDims;

  if (xegpu::matchUnitDimExpansion(srcShape, resShape, expandedUnitDims)) {
    // create a slice layout for the source by removing the expanded unit dims
    auto sliceDimsAttr = DenseI64ArrayAttr::get(
        resLayout.getContext(), ArrayRef<int64_t>(expandedUnitDims));
    auto srcLayout =
        xegpu::SliceAttr::get(resLayout.getContext(), resLayout, sliceDimsAttr);
    return srcLayout;
  }

  // Use case 2: Dim split from source to result, for multi-stage reduction
  SmallVector<SmallVector<int64_t>> splitDimGroups;
  if (xegpu::matchSplitDimExpansion(srcShape, resShape, splitDimGroups)) {
    auto srcLayout = resLayout;
    // Later groups hold higher dims. Collapse from the last one so earlier
    // groups keep their indices.
    for (const auto &dimGroup : llvm::reverse(splitDimGroups)) {
      srcLayout = srcLayout.collapseDims(dimGroup);
      if (!srcLayout)
        return nullptr;
    }

    return srcLayout;
  }

  // Use case 3: General dim collapse, for cross-sg reduction to SLM and other
  // shape casts where consecutive src dims fold into a single dst dim.
  SmallVector<SmallVector<int64_t>> collapseDims;
  if (xegpu::matchDimCollapse(srcShape, resShape, collapseDims)) {
    auto srcLayout = resLayout;
    for (int64_t dstIdx = static_cast<int64_t>(collapseDims.size()) - 1;
         dstIdx >= 0; --dstIdx) {
      ArrayRef<int64_t> srcDims = collapseDims[dstIdx];
      if (srcDims.empty()) {
        srcLayout = srcLayout.dropDims({dstIdx});
        continue;
      }
      if (srcDims.size() == 1)
        continue;
      SmallVector<int64_t> targetShape;
      targetShape.reserve(srcDims.size());
      for (int64_t d : srcDims)
        targetShape.push_back(srcShape[d]);
      srcLayout = srcLayout.expandDim(dstIdx, targetShape);
    }
    return srcLayout;
  }
  return nullptr;
}

//===----------------------------------------------------------------------===//
// Forward layout inference (source layout -> result layout)
//===----------------------------------------------------------------------===//

/// Infers the result layout attribute for a transpose operation given the
/// source layout attribute and permutation.
///
/// vector.transpose semantics is `result[i] = source[permutation[i]]`, so
/// `result_layout[i] = source_layout[permutation[i]]`, which is exactly
/// `srcLayout.transposeDims(permutation)`. This is the inverse of
/// inferTransposeSourceLayout (which applies the inverse permutation).
xegpu::DistributeLayoutAttr
xegpu::inferTransposeResultLayout(xegpu::DistributeLayoutAttr srcLayout,
                                  ArrayRef<int64_t> permutation) {
  return srcLayout.transposeDims(permutation);
}

/// Infers the result layout attribute for a shape cast operation given the
/// source layout attribute, source shape, and result shape. This is the
/// inverse of inferShapeCastSourceLayout: a dim-split (src -> res) is undone by
/// collapsing the split groups, and a dim-collapse (src -> res) is undone by
/// expanding the collapsed groups. The unit-dim-expansion case is not inverted
/// here because recovering which result dims are the expanded unit dims would
/// require the SliceAttr the backward direction produces; such patterns return
/// nullptr (leaving the result un-laid-out).
xegpu::DistributeLayoutAttr
xegpu::inferShapeCastResultLayout(xegpu::DistributeLayoutAttr srcLayout,
                                  ArrayRef<int64_t> srcShape,
                                  ArrayRef<int64_t> resShape) {
  // Case: source dims were split into result dims (forward of use case 2 in
  // inferShapeCastSourceLayout). Undo by expanding each source dim into its
  // group of result dims.
  SmallVector<SmallVector<int64_t>> splitDimGroups;
  if (xegpu::matchSplitDimExpansion(srcShape, resShape, splitDimGroups)) {
    auto resLayout = srcLayout;
    // Later groups hold higher dims. Expand from the last one so earlier
    // dims keep their indices.
    for (int64_t srcIdx = static_cast<int64_t>(splitDimGroups.size()) - 1;
         srcIdx >= 0; --srcIdx) {
      ArrayRef<int64_t> resDims = splitDimGroups[srcIdx];
      if (resDims.size() <= 1)
        continue;
      SmallVector<int64_t> targetShape;
      targetShape.reserve(resDims.size());
      for (int64_t d : resDims)
        targetShape.push_back(resShape[d]);
      resLayout = resLayout.expandDim(srcIdx, targetShape);
    }
    return resLayout;
  }

  // Case: source dims were collapsed into result dims (forward of use case 3).
  // Undo by collapsing each group of source dims into its single result dim.
  SmallVector<SmallVector<int64_t>> collapseDims;
  if (xegpu::matchDimCollapse(srcShape, resShape, collapseDims)) {
    auto resLayout = srcLayout;
    // Process result dims from innermost to outermost so that collapsing a
    // group does not shift the indices of groups not yet processed.
    for (int64_t dstIdx = static_cast<int64_t>(collapseDims.size()) - 1;
         dstIdx >= 0; --dstIdx) {
      ArrayRef<int64_t> srcDims = collapseDims[dstIdx];
      // A result dim with no backing source dims is a trailing/leading unit
      // dim; its forward inference is ambiguous, so bail out.
      if (srcDims.empty())
        return nullptr;
      if (srcDims.size() == 1)
        continue;
      resLayout = resLayout.collapseDims(llvm::to_vector(srcDims));
      if (!resLayout)
        return nullptr;
    }
    return resLayout;
  }

  return nullptr;
}

/// Infers the result layout attribute for a non-anchor operation from the
/// layouts of its source operands. Forward counterpart of
/// inferSourceLayoutFromResultForNonAnchorOp.
xegpu::DistributeLayoutAttr xegpu::inferResultLayoutFromSourceForNonAnchorOp(
    Operation *op, ArrayRef<xegpu::DistributeLayoutAttr> operandLayouts) {
  if (op->getNumResults() != 1)
    return nullptr;

  // For vector::TransposeOp, infer the result layout from the source layout.
  if (auto transpose = dyn_cast<vector::TransposeOp>(op)) {
    if (!operandLayouts[0])
      return nullptr;
    return xegpu::inferTransposeResultLayout(operandLayouts[0],
                                             transpose.getPermutation());
  }

  // For vector::ShapeCastOp, infer the result layout from the source layout.
  if (auto shapeCast = dyn_cast<vector::ShapeCastOp>(op)) {
    if (!operandLayouts[0])
      return nullptr;
    return xegpu::inferShapeCastResultLayout(
        operandLayouts[0], shapeCast.getSourceVectorType().getShape(),
        shapeCast.getResultVectorType().getShape());
  }

  // For elementwise operations, all operands and the result share the same
  // layout. Use the first operand that carries a layout.
  if (OpTrait::hasElementwiseMappableTraits(op)) {
    for (xegpu::DistributeLayoutAttr layout : operandLayouts)
      if (layout)
        return layout;
    return nullptr;
  }

  // TODO: add forward inference rules for the remaining ops; their result is
  // left un-laid-out until then.
  //  - vector::BroadcastOp: the forward direction is under-determined. The
  //    backward rule (inferBroadcastSourceLayout) either sets broadcast dims to
  //    unit data (losing the original data on those dims) or wraps the result
  //    in a SliceAttr; neither is generally invertible from the source layout
  //    alone, so a forward rule must decide how to distribute the new/stretched
  //    dims.
  //  - vector::BitCastOp, vector::MultiDimReductionOp / vector::ReductionOp,
  //    vector::InterleaveOp / vector::DeinterleaveOp, and the insert / extract
  //    / strided-slice family.
  return nullptr;
}

//===----------------------------------------------------------------------===//
// Layout derivation helpers: factorize sgCount into
// sg_layout candidates, then
// compute per-subgroup (sgData) and per-lane
// (lane_layout/lane_data/inst_data).
//===----------------------------------------------------------------------===//

using LayoutRepresentation = SmallVector<int64_t>;

/// Enumerates all ways to split `total` into `rank` factors whose product
/// equals `total`. Returns the list of all such factorizations.
static SmallVector<LayoutRepresentation> enumerateFactorizations(int64_t total,
                                                                 int64_t rank) {
  SmallVector<LayoutRepresentation> results;
  SmallVector<int64_t> current(rank, 0);

  // Returns all divisors of `n` in ascending order.
  auto getDivisors = [](int64_t n) {
    SmallVector<int64_t> divs;
    for (int64_t i = 1; i * i <= n; ++i) {
      if (n % i == 0) {
        divs.push_back(i);
        if (i != n / i)
          divs.push_back(n / i);
      }
    }
    llvm::sort(divs);
    return divs;
  };

  std::function<void(int64_t, int64_t)> generate = [&](int64_t dim,
                                                       int64_t remaining) {
    if (dim == rank - 1) {
      current[dim] = remaining;
      results.push_back(LayoutRepresentation(current));
      return;
    }
    for (int64_t factor : getDivisors(remaining)) {
      current[dim] = factor;
      generate(dim + 1, remaining / factor);
    }
  };

  generate(0, total);
  return results;
}

// Computes all valid N-dimensional sg_layout candidates for the given
// sgCount, whose sgData (= wgShape / sgLayout):
//   1. Evenly divides wgShape (i.e., wgShape[d] % sgLayout[d] == 0).
//   2. Is a multiple of instData (i.e., sgData[d] % instData[d] == 0).
// Results are sorted by balance (smallest max-min spread first), with
// lexicographic order as a tiebreaker.
//
// `broadcastDim` (default -1 = none) marks a dimension broadcast across
// subgroups rather than distributed (e.g. the K/contraction dim of a DPAS
// operand). Its full extent stays in every subgroup, so rule 1 is skipped for
// it, but rule 2 (multiple of instData) still applies.
//
// Example (2D):
//   wgShape = [128, 64], instData = [8, 16], sgCount = 32
//   Returns: [[8,4], [16,2]], corresponding to sgData [16,16] and [8,32].
static SmallVector<LayoutRepresentation>
getSgLayoutCandidates(ArrayRef<int64_t> wgShape, ArrayRef<int64_t> instData,
                      int64_t sgCount, int64_t broadcastDim = -1) {
  int64_t rank = wgShape.size();
  assert(rank > 0 && "wgShape must be non-empty");
  assert(static_cast<int64_t>(instData.size()) == rank &&
         "instData rank must match wgShape rank");

  // Step 1: Get all N-D factorizations of sgCount.
  auto allFactorizations = enumerateFactorizations(sgCount, rank);

  // Step 2: Filter to keep only valid candidates.
  SmallVector<LayoutRepresentation> candidates;
  for (const auto &sgLayout : allFactorizations) {
    bool valid = true;
    for (int64_t dim = 0; dim < rank; ++dim) {
      // A broadcast dim keeps its full extent in every subgroup; others are
      // split evenly by sgLayout[dim].
      int64_t sgData;
      if (dim == broadcastDim) {
        sgData = wgShape[dim];
      } else {
        if (wgShape[dim] % sgLayout[dim] != 0) {
          valid = false;
          break;
        }
        sgData = wgShape[dim] / sgLayout[dim];
      }
      if (sgData % instData[dim] != 0) {
        valid = false;
        break;
      }
    }
    if (valid)
      candidates.push_back(sgLayout);
  }

  // Step 3: Sort by balance (smallest max-min spread), then lexicographic.
  llvm::sort(candidates, [](const LayoutRepresentation &lhs,
                            const LayoutRepresentation &rhs) {
    int64_t spreadLhs = *llvm::max_element(lhs) - *llvm::min_element(lhs);
    int64_t spreadRhs = *llvm::max_element(rhs) - *llvm::min_element(rhs);
    if (spreadLhs != spreadRhs)
      return spreadLhs < spreadRhs;
    return lhs < rhs;
  });
  return candidates;
}

/// Helper function to compute inst_data vectors for DPAS operands A, B, and
/// C/D.
static std::optional<SmallVector<int64_t>> get2DBlockIOInstDataLayout(
    ArrayRef<int64_t> dataShape, Type elemTy,
    const xegpu::uArch::BlockIOInstructionInterface *uArchInstruction,
    bool transform = false, bool transpose = false) {
  int rank = dataShape.size();
  auto blockWHC =
      uArchInstruction->getBlockWidthHeightCount(elemTy, transform, transpose);
  if (!blockWHC)
    return std::nullopt;
  auto [bWidths, bHeights, bCounts] = blockWHC.value();
  // Compute inst_data from hardware block params. For Nd ops, the lane
  // factorization above (laneLayout / laneData) is rigid; inst_data must be
  // a multiple of lane_layout * lane_data on each dim (Category A
  // invariant).
  SmallVector<int64_t> instData(rank, 1);
  assert(rank >= 2 && "dataShape must be at least 2D for 2D-block IO");
  int instWidth =
      xegpu::getLargestDivisor(static_cast<int>(dataShape.back()), bWidths);
  int instHeight =
      xegpu::getLargestDivisor(static_cast<int>(dataShape[rank - 2]), bHeights);
  // No supported hardware block size divides the data dim (e.g. innermost dim
  // of 1 vs. minimum block width 16): not realizable as a 2D-block instruction.
  if (instWidth < 0 || instHeight < 0)
    return std::nullopt;
  instData.back() = instWidth;
  instData[rank - 2] = instHeight;

  return instData;
}

/// Picks the subgroup layout for a 2D block IO op (store_nd / prefetch_nd).
/// Every supported block (height, width) dividing the shape is tried, largest
/// area first and the more square block first among equal areas, until one
/// admits a subgroup layout.
static xegpu::DistributeLayoutAttr get2DBlockIOSubgroupLayout(
    MLIRContext *context, ArrayRef<int64_t> dataShape, Type elemTy,
    const xegpu::uArch::BlockIOInstructionInterface *uArchInstruction,
    int numSg) {
  auto blockWHC = uArchInstruction->getBlockWidthHeightCount(elemTy);
  if (!blockWHC)
    return nullptr;
  auto [bWidths, bHeights, bCounts] = blockWHC.value();
  int rank = dataShape.size();
  assert(rank >= 2 && "dataShape must be at least 2D for 2D-block IO");

  SmallVector<SmallVector<int64_t>> instDataCandidates;
  for (int width : bWidths) {
    if (width <= 0 || dataShape[rank - 1] % width != 0)
      continue;
    for (int height : bHeights) {
      if (height <= 0 || dataShape[rank - 2] % height != 0)
        continue;
      SmallVector<int64_t> instData(rank, 1);
      instData[rank - 1] = width;
      instData[rank - 2] = height;
      instDataCandidates.push_back(std::move(instData));
    }
  }
  // Largest area first; among equal areas, the more square block first (e.g.
  // 16x16 before 8x32 before 4x64), then the wider one.
  llvm::stable_sort(instDataCandidates, [&](ArrayRef<int64_t> lhs,
                                            ArrayRef<int64_t> rhs) {
    int64_t hL = lhs[rank - 2], wL = lhs[rank - 1];
    int64_t hR = rhs[rank - 2], wR = rhs[rank - 1];
    if (hL * wL != hR * wR)
      return hL * wL > hR * wR;
    if (std::min(hL, wL) != std::min(hR, wR))
      return std::min(hL, wL) > std::min(hR, wR);
    return wL > wR;
  });

  for (ArrayRef<int64_t> instData : instDataCandidates) {
    auto sgLayouts = getSgLayoutCandidates(dataShape, instData, numSg);
    if (!sgLayouts.empty())
      return buildSgLayout(context, dataShape, sgLayouts.front(), /*dimK=*/-1);
  }
  return nullptr;
}

/// Helper function to compute inst_data vectors for DPAS operands A, B, and
/// C/D. Look up the uArch table and search for the largest supported block size
/// that divides the data shape
static std::optional<std::tuple<SmallVector<int64_t>, SmallVector<int64_t>,
                                SmallVector<int64_t>>>
getDpasInstDataLayouts(
    VectorType aTy, VectorType bTy, VectorType cdTy,
    const xegpu::uArch::MMAInstructionInterface *uArchInstruction) {

  // M dimension is the second-to-last dim of A (handles batch dims).
  const unsigned dataALen = aTy.getShape()[aTy.getRank() - 2];
  auto supportedALen = uArchInstruction->getSupportedM(aTy.getElementType());
  const int maxALen =
      xegpu::getLargestDivisor(dataALen, ArrayRef<unsigned>(supportedALen));

  // N dimension is the last dim of B.
  const unsigned dataBLen = bTy.getShape().back();
  auto supportedBLen = uArchInstruction->getSupportedN(bTy.getElementType());
  const int maxBLen =
      xegpu::getLargestDivisor(dataBLen, ArrayRef<unsigned>(supportedBLen));

  auto supportedCLen = uArchInstruction->getSupportedN(cdTy.getElementType());
  const int maxCLen =
      xegpu::getLargestDivisor(dataBLen, ArrayRef<unsigned>(supportedCLen));
  if (maxALen == -1 || maxBLen == -1 || maxCLen == -1)
    return std::nullopt;

  auto supportedKLen = uArchInstruction->getSupportedK(aTy.getElementType());
  if (supportedKLen.empty())
    return std::nullopt;
  auto kDimSize = supportedKLen[0];

  SmallVector<int64_t> instDataA(aTy.getRank(), 1);
  instDataA[aTy.getRank() - 2] = maxALen;
  instDataA[aTy.getRank() - 1] = kDimSize;
  SmallVector<int64_t> instDataB(bTy.getRank(), 1);
  instDataB[bTy.getRank() - 2] = kDimSize;
  instDataB[bTy.getRank() - 1] = maxBLen;
  SmallVector<int64_t> instDataCD(cdTy.getRank(), 1);
  instDataCD[cdTy.getRank() - 2] = maxALen;
  instDataCD[cdTy.getRank() - 1] = maxCLen;
  return std::make_tuple(instDataA, instDataB, instDataCD);
}

/// Computes lane_layout and lane_data for scatter-style store anchor layouts
/// (store scatter, store matrix). Lanes and the per-lane vector both live on
/// the innermost dim:
///   - laneLayout[innermost] = min(subgroupSize, srcShape[innermost])
///   - laneData[innermost]   = min(srcShape[innermost] / laneLayout[innermost],
///                                 maxChunkSize)
/// All other entries are 1.
static std::pair<SmallVector<int64_t>, SmallVector<int64_t>>
computeScatterIOLaneLayoutAndData(ArrayRef<int64_t> instShape,
                                  int64_t subgroupSize, int64_t maxChunkSize) {
  int64_t rank = instShape.size();
  SmallVector<int64_t> laneLayout(rank, 1), laneData(rank, 1);
  int64_t innermost = rank - 1;
  laneLayout[innermost] = std::min(subgroupSize, instShape[innermost]);
  laneData[innermost] =
      std::min(instShape[innermost] / laneLayout[innermost], maxChunkSize);
  return {laneLayout, laneData};
}

// Computes the (lane_layout, lane_data, order) a 2D block instruction can
// deliver over `instShape`, from the element `bitwidth` and the variant's
// `packingSize`. lane_data packs elements narrower than the packing size along
// the packing dim: the innermost one, or the one above it when transformed
// (VNNI). Lanes are spread along the innermost dim, or the one above it when
// transposed, which makes that dim fastest-changing and so returns a reversed
// `order`. `order` is empty for the variants that keep the default. Leading
// dims are unit.
static std::tuple<SmallVector<int64_t>, SmallVector<int64_t>,
                  SmallVector<int64_t>>
compute2DBlockIOLaneLayout(ArrayRef<int64_t> instShape, int64_t subgroupSize,
                           int64_t bitwidth, int64_t packingSize,
                           bool transform = false, bool transpose = false) {
  int64_t rank = instShape.size();
  assert(rank >= 2 && "Expected at least a 2D shape for a 2D block op");
  SmallVector<int64_t> laneLayout(rank, 1), laneData(rank, 1), order;

  int64_t packDim = transform ? rank - 2 : rank - 1;
  laneData[packDim] = llvm::divideCeil(packingSize, bitwidth);

  int64_t laneDim = transpose ? rank - 2 : rank - 1;
  laneLayout[laneDim] =
      std::min(subgroupSize, instShape[laneDim] / laneData[laneDim]);

  if (transpose) {
    for (int64_t i = 0; i < rank; ++i)
      order.push_back(rank - 1 - i);
    std::swap(order[0], order[1]);
  }

  // assert that the lane layout and data fit in the inst shape
  for (int64_t i = 0; i < rank; ++i) {
    int64_t laneProduct = laneLayout[i] * laneData[i];
    assert(instShape[i] % laneProduct == 0 &&
           "lane_layout * lane_data must evenly divide the inst shape");
    (void)laneProduct;
  }
  return {laneLayout, laneData, order};
}

/// Returns the parent of `sliceLayout` with its dims permuted so that it is
/// sliced on `reductionDims`, or null if it slices a different number of dims.
/// E.g. slice<P, dims = [0]> equals slice<P', dims = [1]> where P' is P with
/// dims 0 and 1 swapped; the kept dims stay in the same order.
static xegpu::DistributeLayoutAttr
getSliceParentOnDims(xegpu::SliceAttr sliceLayout,
                     ArrayRef<int64_t> reductionDims) {
  if (!sliceLayout ||
      sliceLayout.getDims().asArrayRef().size() != reductionDims.size())
    return nullptr;
  xegpu::DistributeLayoutAttr parent = sliceLayout.getParent();
  SmallVector<int64_t> slicedDims(sliceLayout.getDims().asArrayRef());
  // Slice dims are a set; sort them so equal sets give the identity.
  llvm::sort(slicedDims);
  SmallVector<int64_t> keptDims;
  for (int64_t dim = 0; dim < parent.getRank(); dim++)
    if (!llvm::is_contained(slicedDims, dim))
      keptDims.push_back(dim);
  // perm[dim] is the parent dim that becomes `dim`.
  SmallVector<int64_t> perm;
  auto *sliced = slicedDims.begin(), *kept = keptDims.begin();
  for (int64_t dim = 0; dim < parent.getRank(); dim++)
    perm.push_back(llvm::is_contained(reductionDims, dim) ? *sliced++
                                                          : *kept++);
  return isIdentityPermutation(perm) ? parent : parent.transposeDims(perm);
}

/// Fills the lane_layout, lane_data and order `layout` is missing from
/// `reference`, the layout of the same value on the other side of the
/// propagation.
xegpu::DistributeLayoutAttr
xegpu::completeLaneFieldsFrom(xegpu::DistributeLayoutAttr layout,
                              xegpu::DistributeLayoutAttr reference) {
  // The effective lane_layout of a slice over all dims is empty even when its
  // parent has one, so look at the parent.
  auto hasLaneLayout = [](xegpu::DistributeLayoutAttr attr) {
    while (auto slice = dyn_cast<xegpu::SliceAttr>(attr))
      attr = slice.getParent();
    return !attr.getEffectiveLaneLayoutAsInt().empty();
  };
  if (!layout || !reference || layout.getRank() != reference.getRank() ||
      hasLaneLayout(layout) || !hasLaneLayout(reference))
    return layout;

  MLIRContext *context = layout.getContext();
  if (auto plain = dyn_cast<xegpu::LayoutAttr>(layout)) {
    if (auto plainReference = dyn_cast<xegpu::LayoutAttr>(reference))
      return xegpu::LayoutAttr::get(
          context, plain.getSgLayout(), plain.getSgData(), plain.getInstData(),
          plainReference.getLaneLayout(), plainReference.getLaneData(),
          plainReference.getOrder());
    return plain.setLaneLayoutAndData(reference.getEffectiveLaneLayoutAsInt(),
                                      reference.getEffectiveLaneDataAsInt());
  }

  xegpu::SliceAttr slice = cast<xegpu::SliceAttr>(layout).flatten();
  auto parent = cast<xegpu::LayoutAttr>(slice.getParent());
  SmallVector<int64_t> instData = parent.getEffectiveInstDataAsInt();
  auto fitsInstData = [&](ArrayRef<int64_t> laneLayout,
                          ArrayRef<int64_t> laneData) {
    return instData.empty() ||
           isValidLaneLayout(instData, laneLayout, laneData);
  };

  auto referenceSlice = dyn_cast<xegpu::SliceAttr>(reference);
  if (referenceSlice)
    referenceSlice = referenceSlice.flatten();
  // Both layouts slice as many dims, so their parents correspond dim by dim.
  if (auto referenceParent = dyn_cast_if_present<xegpu::LayoutAttr>(
          getSliceParentOnDims(referenceSlice, slice.getDims().asArrayRef()));
      referenceParent &&
      fitsInstData(referenceParent.getEffectiveLaneLayoutAsInt(),
                   referenceParent.getEffectiveLaneDataAsInt()))
    return xegpu::SliceAttr::get(
        context, completeLaneFieldsFrom(parent, referenceParent),
        slice.getDims());

  if (slice.getRank() == 0)
    return layout;

  // Otherwise keep the lanes of the dims both have. The lanes left over hold
  // copies of the value, so they go to a sliced dim.
  xegpu::DistributeLayoutAttr referenceParent =
      referenceSlice ? referenceSlice.getParent() : reference;
  auto completed = cast<xegpu::SliceAttr>(
      slice.setLaneLayoutAndData(reference.getEffectiveLaneLayoutAsInt(),
                                 reference.getEffectiveLaneDataAsInt()));
  SmallVector<int64_t> laneLayout =
      completed.getParent().getEffectiveLaneLayoutAsInt();
  SmallVector<int64_t> laneData =
      completed.getParent().getEffectiveLaneDataAsInt();
  int64_t spareLanes =
      computeProduct(referenceParent.getEffectiveLaneLayoutAsInt()) /
      computeProduct(laneLayout);
  for (int64_t dim : llvm::reverse(slice.getDims().asArrayRef())) {
    laneLayout[dim] = spareLanes;
    if (fitsInstData(laneLayout, laneData))
      return xegpu::SliceAttr::get(
          context, parent.setLaneLayoutAndData(laneLayout, laneData),
          slice.getDims());
    laneLayout[dim] = 1;
  }
  return layout;
}

/// Derives (lane_layout, lane_data, inst_data, order) for a
/// vector.multi_reduction source from the layout requested by its result's
/// consumer. Each returned vector has one entry per source dimension.
///
/// Reuse the consumer's slice parent, permuted by getSliceParentOnDims to be
/// sliced on `reductionDims`, when the parent's effective lane_layout and
/// lane_data each have one entry per source dimension, and the lane layout uses
/// all `subgroupSize` lanes. Clamp reused lane counts to srcShape[i] /
/// lane_data[i], since the sliced dimensions may have different extents in the
/// reduction source.
///
/// If the consumer's slice parent cannot be reused, initialize lane_layout and
/// lane_data to 1, then copy available consumer entries onto non-reduced source
/// dimensions in order, with the same clamp: a consumer that broadcasts along
/// a unit dimension may place lanes on it.
///
/// For a derived (not reused) layout, assign any unused lanes to the innermost
/// dimension if it is reduced, up to the same bound. If that dimension still
/// has only one lane, then the lane can reduce a vector limited by
/// maxReduceVectorSize and the source dimension's size. The vector budget
/// (maxReduceVectorSize) applies to the product of lane_data across all
/// dimensions. If that product already meets or exceeds the budget, leave
/// lane_data unchanged.
///
/// Set inst_data[i] to lane_layout[i] * lane_data[i]. On non-reduced
/// dimensions among the last two, preserve a reused parent's larger
/// inst_data[i]; leading dimensions are not widened because lane-level
/// distribution only supports unit leading dimensions.
///
/// Source layout examples with subgroupSize = maxReduceVectorSize = 16:
/// \code
///   // Reuse a matching slice parent's lane layout and data.
///   srcShape=[32, 64], reductionDims=[1], consumer=slice(parent, dims=[1])
///   parent: lane_layout=[1, 16], lane_data=[1, 1]
///   source: lane_layout=[1, 16], lane_data=[1, 1], inst_data=[1, 16]
///
///   // Preserve dim 0 blocking and limit dim 1 lanes to the source size.
///   srcShape=[16, 4], reductionDims=[1], consumer=slice(parent, dims=[1])
///   parent: lane_layout=[1, 16], lane_data=[1, 1], inst_data=[8, 16]
///   source: lane_layout=[1, 4], lane_data=[1, 1], inst_data=[8, 4]
///
///   // Assign spare lanes to the innermost dimension when it is reduced.
///   srcShape=[16, 32, 32], reductionDims=[2]
///   consumer: lane_layout=[1, 2], lane_data=[1, 1]
///   source:   lane_layout=[1, 2, 8], lane_data=[1, 1, 1], inst_data=[1, 2, 8]
///
///   // Keep the consumer's lanes on the non-reduced dimension.
///   srcShape=[32, 64], reductionDims=[0]
///   consumer: lane_layout=[16], lane_data=[1]
///   source:   lane_layout=[1, 16], lane_data=[1, 1], inst_data=[1, 16]
///
///   // For a scalar reduction, put lanes on the innermost dimension.
///   srcShape=[32, 64], reductionDims=[0, 1]
///   consumer: none
///   source:   lane_layout=[1, 16], lane_data=[1, 1], inst_data=[1, 16]
/// \endcode
static std::tuple<SmallVector<int64_t>, SmallVector<int64_t>,
                  SmallVector<int64_t>, DenseI32ArrayAttr>
computeReductionLaneLayoutAndData(
    ArrayRef<int64_t> srcShape, ArrayRef<int64_t> reductionDims,
    int subgroupSize, int64_t maxReduceVectorSize,
    xegpu::DistributeLayoutAttr consumerLayout = nullptr) {
  int srcRank = srcShape.size();
  SmallVector<int64_t> laneLayout(srcRank, 1), laneData(srcRank, 1);
  auto isReduced = [&](int dim) {
    return llvm::is_contained(reductionDims, dim);
  };

  // A matching slice parent provides lane information for reduced dimensions
  // as well as the dimensions present in the result.
  SmallVector<int64_t> parentInstData;
  DenseI32ArrayAttr order;
  bool reusedParent = false;
  if (xegpu::DistributeLayoutAttr parent = getSliceParentOnDims(
          dyn_cast_if_present<xegpu::SliceAttr>(consumerLayout),
          reductionDims)) {
    SmallVector<int64_t> parentLaneLayout =
        parent.getEffectiveLaneLayoutAsInt();
    SmallVector<int64_t> parentLaneData = parent.getEffectiveLaneDataAsInt();
    if (static_cast<int>(parentLaneLayout.size()) == srcRank &&
        static_cast<int>(parentLaneData.size()) == srcRank &&
        computeProduct(parentLaneLayout) == subgroupSize) {
      laneLayout = std::move(parentLaneLayout);
      laneData = std::move(parentLaneData);
      reusedParent = true;
      parentInstData = parent.getEffectiveInstDataAsInt();
      if (static_cast<int>(parentInstData.size()) != srcRank)
        parentInstData.clear();
      // Keep the parent's order, which getSliceParentOnDims permuted along
      // with the other fields.
      if (auto parentLayout = dyn_cast<xegpu::LayoutAttr>(parent))
        order = parentLayout.getOrder();

      // The parent may come from a broadcast to a larger shape. Bound its
      // lane counts by the source extent, accounting for per-lane packing.
      for (int i = 0; i < srcRank; ++i)
        laneLayout[i] = std::min(
            laneLayout[i], std::max<int64_t>(1, srcShape[i] / laneData[i]));
    }
  }

  // Without a reusable parent, map result dimensions to non-reduced source
  // dimensions.
  if (!reusedParent) {
    SmallVector<int64_t> consumerLaneLayout, consumerLaneData;
    if (consumerLayout) {
      consumerLaneLayout = consumerLayout.getEffectiveLaneLayoutAsInt();
      consumerLaneData = consumerLayout.getEffectiveLaneDataAsInt();
    }
    for (int i = 0, c = 0; i < srcRank; ++i) {
      if (isReduced(i))
        continue;
      if (c < static_cast<int>(consumerLaneLayout.size()))
        laneLayout[i] = consumerLaneLayout[c];
      if (c < static_cast<int>(consumerLaneData.size()))
        laneData[i] = consumerLaneData[c];
      ++c;
    }

    // Cap laneLayout using srcShape.
    for (int i = 0; i < srcRank; ++i)
      laneLayout[i] = std::min(laneLayout[i],
                               std::max<int64_t>(1, srcShape[i] / laneData[i]));

    // Assign spare lanes only when the innermost source dimension is reduced,
    // matching the distribution typically used by memory loads and DPAS
    // results.
    int innermost = srcRank - 1;
    if (isReduced(innermost)) {
      int64_t spareLanes =
          std::max<int64_t>(1, subgroupSize / computeProduct(laneLayout));
      if (spareLanes > 1)
        laneLayout[innermost] =
            std::min(spareLanes, std::max<int64_t>(1, srcShape[innermost]));

      if (laneLayout[innermost] == 1) {
        // Adjust lane_data on this dimension using the remaining vector budget,
        // capped by the source extent.
        int64_t vectorBudget = maxReduceVectorSize / computeProduct(laneData);
        if (vectorBudget > 1)
          laneData[innermost] =
              std::min(vectorBudget * laneData[innermost], srcShape[innermost]);
      }
    }
  }

  // Preserve compatible consumer blocking on non-reduced dimensions so the
  // reduction result can use the same instruction tiles as its consumer. Only
  // the last two dimensions are widened: lane-level distribution of
  // multi_reduction requires the blocked source to be unit on the dimensions
  // before them.
  SmallVector<int64_t> instData(srcRank);
  int firstInnerDim = std::max(0, srcRank - 2);
  for (int i = 0; i < srcRank; ++i) {
    instData[i] = laneLayout[i] * laneData[i];
    if (isReduced(i) || i < firstInnerDim || parentInstData.empty())
      continue;
    // The lane product must divide the instruction tile, which must divide
    // the source extent.
    int64_t wider = parentInstData[i];
    if (wider > instData[i] && wider % instData[i] == 0 &&
        srcShape[i] % wider == 0)
      instData[i] = wider;
  }

  return {laneLayout, laneData, instData, order};
}

//===----------------------------------------------------------------------===//
// Result/anchor-layout setup. Each op category derives lane_layout/lane_data
// (and inst_data / sgData) differently. Two things vary across ops:
//
//   * Consumer dependence: consumer-driven ops prefer the layout requested by
//     their downstream uses and fall back to uArch defaults only when it is
//     absent/invalid; sinks (StoreNd, PrefetchNd) have no consumer and always
//     pick their own layout from uArch.
//
//   * Derivation direction between inst_data and lane_layout/lane_data. Both
//     obey the invariant inst_data = k * lane_layout * lane_data, where `k` is
//     a per-dim integer >= 1 giving how many times each lane repeats its
//     access to cover one instruction's data tile (k == 1 means one lane
//     position per element; k > 1 means the instruction loads/stores several
//     elements per lane along that dim). Ops solve this invariant from
//     opposite ends:
//       - Rigid-lane ops (Nd block IO, DPAS): hardware fixes lane_layout /
//         lane_data first, then inst_data is built as a multiple of their
//         product (using get2DBlockIOInstDataLayout / getDpasInstDataLayouts).
//       - inst_data-first ops (scatter load): take inst_data from the consumer
//         and derive lane_layout/lane_data underneath it.
//
//   - DPAS (+DPAS_MX)   : rigid lanes — inst_data from HW block dims; A/B/C/D
//                         lanes/data follow each operand's matmul role; DPAS_MX
//                         additionally lays out the scale operand.
//   - LoadNd            : consumer-driven, rigid lanes — honors the consumer's
//                         inst_data / lane / sg_layout (incl. transpose & VNNI
//                         packing) when it satisfies uArch block constraints,
//                         else falls back to the default 2D-block scheme (lanes
//                         on the last dim, rank-2 if transposed). The fallback
//                         picks the LARGEST uArch block that divides the data
//                         shape, so the resulting inst_data block can be bigger
//                         than what the consumer asked for (fewer, wider
//                         loads).
//   - StoreNd/PrefetchNd: data sinks, no consumer, rigid lanes — pick the
//                         2D-block layout directly from uArch (no VNNI
//                         packing).
//   - Load  (scatter)   : load_gather / load_matrix, consumer-driven,
//                         inst_data-first — reuse the consumer's inst_data and
//                         derive lane_layout/lane_data, else default to lanes +
//                         per-lane chunk on the innermost dim (chunk capped by
//                         maxChunkSize).
//   - Store (scatter)   : store_scatter / store_matrix — same scatter scheme,
//                         but always self-derived from the scatter default.
//   - Reduction         : multi_reduction derives source lanes and instruction
//                         blocking from the consumer, assigning spare lanes to
//                         the innermost dim if reduced. The result layout is a
//                         slice over the reduction dims. See
//                         setupMultiReductionResultLayout for each layout kind.
//   - BitCast/Interleave: scale the innermost data field by the bitwidth /
//                         interleave ratio so the source layout divides back
//                         out.
//   - InsertStridedSlice: clamp lane_data per dim to fit the inserted slice
//                         (sg layouts unsupported).
//===----------------------------------------------------------------------===//

/// Helper function to set up subgroup layouts for DPAS operands A, B, and
/// C/D. Compute subgroup layout candidates based on wgtile and instData, and
/// then pick the best one that satisfies all operands and the consumer (if
/// specified).
static std::optional<
    std::tuple<xegpu::DistributeLayoutAttr, xegpu::DistributeLayoutAttr,
               xegpu::DistributeLayoutAttr>>
getDpasSubgroupLayouts(
    mlir::MLIRContext *context, VectorType aTy, VectorType bTy, VectorType cdTy,
    xegpu::DistributeLayoutAttr consumerLayout, int numSg,
    std::tuple<SmallVector<int64_t>, SmallVector<int64_t>, SmallVector<int64_t>>
        instDataVecs,
    const xegpu::uArch::MMAInstructionInterface *uArchInstruction) {
  SmallVector<int64_t> instDataA = std::get<0>(instDataVecs);
  SmallVector<int64_t> instDataB = std::get<1>(instDataVecs);
  SmallVector<int64_t> instDataCD = std::get<2>(instDataVecs);

  std::optional<LayoutRepresentation> consumerSgLayout = std::nullopt;
  if (consumerLayout && consumerLayout.isForWorkgroup()) {
    consumerSgLayout = consumerLayout.getEffectiveSgLayoutAsInt();
  }

  // Picks the best subgroup layout common to A, B and C/D for the given
  // inst_data, or std::nullopt if there is none.
  auto pickSgLayout = [&]() -> std::optional<LayoutRepresentation> {
    auto layoutsA = getSgLayoutCandidates(aTy.getShape(), instDataA, numSg,
                                          /*broadcastDim=*/aTy.getRank() - 1);
    auto layoutsB = getSgLayoutCandidates(bTy.getShape(), instDataB, numSg,
                                          /*broadcastDim=*/bTy.getRank() - 2);
    auto layoutsCD = getSgLayoutCandidates(cdTy.getShape(), instDataCD, numSg);
    if (layoutsA.empty() || layoutsB.empty() || layoutsCD.empty())
      return std::nullopt;

    std::optional<LayoutRepresentation> bestPick;
    for (auto &sgLayout : layoutsB) {
      if (llvm::is_contained(layoutsA, sgLayout) &&
          llvm::is_contained(layoutsCD, sgLayout)) {
        // Is in (A and B and CD) and matches consumer -> best pick
        if (consumerSgLayout.has_value() && sgLayout == *consumerSgLayout)
          return sgLayout;
        // Is in (A and B and CD) layoutsB is ordered from most
        // balanced to least. So the first one we see is the most balanced
        // one, remember it and later only update if there is one that matches
        // the consumer.
        if (!bestPick)
          bestPick = sgLayout;
      }
    }
    return bestPick;
  };

  // Try supported M (repeat count) values, largest first, until one admits a
  // common subgroup layout. N and K are fixed, so only M can shrink.
  int64_t mDimA = aTy.getRank() - 2;
  int64_t mDimCD = cdTy.getRank() - 2;
  auto supportedM = uArchInstruction->getSupportedM(aTy.getElementType());
  llvm::sort(supportedM, std::greater<uint32_t>());

  std::optional<LayoutRepresentation> bestPick;
  for (unsigned m : supportedM) {
    if (m == 0 || aTy.getShape()[mDimA] % m != 0)
      continue;
    instDataA[mDimA] = m;
    instDataCD[mDimCD] = m;
    if ((bestPick = pickSgLayout()))
      break;
  }
  if (!bestPick)
    return std::nullopt;

  const auto &picked = *bestPick;

  auto dpasALayout = buildSgLayout(context, aTy.getShape(), picked,
                                   /*dimK=*/aTy.getRank() - 1);
  auto dpasBLayout = buildSgLayout(context, bTy.getShape(), picked,
                                   /*dimK=*/bTy.getRank() - 2);
  auto dpasCDLayout = buildSgLayout(context, cdTy.getShape(), picked);
  return std::make_tuple(dpasALayout, dpasBLayout, dpasCDLayout);
}

/// Sets up the anchor layouts for dpas operands (A, B, and C/D).
/// The numSg and consumerLayout (optional) are only used by sg layout
/// creation.
std::optional<
    std::tuple<xegpu::DistributeLayoutAttr, xegpu::DistributeLayoutAttr,
               xegpu::DistributeLayoutAttr>>
xegpu::setupDpasLayout(xegpu::LayoutKind layoutKind, VectorType aTy,
                       VectorType bTy, VectorType cdTy,
                       xegpu::DistributeLayoutAttr consumerLayout, int numSg,
                       const xegpu::uArch::uArch *uArch) {
  auto context = aTy.getContext();
  const auto *uArchInstruction =
      dyn_cast<xegpu::uArch::SubgroupMatrixMultiplyAcc>(uArch->getInstruction(
          xegpu::uArch::InstructionKind::SubgroupMatrixMultiplyAcc));
  if (!uArchInstruction)
    return std::nullopt;
  auto subgroupSize = uArch->getSubgroupSize();

  auto [laneLayoutA, laneDataA, orderA] =
      compute2DBlockIOLaneLayout(aTy.getShape(), subgroupSize,
                                 aTy.getElementType().getIntOrFloatBitWidth(),
                                 uArchInstruction->getPackedFormatBitSizeA());
  auto [laneLayoutB, laneDataB, orderB] = compute2DBlockIOLaneLayout(
      bTy.getShape(), subgroupSize,
      bTy.getElementType().getIntOrFloatBitWidth(),
      uArchInstruction->getPackedFormatBitSizeB(), /*vnni=*/true);
  auto [laneLayoutCD, laneDataCD, orderCD] =
      compute2DBlockIOLaneLayout(cdTy.getShape(), subgroupSize,
                                 cdTy.getElementType().getIntOrFloatBitWidth(),
                                 cdTy.getElementType().getIntOrFloatBitWidth());

  auto instDataVecs = getDpasInstDataLayouts(aTy, bTy, cdTy, uArchInstruction);
  if (!instDataVecs)
    return std::nullopt;

  if (layoutKind == xegpu::LayoutKind::Subgroup) {
    assert(numSg > 0 &&
           "Number of subgroups must be provided for sg layout creation.");
    return getDpasSubgroupLayouts(context, aTy, bTy, cdTy, consumerLayout,
                                  numSg, *instDataVecs, uArchInstruction);
  } else if (layoutKind == xegpu::LayoutKind::InstData) {
    auto [instDataA, instDataB, instDataCD] = *instDataVecs;
    return std::make_tuple(
        buildInstDataLayoutWithLane(context, instDataA, laneLayoutA, laneDataA),
        buildInstDataLayoutWithLane(context, instDataB, laneLayoutB, laneDataB),
        buildInstDataLayoutWithLane(context, instDataCD, laneLayoutCD,
                                    laneDataCD));
  } else if (layoutKind == xegpu::LayoutKind::Lane) {
    auto aLayout = buildLaneLayout(context, laneLayoutA, laneDataA);
    auto bLayout = buildLaneLayout(context, laneLayoutB, laneDataB);
    auto cdLayout = buildLaneLayout(context, laneLayoutCD, laneDataCD);
    return std::make_tuple(aLayout, bLayout, cdLayout);
  }
  return std::nullopt;
}

/// Infers the A and B anchor layouts of a dpas op from its C/D anchor.
std::optional<
    std::pair<xegpu::DistributeLayoutAttr, xegpu::DistributeLayoutAttr>>
xegpu::inferDpasABLayoutsFromCD(xegpu::LayoutKind layoutKind,
                                xegpu::DistributeLayoutAttr cdLayout,
                                VectorType aTy, VectorType bTy, VectorType cdTy,
                                const xegpu::uArch::uArch *uArch) {
  auto context = aTy.getContext();
  int64_t rank = cdTy.getRank();
  if (!isa_and_present<xegpu::LayoutAttr>(cdLayout) || rank < 2 ||
      aTy.getRank() != rank || bTy.getRank() != rank ||
      cdLayout.getRank() != rank)
    return std::nullopt;
  int64_t mDim = rank - 2, nDim = rank - 1;
  // K is the innermost dim of A and the second innermost dim of B.
  int64_t kDimA = rank - 1, kDimB = rank - 2;

  if (layoutKind == xegpu::LayoutKind::Subgroup) {
    SmallVector<int64_t> sgLayout = cdLayout.getEffectiveSgLayoutAsInt();
    SmallVector<int64_t> sgData = cdLayout.getEffectiveSgDataAsInt();
    // Each subgroup multiplies its A and B tiles of the same batch, so a batch
    // dim cannot be distributed round-robin.
    for (int64_t dim = 0; dim < mDim; ++dim)
      if (cdTy.getDimSize(dim) != sgLayout[dim] * sgData[dim])
        return std::nullopt;
    SmallVector<int64_t> sgDataA(sgData), sgDataB(sgData);
    sgDataA[kDimA] = aTy.getDimSize(kDimA);
    sgDataB[kDimB] = bTy.getDimSize(kDimB);
    return std::make_pair(
        buildLayout(context, sgLayout, sgDataA, /*inst_data=*/{},
                    /*lane_layout=*/{}, /*lane_data=*/{}, cdLayout.getOrder()),
        buildLayout(context, sgLayout, sgDataB, /*inst_data=*/{},
                    /*lane_layout=*/{}, /*lane_data=*/{}, cdLayout.getOrder()));
  }

  SmallVector<int64_t> instDataCD = cdLayout.getEffectiveInstDataAsInt();
  if (layoutKind == xegpu::LayoutKind::InstData && !instDataCD.empty()) {
    const auto *uArchInstruction =
        dyn_cast<xegpu::uArch::SubgroupMatrixMultiplyAcc>(uArch->getInstruction(
            xegpu::uArch::InstructionKind::SubgroupMatrixMultiplyAcc));
    if (!uArchInstruction)
      return std::nullopt;
    // A DPAS instruction is 2D, so every batch dim is tiled by 1.
    if (llvm::any_of(ArrayRef(instDataCD).drop_back(2),
                     [](int64_t size) { return size != 1; }))
      return std::nullopt;
    int64_t m = instDataCD[mDim], n = instDataCD[nDim];
    auto isSupported = [](ArrayRef<uint32_t> sizes, int64_t size) {
      return llvm::is_contained(sizes, static_cast<uint32_t>(size));
    };
    auto supportedK = uArchInstruction->getSupportedK(aTy.getElementType());
    if (supportedK.empty() ||
        !isSupported(uArchInstruction->getSupportedM(aTy.getElementType()),
                     m) ||
        !isSupported(uArchInstruction->getSupportedN(bTy.getElementType()),
                     n) ||
        !isSupported(uArchInstruction->getSupportedN(cdTy.getElementType()), n))
      return std::nullopt;
    int64_t k = supportedK.front();
    if (cdTy.getDimSize(mDim) % m != 0 || cdTy.getDimSize(nDim) % n != 0 ||
        aTy.getDimSize(kDimA) % k != 0)
      return std::nullopt;
    SmallVector<int64_t> instDataA(rank, 1), instDataB(rank, 1);
    instDataA[mDim] = m;
    instDataA[kDimA] = k;
    instDataB[kDimB] = k;
    instDataB[nDim] = n;
    return std::make_pair(
        buildLayout(context, /*sg_layout=*/{}, /*sg_data=*/{}, instDataA,
                    /*lane_layout=*/{}, /*lane_data=*/{}),
        buildLayout(context, /*sg_layout=*/{}, /*sg_data=*/{}, instDataB,
                    /*lane_layout=*/{}, /*lane_data=*/{}));
  }

  if (layoutKind == xegpu::LayoutKind::Lane ||
      layoutKind == xegpu::LayoutKind::InstData) {
    // The C/D anchor has only lane fields.
    // The DPAS lane layouts depend only on the operand types, so the default
    // A / B layouts pair only with the native C/D lane layout.
    auto layouts =
        setupDpasLayout(layoutKind, aTy, bTy, cdTy, /*consumerLayout=*/nullptr,
                        /*numSg=*/0, uArch);
    if (!layouts)
      return std::nullopt;
    auto [aLayout, bLayout, nativeCDLayout] = *layouts;
    if (cdLayout.getEffectiveLaneLayoutAsInt() !=
            nativeCDLayout.getEffectiveLaneLayoutAsInt() ||
        cdLayout.getEffectiveLaneDataAsInt() !=
            nativeCDLayout.getEffectiveLaneDataAsInt())
      return std::nullopt;
    return std::make_pair(aLayout, bLayout);
  }
  return std::nullopt;
}

/// Helper to create a scale layout derived from a matrix operand layout.
/// The scale layout is computed by mapping each dimension of the matrix
/// layout to the corresponding scale tensor dimension using the ratio
/// between the matrix and scale shapes.
static xegpu::DistributeLayoutAttr
createScaleLayout(mlir::MLIRContext *context, VectorType matrixTy,
                  VectorType scaleTy, xegpu::DistributeLayoutAttr matrixLayout,
                  bool isBScale, const xegpu::uArch::uArch *uArch) {
  if (!scaleTy || !matrixLayout)
    return nullptr;

  // Calculate scaling factor by dividing matrix shape by scale shape
  ArrayRef<int64_t> matrixShape = matrixTy.getShape();
  ArrayRef<int64_t> scaleShape = scaleTy.getShape();

  // Scale shapes can be 1D or 2D, handle both cases
  if (scaleShape.empty())
    return nullptr;

  auto uArchInstruction =
      dyn_cast<xegpu::uArch::SubgroupScaledMatrixMultiplyAcc>(
          uArch->getInstruction(
              xegpu::uArch::InstructionKind::SubgroupScaledMatrixMultiplyAcc));

  int64_t rank = matrixLayout.getRank();
  assert(rank >= 2 && "dpas layouts must be at least two dimensions");

  SmallVector<int64_t> sgLayout = matrixLayout.getEffectiveSgLayoutAsInt();
  SmallVector<int64_t> sgData = matrixLayout.getEffectiveSgDataAsInt();
  SmallVector<int64_t> instData = matrixLayout.getEffectiveInstDataAsInt();
  SmallVector<int64_t> laneLayout = matrixLayout.getEffectiveLaneLayoutAsInt();
  SmallVector<int64_t> laneData = matrixLayout.getEffectiveLaneDataAsInt();
  auto order = matrixLayout.getOrder();

  SmallVector<int64_t> scaleSgLayout;
  SmallVector<int64_t> scaleSgData;
  if (!sgLayout.empty() && !sgData.empty()) {
    scaleSgLayout.assign(sgLayout.begin(), sgLayout.end());
    scaleSgData.assign(sgData.begin(), sgData.end());
    scaleSgData[rank - 2] = std::max<int64_t>(
        scaleShape[rank - 2] / (matrixShape[rank - 2] / sgData[rank - 2]), 1);
    scaleSgData[rank - 1] = std::max<int64_t>(
        scaleShape[rank - 1] / (matrixShape[rank - 1] / sgData[rank - 1]), 1);
  }

  // For DPAS_MX scales: if matrix has inst_data, scale needs adjusted
  // inst_data. Scale inst_data is derived from matrix inst_data divided by
  // scale factor.
  SmallVector<int64_t> scaleInstData;
  if (!instData.empty()) {
    scaleInstData.assign(instData.begin(), instData.end());
    if (isBScale)
      scaleInstData[rank - 2] = std::max<int64_t>(
          scaleShape[rank - 2] / (matrixShape[rank - 2] / instData[rank - 2]),
          1);
    else
      scaleInstData[rank - 1] = std::max<int64_t>(
          scaleShape[rank - 1] / (matrixShape[rank - 1] / instData[rank - 1]),
          1);
  }

  SmallVector<int64_t> scaleLaneLayout;
  SmallVector<int64_t> scaleLaneData;
  if (!laneLayout.empty() && !laneData.empty()) {
    scaleLaneLayout.assign(laneLayout.begin(), laneLayout.end());
    scaleLaneData.assign(laneData.size(), 1);

    bool isRowMajor = uArchInstruction->isLaneLayoutRowMajorOrder();
    if (isBScale ^ isRowMajor)
      std::swap(scaleLaneLayout[rank - 2], scaleLaneLayout[rank - 1]);
    // Cap lane_layout by the per-instruction tile (inst_data) on each dim.
    // Then derive lane_data = inst_data / lane_layout so the Category A
    // invariant inst_data = lane_layout * lane_data * k (with k = 1) holds
    // for the scale operand's load_nd consumer.
    auto layoutCap = scaleInstData.empty() ? scaleShape : scaleInstData;
    for (int64_t d = rank - 2; d < rank; ++d)
      scaleLaneLayout[d] = std::min<int64_t>(layoutCap[d], scaleLaneLayout[d]);
  }
  return buildLayout(context, scaleSgLayout, scaleSgData, scaleInstData,
                     scaleLaneLayout, scaleLaneData, order);
}

/// Sets up the anchor layouts for dpas_mx operands (A, B, C/D, A_scale, and
/// B_scale). The numSg and consumerLayout (optional) are only used by sg
/// layout creation.
std::optional<
    std::tuple<xegpu::DistributeLayoutAttr, xegpu::DistributeLayoutAttr,
               xegpu::DistributeLayoutAttr, xegpu::DistributeLayoutAttr,
               xegpu::DistributeLayoutAttr>>
xegpu::setupDpasMxLayout(xegpu::LayoutKind layoutKind, VectorType aTy,
                         VectorType bTy, VectorType cdTy, VectorType aScaleTy,
                         VectorType bScaleTy,
                         xegpu::DistributeLayoutAttr consumerLayout, int numSg,
                         const xegpu::uArch::uArch *uArch) {
  auto context = aTy.getContext();
  const auto *uArchInstruction =
      dyn_cast<xegpu::uArch::SubgroupMatrixMultiplyAcc>(uArch->getInstruction(
          xegpu::uArch::InstructionKind::SubgroupMatrixMultiplyAcc));
  if (!uArchInstruction)
    return std::nullopt;
  auto subgroupSize = uArch->getSubgroupSize();

  auto [laneLayoutA, laneDataA, orderA] =
      compute2DBlockIOLaneLayout(aTy.getShape(), subgroupSize,
                                 aTy.getElementType().getIntOrFloatBitWidth(),
                                 uArchInstruction->getPackedFormatBitSizeA());
  auto [laneLayoutB, laneDataB, orderB] = compute2DBlockIOLaneLayout(
      bTy.getShape(), subgroupSize,
      bTy.getElementType().getIntOrFloatBitWidth(),
      uArchInstruction->getPackedFormatBitSizeB(), /*vnni=*/true);
  auto [laneLayoutCD, laneDataCD, orderCD] =
      compute2DBlockIOLaneLayout(cdTy.getShape(), subgroupSize,
                                 cdTy.getElementType().getIntOrFloatBitWidth(),
                                 cdTy.getElementType().getIntOrFloatBitWidth());
  auto instDataVecs = getDpasInstDataLayouts(aTy, bTy, cdTy, uArchInstruction);
  if (!instDataVecs)
    return std::nullopt;

  if (layoutKind == xegpu::LayoutKind::Subgroup) {
    assert(numSg > 0 &&
           "Number of subgroups must be provided for sg layout creation.");
    auto dpasLayouts =
        getDpasSubgroupLayouts(context, aTy, bTy, cdTy, consumerLayout, numSg,
                               *instDataVecs, uArchInstruction);
    if (!dpasLayouts)
      return std::nullopt;

    auto [dpasALayout, dpasBLayout, dpasCDLayout] = *dpasLayouts;

    // Create scale layouts
    auto aScaleLayout =
        createScaleLayout(context, aTy, aScaleTy, dpasALayout, false, uArch);

    auto bScaleLayout =
        createScaleLayout(context, bTy, bScaleTy, dpasBLayout, true, uArch);

    return std::make_tuple(dpasALayout, dpasBLayout, dpasCDLayout, aScaleLayout,
                           bScaleLayout);
  } else if (layoutKind == xegpu::LayoutKind::InstData) {

    auto [instDataA, instDataB, instDataCD] = *instDataVecs;

    auto dpasALayout =
        buildInstDataLayoutWithLane(context, instDataA, laneLayoutA, laneDataA);
    auto dpasBLayout =
        buildInstDataLayoutWithLane(context, instDataB, laneLayoutB, laneDataB);
    auto dpasCDLayout = buildInstDataLayoutWithLane(context, instDataCD,
                                                    laneLayoutCD, laneDataCD);

    auto aScaleLayout =
        createScaleLayout(context, aTy, aScaleTy, dpasALayout, false, uArch);
    auto bScaleLayout =
        createScaleLayout(context, bTy, bScaleTy, dpasBLayout, true, uArch);

    return std::make_tuple(dpasALayout, dpasBLayout, dpasCDLayout, aScaleLayout,
                           bScaleLayout);
  } else if (layoutKind == xegpu::LayoutKind::Lane) {
    auto dpasALayout = buildLaneLayout(context, laneLayoutA, laneDataA);
    auto dpasBLayout = buildLaneLayout(context, laneLayoutB, laneDataB);
    auto dpasCDLayout = buildLaneLayout(context, laneLayoutCD, laneDataCD);

    auto aScaleLayout =
        createScaleLayout(context, aTy, aScaleTy, dpasALayout, false, uArch);
    auto bScaleLayout =
        createScaleLayout(context, bTy, bScaleTy, dpasBLayout, true, uArch);

    return std::make_tuple(dpasALayout, dpasBLayout, dpasCDLayout, aScaleLayout,
                           bScaleLayout);
  }
  return std::nullopt;
}

/// Select a default 2D block IO layout without transpose or transform.
/// `numSg` is needed only in Subgroup mode. There, if `lowLevelAnchorLayout`
/// has inst_data, the subgroup layout is chosen to fit it and keeps its fields.
static xegpu::DistributeLayoutAttr setupDefault2DBlockIOLayout(
    xegpu::LayoutKind layoutKind, ArrayRef<int64_t> dataShape, Type elemTy,
    int numSg,
    const xegpu::uArch::BlockIOInstructionInterface *uArchInstruction,
    const xegpu::uArch::uArch *uArch,
    xegpu::DistributeLayoutAttr lowLevelAnchorLayout) {
  auto context = elemTy.getContext();
  auto subgroupSize = uArch->getSubgroupSize();
  assert(dataShape.size() >= 2 && "Expected at least 2D shape for ND op");

  if (layoutKind == xegpu::LayoutKind::Subgroup && lowLevelAnchorLayout) {
    SmallVector<int64_t> instData =
        lowLevelAnchorLayout.getEffectiveInstDataAsInt();
    if (!instData.empty()) {
      if (instData.size() != dataShape.size())
        return nullptr;
      auto sgLayouts = getSgLayoutCandidates(dataShape, instData, numSg);
      if (sgLayouts.empty())
        return nullptr;
      auto sgLayout = buildSgLayout(context, dataShape, sgLayouts.front());
      return lowLevelAnchorLayout.setSgLayoutAndData(
          sgLayout.getEffectiveSgLayoutAsInt(),
          sgLayout.getEffectiveSgDataAsInt());
    }
  }

  // Compute the default 2D block IO lane layout / lane data.
  unsigned bitwidth = elemTy.getIntOrFloatBitWidth();
  auto [laneLayout, laneData, order] =
      compute2DBlockIOLaneLayout(dataShape, subgroupSize, bitwidth,
                                 uArchInstruction->getPackedFormatBitSize());

  if (layoutKind == xegpu::LayoutKind::Lane)
    return buildLaneLayout(context, laneLayout, laneData);

  auto instData =
      get2DBlockIOInstDataLayout(dataShape, elemTy, uArchInstruction);
  // Shape not realizable as a 2D-block instruction; let the caller report it.
  if (!instData)
    return nullptr;

  if (layoutKind == xegpu::LayoutKind::InstData) {
    assert(isValidLaneLayout(*instData, laneLayout, laneData) &&
           "Expected the block IO layout to satisfy uArch block constraints");
    return buildInstDataLayoutWithLane(context, *instData, laneLayout,
                                       laneData);
  }

  if (layoutKind == xegpu::LayoutKind::Subgroup) {
    assert(numSg > 0 &&
           "Number of subgroups must be provided for sg layout creation.");
    return get2DBlockIOSubgroupLayout(context, dataShape, elemTy,
                                      uArchInstruction, numSg);
  }

  return nullptr;
}

/// Sets up the anchor layout for a store_nd operation. StoreNd picks its
/// own layout based on uArch block parameters (it does not take a consumer
/// layout, since it is a data sink).
xegpu::DistributeLayoutAttr xegpu::setupStoreNdAnchorLayout(
    xegpu::LayoutKind layoutKind, VectorType srcVecTy, int numSg,
    const xegpu::uArch::uArch *uArch,
    xegpu::DistributeLayoutAttr lowLevelAnchorLayout) {
  const auto *uArchInstruction =
      dyn_cast<xegpu::uArch::Subgroup2DBlockStoreInstruction>(
          uArch->getInstruction(
              xegpu::uArch::InstructionKind::Subgroup2DBlockStore));
  if (!uArchInstruction)
    return nullptr;
  return setupDefault2DBlockIOLayout(
      layoutKind, srcVecTy.getShape(), srcVecTy.getElementType(), numSg,
      uArchInstruction, uArch, lowLevelAnchorLayout);
}

/// Sets up the anchor layout for a prefetch_nd operation. PrefetchNd has no
/// consumer (it produces no value), so it picks its own layout from uArch
/// block parameters.
xegpu::DistributeLayoutAttr xegpu::setupPrefetchNdAnchorLayout(
    xegpu::LayoutKind layoutKind, xegpu::TensorDescType tdescTy, int numSg,
    const xegpu::uArch::uArch *uArch,
    xegpu::DistributeLayoutAttr lowLevelAnchorLayout) {
  const auto *uArchInstruction =
      dyn_cast<xegpu::uArch::Subgroup2DBlockPrefetchInstruction>(
          uArch->getInstruction(
              xegpu::uArch::InstructionKind::Subgroup2DBlockPrefetch));
  if (!uArchInstruction)
    return nullptr;
  return setupDefault2DBlockIOLayout(
      layoutKind, tdescTy.getShape(), tdescTy.getElementType(), numSg,
      uArchInstruction, uArch, lowLevelAnchorLayout);
}

/// Sets up the anchor layout for a load_nd operation. LoadNd takes a
/// consumer layout (from its result's downstream uses) and validates it
/// against uArch constraints; if valid, the consumer's `inst_data` /
/// `sg_layout` are honored. Otherwise the helper falls back to defaults
/// derived from uArch block parameters.
xegpu::DistributeLayoutAttr xegpu::setupLoadNdAnchorLayout(
    xegpu::LayoutKind layoutKind, VectorType resVecTy,
    xegpu::DistributeLayoutAttr consumerLayout, int numSg,
    const xegpu::uArch::uArch *uArch,
    xegpu::DistributeLayoutAttr lowLevelAnchorLayout) {
  // Loads without a requested layout use the default block IO layout.
  if (!consumerLayout) {
    const auto *uArchInstruction =
        dyn_cast<xegpu::uArch::Subgroup2DBlockLoadInstruction>(
            uArch->getInstruction(
                xegpu::uArch::InstructionKind::Subgroup2DBlockLoad));
    if (!uArchInstruction)
      return nullptr;
    return setupDefault2DBlockIOLayout(
        layoutKind, resVecTy.getShape(), resVecTy.getElementType(), numSg,
        uArchInstruction, uArch, lowLevelAnchorLayout);
  }
  if (layoutKind == xegpu::LayoutKind::Subgroup) {
    assert(consumerLayout.isForWorkgroup() &&
           "Expected consumer layout to be a complete workgroup-level layout");
    if (!lowLevelAnchorLayout ||
        lowLevelAnchorLayout.getEffectiveInstDataAsInt().empty())
      return consumerLayout;
    // The result takes the consumer's order, which must not renumber the user's
    // lanes.
    if (!hasEquivalentLaneOrder(lowLevelAnchorLayout, consumerLayout))
      return nullptr;
    return buildSgLayoutWithInstData(
        consumerLayout, lowLevelAnchorLayout.getEffectiveInstDataAsInt(),
        lowLevelAnchorLayout.getEffectiveLaneLayoutAsInt(),
        lowLevelAnchorLayout.getEffectiveLaneDataAsInt());
  }

  auto context = resVecTy.getContext();
  Type elemTy = resVecTy.getElementType();
  auto subgroupSize = uArch->getSubgroupSize();
  auto dataShape = resVecTy.getShape();
  const auto *uArchInstruction =
      dyn_cast<xegpu::uArch::Subgroup2DBlockLoadInstruction>(
          uArch->getInstruction(
              xegpu::uArch::InstructionKind::Subgroup2DBlockLoad));
  if (!uArchInstruction)
    return nullptr;

  int rank = resVecTy.getRank();
  SmallVector<int64_t> consumerInstData =
      consumerLayout.getEffectiveInstDataAsInt();
  SmallVector<int64_t> consumerLaneLayout =
      consumerLayout.getEffectiveLaneLayoutAsInt();
  SmallVector<int64_t> consumerLaneData =
      consumerLayout.getEffectiveLaneDataAsInt();

  assert(!consumerLaneLayout.empty() && !consumerLaneData.empty() &&
         "Expected consumer layout to have lane_layout and lane_data");
  // A consumer that has only lane fields does not restrict the block.
  if (consumerInstData.empty())
    llvm::append_range(consumerInstData, dataShape);

  // vertical lane layout means that the blockload must be transposed
  // note scaleA on PVC has vertical lane layout even without transposed order
  // attr
  bool hasTranspose =
      consumerLaneLayout[rank - 2] > 1 && consumerLaneLayout[rank - 1] == 1;
  // VNNI exists only below 32 bits.
  bool canTransform =
      elemTy.isIntOrFloat() &&
      elemTy.getIntOrFloatBitWidth() < uArch->getGeneralPackedFormatBitSize();
  bool hasTransform = !hasTranspose && canTransform &&
                      consumerLaneData[rank - 2] > 1 &&
                      consumerLaneData[rank - 1] == 1;
  assert((consumerLaneData[rank - 2] == 1 || consumerLaneData[rank - 1] == 1) &&
         "Expected consumer lane data to have at most one non-unit dim");

  if (layoutKind == xegpu::LayoutKind::InstData) {
    auto blockWHC = uArchInstruction->getBlockWidthHeightCount(
        elemTy, hasTransform, hasTranspose,
        /*upConv=*/false);
    if (!blockWHC)
      return nullptr;
    auto [bWidths, bHeights, bCounts] = blockWHC.value();

    // lane_layout and lane_data are the block load's own, not the consumer's: a
    // consumer may ask for more elements per lane than the hardware can pack,
    // e.g. an f32 multi_reduction wanting 16.
    unsigned packingSize = hasTransform || hasTranspose
                               ? uArch->getGeneralPackedFormatBitSize()
                               : uArchInstruction->getPackedFormatBitSize();
    // Some dpas_mx scales are too small for the packed element, so that no
    // block load delivers their layout. Those are loaded in the consumer's.
    auto useConsumerLayout = [&]() -> xegpu::DistributeLayoutAttr {
      if (!isValidLaneLayout(dataShape, consumerLaneLayout, consumerLaneData))
        return nullptr;
      return consumerLayout.setInstData(
          computeShapeRatio(dataShape, consumerInstData) ? consumerInstData
                                                         : dataShape);
    };
    // The packing dim is too narrow, e.g. a 8x2 8-bit scale whose lanes run
    // down the rows.
    int64_t packedElems =
        llvm::divideCeil(packingSize, elemTy.getIntOrFloatBitWidth());
    if (dataShape[hasTransform ? rank - 2 : rank - 1] % packedElems != 0)
      return useConsumerLayout();
    auto [laneLayout, laneData, order] = compute2DBlockIOLaneLayout(
        dataShape, subgroupSize, elemTy.getIntOrFloatBitWidth(), packingSize,
        hasTransform, hasTranspose);
    DenseI32ArrayAttr orderAttr =
        order.empty()
            ? nullptr
            : DenseI32ArrayAttr::get(
                  context, SmallVector<int32_t>(order.begin(), order.end()));

    // See whether the consumer's inst_data satisfies the block constraints.
    int64_t height = consumerInstData[rank - 2];
    int64_t width = consumerInstData[rank - 1];
    auto maxBlockCount = *llvm::max_element(bCounts);
    auto maxWidth = *llvm::max_element(bWidths);
    if (llvm::is_contained(bWidths, static_cast<int>(width)) ||
        (width % maxWidth == 0 && width / maxWidth < maxBlockCount)) {
      if (llvm::is_contained(bHeights, static_cast<int>(height))) {
        assert(isValidLaneLayout(consumerInstData, laneLayout, laneData) &&
               "Expected the load layout to satisfy uArch block constraints");
        return buildInstDataLayoutWithLane(context, consumerInstData,
                                           laneLayout, laneData, orderAttr);
      }
    }

    // The consumer's inst_data is not a usable block, so take the uArch's.
    // DPAS_MX scales land here. A scale whose innermost dim is too narrow to
    // spread packed lanes over (width 16 for an 8-bit scale needing 16 lanes of
    // 2 elements) cannot be loaded regularly; transformed, it packs down the
    // column instead. A vertical lane_layout is already transposed.
    // Only switch if a transformed load is possible (checking via a call
    // to 'get2DBlockIOInstDataLayout') otherwise keep the regularone and leave
    // the conflict to a convert_layout.
    if (!hasTranspose && !hasTransform &&
        consumerInstData[rank - 1] %
                (laneLayout[rank - 1] * laneData[rank - 1]) !=
            0 &&
        get2DBlockIOInstDataLayout(dataShape, elemTy, uArchInstruction,
                                   /*transform=*/true,
                                   /*transpose=*/false)) {
      hasTransform = true;
      std::tie(laneLayout, laneData, order) = compute2DBlockIOLaneLayout(
          dataShape, subgroupSize, elemTy.getIntOrFloatBitWidth(),
          uArch->getGeneralPackedFormatBitSize(), hasTransform, hasTranspose);
    }

    auto instData = get2DBlockIOInstDataLayout(
        dataShape, elemTy, uArchInstruction, hasTransform, hasTranspose);
    // Neither packing fits, e.g. a 2x16 8-bit scale.
    if (!instData && dataShape.back() == subgroupSize &&
        elemTy.getIntOrFloatBitWidth() < 16)
      return useConsumerLayout();
    // Shape not realizable as a 2D-block instruction; let the caller report it.
    if (!instData)
      return nullptr;
    assert(isValidLaneLayout(*instData, laneLayout, laneData) &&
           "Expected the load layout to satisfy uArch block constraints");
    return buildInstDataLayoutWithLane(context, *instData, laneLayout, laneData,
                                       orderAttr);
  }
  if (layoutKind == xegpu::LayoutKind::Lane) {
    assert(isValidLaneLayout(dataShape, consumerLaneLayout, consumerLaneData) &&
           "Expected the lane layout to satisfy uArch block constraints");
    return consumerLayout;
  }
  return nullptr;
}

/// Select the most balanced `numSg` factorization of `wgShape` whose sg_data
/// is a multiple of `instData`.
static xegpu::DistributeLayoutAttr
getDefaultScatterIOSubgroupLayout(mlir::MLIRContext *context,
                                  ArrayRef<int64_t> wgShape,
                                  ArrayRef<int64_t> instData, int numSg) {
  auto candidates = getSgLayoutCandidates(wgShape, instData, numSg);
  if (candidates.empty())
    return nullptr;
  // Candidates are ordered most-balanced first.
  return buildSgLayout(context, wgShape, candidates.front(), /*dimK=*/-1);
}

/// Select a default scatter IO layout with at most `maxChunkSize` elements
/// per lane. Instruction data is lane_layout * lane_data.
static xegpu::DistributeLayoutAttr setupDefaultScatterIOLayout(
    xegpu::LayoutKind layoutKind, mlir::MLIRContext *context, int maxChunkSize,
    ArrayRef<int64_t> srcShape, int subgroupSize, int numSg) {

  auto [laneLayout, laneData] =
      computeScatterIOLaneLayoutAndData(srcShape, subgroupSize, maxChunkSize);

  SmallVector<int64_t> instData(srcShape.size());
  for (size_t i = 0; i < srcShape.size(); ++i)
    instData[i] = laneLayout[i] * laneData[i];

  if (layoutKind == xegpu::LayoutKind::Subgroup) {
    assert(numSg > 0 &&
           "Number of subgroups must be provided for sg layout creation.");
    return getDefaultScatterIOSubgroupLayout(context, srcShape, instData,
                                             numSg);
  }
  if (layoutKind == xegpu::LayoutKind::InstData) {
    return buildInstDataLayoutWithLane(context, instData, laneLayout, laneData);
  }
  if (layoutKind == xegpu::LayoutKind::Lane) {
    return buildLaneLayout(context, laneLayout, laneData);
  }
  return nullptr;
}

/// Select a layout for load_gather or load_matrix. Reuse requested subgroup
/// layouts; otherwise keep the consumer's lane_layout, restrict lane_data to a
/// bounded innermost chunk, and in InstData mode set inst_data to
/// lane_layout * lane_data.
/// Without a requested layout, use the default scatter IO layout.
static xegpu::DistributeLayoutAttr setupGenericLoadAnchorLayout(
    xegpu::LayoutKind layoutKind, mlir::MLIRContext *context,
    xegpu::DistributeLayoutAttr consumerLayout, int maxChunkSize,
    ArrayRef<int64_t> resShape, int subgroupSize, int numSg) {

  if (!consumerLayout)
    return setupDefaultScatterIOLayout(layoutKind, context, maxChunkSize,
                                       resShape, subgroupSize, numSg);
  if (layoutKind == xegpu::LayoutKind::Subgroup)
    return consumerLayout;

  SmallVector<int64_t> consumerInstData =
      consumerLayout.getEffectiveInstDataAsInt();
  SmallVector<int64_t> consumerLaneLayout =
      consumerLayout.getEffectiveLaneLayoutAsInt();
  SmallVector<int64_t> consumerLaneData =
      consumerLayout.getEffectiveLaneDataAsInt();

  assert(!consumerLaneLayout.empty() && !consumerLaneData.empty() &&
         "Expected consumer layout to have lane_layout and lane_data");
  SmallVector<int64_t> laneLayout(consumerLaneLayout);

  // A matrix/gather load reads one contiguous span per lane, so a lane can pack
  // only along the innermost dim, and only up to maxChunkSize.
  SmallVector<int64_t> laneData(consumerLaneData.size(), 1);
  laneData.back() =
      std::min(consumerLaneData.back(), static_cast<int64_t>(maxChunkSize));

  if (layoutKind == xegpu::LayoutKind::InstData) {
    SmallVector<int64_t> instData;
    instData.resize(resShape.size());
    for (size_t i = 0; i < resShape.size(); ++i)
      instData[i] = laneLayout[i] * laneData[i];
    return buildInstDataLayoutWithLane(context, instData, laneLayout, laneData);
  }
  if (layoutKind == xegpu::LayoutKind::Lane)
    return buildLaneLayout(context, laneLayout, laneData);
  return nullptr;
}

/// Sets up the anchor layout for a load gather operation.
xegpu::DistributeLayoutAttr
xegpu::setupLoadGatherAnchorLayout(xegpu::LayoutKind layoutKind,
                                   VectorType resVecTy, int contigChunkSize,
                                   xegpu::DistributeLayoutAttr consumerLayout,
                                   int numSg, const uArch::uArch *uArch) {

  const int subgroupSize = uArch->getSubgroupSize();
  ArrayRef<int64_t> resShape = resVecTy.getShape();
  auto context = resVecTy.getContext();

  // The per-lane chunk is bounded by what the offsets prove contiguous
  // (`contigChunkSize`) and by what one lane can access in one instruction.
  const auto *uArchInstruction = dyn_cast<xegpu::uArch::LoadGatherInstruction>(
      uArch->getInstruction(xegpu::uArch::InstructionKind::LoadGather));
  int maxChunkSize =
      std::min(uArchInstruction->getMaxLaneAccessSizeBytes(), contigChunkSize);

  return setupGenericLoadAnchorLayout(layoutKind, context, consumerLayout,
                                      maxChunkSize, resShape, subgroupSize,
                                      numSg);
}

/// Sets up the anchor layout for load matrix operation.
/// TODO: enhance load matrix to indicate lowering to chunked load or not.
xegpu::DistributeLayoutAttr xegpu::setupLoadMatrixAnchorLayout(
    xegpu::LayoutKind layoutKind, VectorType resVecTy, int contigChunkSize,
    xegpu::DistributeLayoutAttr consumerLayout, int numSg,
    const xegpu::uArch::uArch *uArch) {

  const int subgroupSize = uArch->getSubgroupSize();
  ArrayRef<int64_t> resShape = resVecTy.getShape();
  auto context = resVecTy.getContext();

  const auto *uArchInstruction = dyn_cast<xegpu::uArch::LoadGatherInstruction>(
      uArch->getInstruction(xegpu::uArch::InstructionKind::LoadGather));
  int maxChunkSize =
      std::min(uArchInstruction->getMaxLaneAccessSizeBytes(), contigChunkSize);
  return setupGenericLoadAnchorLayout(layoutKind, context, consumerLayout,
                                      maxChunkSize, resShape, subgroupSize,
                                      numSg);
}

/// Sets up the anchor layout for a store scatter operation.
xegpu::DistributeLayoutAttr
xegpu::setupStoreScatterAnchorLayout(xegpu::LayoutKind layoutKind,
                                     VectorType srcVecTy, int contigChunkSize,
                                     int numSg, const uArch::uArch *uArch) {

  const int subgroupSize = uArch->getSubgroupSize();
  ArrayRef<int64_t> srcShape = srcVecTy.getShape();
  auto context = srcVecTy.getContext();

  // The per-lane chunk is bounded by what the offsets prove contiguous
  // (`contigChunkSize`) and by what one lane can access in one instruction.
  const auto *uArchInstruction =
      dyn_cast<xegpu::uArch::StoreScatterInstruction>(
          uArch->getInstruction(xegpu::uArch::InstructionKind::StoreScatter));
  int maxChunkSize =
      std::min(uArchInstruction->getMaxLaneAccessSizeBytes(), contigChunkSize);
  return setupDefaultScatterIOLayout(layoutKind, context, maxChunkSize,
                                     srcShape, subgroupSize, numSg);
}

/// Sets up the anchor layout for a store matrix operation.
xegpu::DistributeLayoutAttr xegpu::setupStoreMatrixAnchorLayout(
    xegpu::LayoutKind layoutKind, VectorType srcVecTy, int contigChunkSize,
    int numSg, const xegpu::uArch::uArch *uArch) {

  const int subgroupSize = uArch->getSubgroupSize();
  ArrayRef<int64_t> srcShape = srcVecTy.getShape();
  auto context = srcVecTy.getContext();

  const auto *uArchInstruction =
      dyn_cast<xegpu::uArch::StoreScatterInstruction>(
          uArch->getInstruction(xegpu::uArch::InstructionKind::StoreScatter));
  int maxChunkSize =
      std::min(uArchInstruction->getMaxLaneAccessSizeBytes(), contigChunkSize);

  return setupDefaultScatterIOLayout(layoutKind, context, maxChunkSize,
                                     srcShape, subgroupSize, numSg);
}

/// Completes a scatter IO layout by deriving lane_layout and lane_data from
/// `specifiedLayout`'s inst_data when they are missing. The layout is returned
/// unchanged if `specifiedLayout` is null, carries no inst_data, or already has
/// both lane_layout and lane_data.
///
/// When lane info is absent, inst_data is treated as the effective shape and
/// the lane factorization is filled in as follows:
///   - If `consumerLayout` is present and its lane_layout / lane_data are a
///     valid factorization of inst_data, that consumer lane info is reused so
///     the completed layout matches the consumer (avoiding a relayout).
///   - Otherwise a standard scatter-style factorization is computed via
///     `computeScatterIOLaneLayoutAndData`, bounded by `maxChunkSize` — the
///     per-lane load width reported by the uArch's LoadGather instruction
///     (`getMaxLaneAccessSizeBytes`).
///
std::optional<xegpu::DistributeLayoutAttr>
xegpu::completeScatterLoadLaneLayoutFromInstData(
    xegpu::DistributeLayoutAttr specifiedLayout,
    xegpu::DistributeLayoutAttr consumerLayout, Type elemTy,
    const xegpu::uArch::LoadGatherInstruction *uArchInstruction,
    const int subgroupSize) {
  if (!specifiedLayout)
    return specifiedLayout;
  SmallVector<int64_t> specifiedInstData =
      specifiedLayout.getEffectiveInstDataAsInt();
  if (specifiedInstData.empty())
    return specifiedLayout;
  if (!specifiedLayout.getEffectiveLaneLayoutAsInt().empty() &&
      !specifiedLayout.getEffectiveLaneDataAsInt().empty())
    return specifiedLayout;

  // Reuse the load-side setup with inst_data as the destination shape.
  auto *context = specifiedLayout.getContext();
  int maxChunkSize = uArchInstruction->getMaxLaneAccessSizeBytes();
  if (consumerLayout) {
    auto consumerLaneLayout = consumerLayout.getEffectiveLaneLayoutAsInt();
    auto consumerLaneData = consumerLayout.getEffectiveLaneDataAsInt();
    if (!consumerLaneLayout.empty() && !consumerLaneData.empty() &&
        isValidLaneLayout(specifiedInstData, consumerLaneLayout,
                          consumerLaneData))
      return buildInstDataLayoutWithLane(context, specifiedInstData,
                                         consumerLaneLayout, consumerLaneData);
  }
  auto [defLaneLayout, defLaneData] = computeScatterIOLaneLayoutAndData(
      specifiedInstData, subgroupSize, maxChunkSize);
  if (!isValidLaneLayout(specifiedInstData, defLaneLayout, defLaneData))
    return std::nullopt;
  return buildInstDataLayoutWithLane(context, specifiedInstData, defLaneLayout,
                                     defLaneData);
}

/// Like completeScatterLoadLaneLayoutFromInstData, but for scatter stores. A
/// store is a data sink, so lane info is derived purely from inst_data (bounded
/// by the uArch's per-lane store width); there is no consumer layout to reuse.
std::optional<xegpu::DistributeLayoutAttr>
xegpu::completeScatterStoreLaneLayoutFromInstData(
    xegpu::DistributeLayoutAttr specifiedLayout, Type elemTy,
    const xegpu::uArch::StoreScatterInstruction *uArchInstruction,
    const int subgroupSize) {
  if (!specifiedLayout)
    return specifiedLayout;
  SmallVector<int64_t> specifiedInstData =
      specifiedLayout.getEffectiveInstDataAsInt();
  if (specifiedInstData.empty())
    return specifiedLayout;
  if (!specifiedLayout.getEffectiveLaneLayoutAsInt().empty() &&
      !specifiedLayout.getEffectiveLaneDataAsInt().empty())
    return specifiedLayout;

  // Reuse the store-side setup with inst_data as the source shape.
  auto *context = specifiedLayout.getContext();
  int maxChunkSize = uArchInstruction->getMaxLaneAccessSizeBytes();
  auto [defLaneLayout, defLaneData] = computeScatterIOLaneLayoutAndData(
      specifiedInstData, subgroupSize, maxChunkSize);
  if (!isValidLaneLayout(specifiedInstData, defLaneLayout, defLaneData))
    return std::nullopt;
  return buildInstDataLayoutWithLane(context, specifiedInstData, defLaneLayout,
                                     defLaneData);
}

/// Completes a 2D-block store/prefetch layout from its inst_data. store_nd and
/// prefetch_nd are data sinks, so lane info is derived purely from inst_data
/// (no consumer to reuse). One helper serves both via
/// BlockIOInstructionInterface.
std::optional<xegpu::DistributeLayoutAttr>
xegpu::completeBlockStoreLaneLayoutFromInstData(
    xegpu::DistributeLayoutAttr specifiedLayout, Type elemTy,
    const xegpu::uArch::BlockIOInstructionInterface *uArchInstruction,
    const int subgroupSize) {
  if (!specifiedLayout)
    return specifiedLayout;
  SmallVector<int64_t> specifiedInstData =
      specifiedLayout.getEffectiveInstDataAsInt();
  if (specifiedInstData.empty())
    return specifiedLayout;
  if (!specifiedLayout.getEffectiveLaneLayoutAsInt().empty() &&
      !specifiedLayout.getEffectiveLaneDataAsInt().empty())
    return specifiedLayout;

  auto *context = specifiedLayout.getContext();
  auto [laneLayout, laneData, order] = compute2DBlockIOLaneLayout(
      specifiedInstData, subgroupSize, elemTy.getIntOrFloatBitWidth(),
      uArchInstruction->getPackedFormatBitSize());
  if (!isValidLaneLayout(specifiedInstData, laneLayout, laneData))
    return std::nullopt;
  return buildInstDataLayoutWithLane(context, specifiedInstData, laneLayout,
                                     laneData);
}

/// Like completeBlockStoreLaneLayoutFromInstData, but for load_nd. The
/// consumer's lane_data and order are reused as-is; lane_layout is rebuilt from
/// the consumer's lane_layout, bumping every non-unit dim up to the subgroup
/// size. The user-provided inst_data is preserved.
std::optional<xegpu::DistributeLayoutAttr>
xegpu::completeBlockLoadLaneLayoutFromInstData(
    xegpu::DistributeLayoutAttr specifiedLayout,
    xegpu::DistributeLayoutAttr consumerLayout, Type elemTy,
    const xegpu::uArch::BlockIOInstructionInterface *uArchInstruction,
    const int subgroupSize) {
  if (!specifiedLayout)
    return specifiedLayout;
  SmallVector<int64_t> specifiedInstData =
      specifiedLayout.getEffectiveInstDataAsInt();
  if (specifiedInstData.empty())
    return specifiedLayout;
  if (!specifiedLayout.getEffectiveLaneLayoutAsInt().empty() &&
      !specifiedLayout.getEffectiveLaneDataAsInt().empty())
    return specifiedLayout;
  if (!consumerLayout)
    return specifiedLayout;
  SmallVector<int64_t> consumerLaneLayout =
      consumerLayout.getEffectiveLaneLayoutAsInt();
  SmallVector<int64_t> consumerLaneData =
      consumerLayout.getEffectiveLaneDataAsInt();
  if (consumerLaneLayout.empty() || consumerLaneData.empty())
    return specifiedLayout;

  auto *context = specifiedLayout.getContext();
  int rank = specifiedInstData.size();

  SmallVector<int64_t> laneLayout;
  // set the laneLayout to use consumer's LaneLayout as base, but adjust its
  // size to match the subgroupsize in case its original value is larger than 1
  for (int i = 0; i < rank; i++) {
    if (consumerLaneLayout[i] > 1) {
      laneLayout.push_back(
          std::max(static_cast<int64_t>(subgroupSize), consumerLaneLayout[i]));
    } else {
      laneLayout.push_back(1);
    }
  }

  if (!isValidLaneLayout(specifiedInstData, laneLayout, consumerLaneData))
    return std::nullopt;
  // The order of a slice has the rank of its parent, not of the data.
  DenseI32ArrayAttr orderAttr = consumerLayout.getOrder();
  if (orderAttr && isa<xegpu::SliceAttr>(consumerLayout))
    orderAttr = DenseI32ArrayAttr::get(
        context,
        llvm::to_vector_of<int32_t>(consumerLayout.getEffectiveOrderAsInt()));
  return buildInstDataLayoutWithLane(context, specifiedInstData, laneLayout,
                                     consumerLaneData, orderAttr);
}

/// Completes user-provided DPAS A/B/C-D anchors that carry only inst_data by
/// filling in lane_layout / lane_data. The lane factorization mirrors the
/// InstData branch of `setupDpasLayout` (derived from each operand's shape and
/// matmul role, B using VNNI packing); the user's inst_data is preserved.
std::optional<
    std::tuple<xegpu::DistributeLayoutAttr, xegpu::DistributeLayoutAttr,
               xegpu::DistributeLayoutAttr>>
xegpu::completeDpasLaneLayoutFromInstData(xegpu::DistributeLayoutAttr aLayout,
                                          xegpu::DistributeLayoutAttr bLayout,
                                          xegpu::DistributeLayoutAttr cdLayout,
                                          VectorType aTy, VectorType bTy,
                                          VectorType cdTy,
                                          const xegpu::uArch::uArch *uArch) {
  auto context = aTy.getContext();
  const auto *uArchInstruction =
      dyn_cast<xegpu::uArch::SubgroupMatrixMultiplyAcc>(uArch->getInstruction(
          xegpu::uArch::InstructionKind::SubgroupMatrixMultiplyAcc));
  if (!uArchInstruction)
    return std::nullopt;
  auto subgroupSize = uArch->getSubgroupSize();
  llvm::SmallVector<int64_t> laneLayoutA, laneDataA, laneLayoutB, laneDataB,
      laneLayoutCD, laneDataCD;
  // DPAS operands are never transposed, so the order comes back empty.
  llvm::SmallVector<int64_t> orderA, orderB, orderCD;
  SmallVector<int64_t> instDataA = aLayout.getEffectiveInstDataAsInt();
  SmallVector<int64_t> instDataB = bLayout.getEffectiveInstDataAsInt();
  SmallVector<int64_t> instDataCD = cdLayout.getEffectiveInstDataAsInt();

  if (isa<xegpu::uArch::Xe2, xegpu::uArch::Xe3p>(uArch)) {
    std::tie(laneLayoutA, laneDataA, orderA) =
        compute2DBlockIOLaneLayout(aTy.getShape(), subgroupSize,
                                   aTy.getElementType().getIntOrFloatBitWidth(),
                                   uArchInstruction->getPackedFormatBitSizeA());
    std::tie(laneLayoutB, laneDataB, orderB) = compute2DBlockIOLaneLayout(
        bTy.getShape(), subgroupSize,
        bTy.getElementType().getIntOrFloatBitWidth(),
        uArchInstruction->getPackedFormatBitSizeB(), /*vnni=*/true);
    std::tie(laneLayoutCD, laneDataCD, orderCD) = compute2DBlockIOLaneLayout(
        cdTy.getShape(), subgroupSize,
        cdTy.getElementType().getIntOrFloatBitWidth(),
        cdTy.getElementType().getIntOrFloatBitWidth());
  } else {
    assert(false && "Unsupported uArch for DPAS lane layout completion");
  }

  if (!isValidLaneLayout(instDataA, laneLayoutA, laneDataA) ||
      !isValidLaneLayout(instDataB, laneLayoutB, laneDataB) ||
      !isValidLaneLayout(instDataCD, laneLayoutCD, laneDataCD))
    return std::nullopt;
  return std::make_tuple(
      buildInstDataLayoutWithLane(context, instDataA, laneLayoutA, laneDataA,
                                  aLayout.getOrder()),
      buildInstDataLayoutWithLane(context, instDataB, laneLayoutB, laneDataB,
                                  bLayout.getOrder()),
      buildInstDataLayoutWithLane(context, instDataCD, laneLayoutCD, laneDataCD,
                                  cdLayout.getOrder()));
}

/// Like completeDpasLaneLayoutFromInstData, but for dpas_mx: also re-derives
/// the A_scale / B_scale layouts from the completed A / B layouts via
/// `createScaleLayout`, matching the default path of `setupDpasMxLayout`.
std::optional<
    std::tuple<xegpu::DistributeLayoutAttr, xegpu::DistributeLayoutAttr,
               xegpu::DistributeLayoutAttr, xegpu::DistributeLayoutAttr,
               xegpu::DistributeLayoutAttr>>
xegpu::completeDpasMxLaneLayoutFromInstData(
    xegpu::DistributeLayoutAttr aLayout, xegpu::DistributeLayoutAttr bLayout,
    xegpu::DistributeLayoutAttr cdLayout, VectorType aTy, VectorType bTy,
    VectorType cdTy, VectorType aScaleTy, VectorType bScaleTy,
    const xegpu::uArch::uArch *uArch) {
  auto completed = completeDpasLaneLayoutFromInstData(
      aLayout, bLayout, cdLayout, aTy, bTy, cdTy, uArch);
  if (!completed)
    return std::nullopt;
  auto context = aTy.getContext();
  auto [completedA, completedB, completedCD] = *completed;

  auto aScaleLayout =
      createScaleLayout(context, aTy, aScaleTy, completedA, false, uArch);
  auto bScaleLayout =
      createScaleLayout(context, bTy, bScaleTy, completedB, true, uArch);

  return std::make_tuple(completedA, completedB, completedCD, aScaleLayout,
                         bScaleLayout);
}

/// Adds `instData` to `layout`, which has only lane fields. If it is absent, or
/// does not tile `dataShape` or fit the lanes, the whole op is one instruction
/// tile.
static xegpu::DistributeLayoutAttr
addInstDataToLaneLayout(xegpu::DistributeLayoutAttr layout,
                        ArrayRef<int64_t> dataShape,
                        std::optional<SmallVector<int64_t>> instData) {
  if (!layout || !layout.getEffectiveInstDataAsInt().empty() ||
      layout.getEffectiveLaneLayoutAsInt().empty() ||
      layout.getRank() != static_cast<int64_t>(dataShape.size()))
    return layout;
  if (instData && computeShapeRatio(dataShape, *instData) &&
      isValidLaneLayout(*instData, layout.getEffectiveLaneLayoutAsInt(),
                        layout.getEffectiveLaneDataAsInt()))
    return layout.setInstData(*instData);
  return layout.setInstData(dataShape);
}

xegpu::DistributeLayoutAttr xegpu::completeInstDataFromLaneLayout(
    xegpu::DistributeLayoutAttr layout, ArrayRef<int64_t> dataShape,
    Type elemTy,
    const xegpu::uArch::BlockIOInstructionInterface *blockIOInstruction) {
  SmallVector<int64_t> laneLayout = layout.getEffectiveLaneLayoutAsInt();
  SmallVector<int64_t> laneData = layout.getEffectiveLaneDataAsInt();
  int64_t rank = dataShape.size();
  std::optional<SmallVector<int64_t>> instData;
  if (!blockIOInstruction) {
    instData = llvm::map_to_vector(
        llvm::zip_equal(laneLayout, laneData),
        [](auto fields) { return std::get<0>(fields) * std::get<1>(fields); });
  } else if (rank >= 2 && static_cast<int64_t>(laneLayout.size()) == rank) {
    bool transpose = laneLayout[rank - 2] > 1 && laneLayout[rank - 1] == 1;
    bool transform = !transpose && laneData[rank - 2] > 1;
    instData = get2DBlockIOInstDataLayout(dataShape, elemTy, blockIOInstruction,
                                          transform, transpose);
  }
  return addInstDataToLaneLayout(layout, dataShape, std::move(instData));
}

std::optional<
    std::tuple<xegpu::DistributeLayoutAttr, xegpu::DistributeLayoutAttr,
               xegpu::DistributeLayoutAttr>>
xegpu::completeDpasInstDataFromLaneLayout(xegpu::DistributeLayoutAttr aLayout,
                                          xegpu::DistributeLayoutAttr bLayout,
                                          xegpu::DistributeLayoutAttr cdLayout,
                                          VectorType aTy, VectorType bTy,
                                          VectorType cdTy,
                                          const xegpu::uArch::uArch *uArch) {
  const auto *uArchInstruction =
      dyn_cast<xegpu::uArch::SubgroupMatrixMultiplyAcc>(uArch->getInstruction(
          xegpu::uArch::InstructionKind::SubgroupMatrixMultiplyAcc));
  if (!uArchInstruction)
    return std::nullopt;
  auto instData = getDpasInstDataLayouts(aTy, bTy, cdTy, uArchInstruction);
  if (!instData)
    return std::nullopt;
  auto [instDataA, instDataB, instDataCD] = *instData;
  return std::make_tuple(
      addInstDataToLaneLayout(aLayout, aTy.getShape(), instDataA),
      addInstDataToLaneLayout(bLayout, bTy.getShape(), instDataB),
      addInstDataToLaneLayout(cdLayout, cdTy.getShape(), instDataCD));
}

/// Sets up layout for reduction operations by creating a SliceAttr for the
/// result.
///
/// Algorithm Overview:
/// This function attempts to construct a source layout that, when sliced along
/// reduction dimensions, produces a result layout compatible with the
/// consumer layout.
///
/// For subgroup layouts, it first tries to align the source layout's subgroup
/// layout and data with the consumer's layout on non-reduction dimensions.
/// Then, it distributes remaining subgroups across reduction dimensions. When
/// the consumer slices exactly `reductionDims`, it reuses the slice's parent
/// for the source and adjusts sg_data on the reduction dimensions to fit the
/// source extent. This is a best-effort alignment: the goal is to pick a source
/// layout that minimizes redistribution against the consumer layout.
///
/// If the resulting source layout still differs from what some consumer
/// expects (e.g. a second, inconsistent consumer), that mismatch is reconciled
/// later by layout conflict resolution (`ResolveLayoutConflicts`), which
/// inserts a `convert_layout` op.
///
/// InstData kind: `computeReductionLaneLayoutAndData` derives lane_layout,
/// lane_data, and inst_data. It can preserve a reused parent's larger inst_data
/// on non-reduced dimensions, and keeps a reused parent's order.
///
/// Lane kind: a consumer sliced over exactly `reductionDims` is reused.
/// This preserves the lane layout chosen during instruction-data propagation.
/// For other consumer layouts, `computeReductionLaneLayoutAndData` derives
/// lane_layout and lane_data. See that helper for inst_data and lane layout
/// examples.
///
/// The function returns the *result* layout (the SliceAttr). The *source*
/// layout it decides on is the parent of that slice. The subgroup examples
/// below show both layouts.
///
/// Subgroup layout examples:
///   1. Row reduction on a 2D tensor:
///      srcShape=[32, 128], reductionDims=[1], resShape=[32], subgroupSize=16,
///      numSg=32
///      * Consumer Layout:
///        #xegpu.slice<#xegpu.layout<sg_layout=[4, 8], sg_data=[8, 8]>, dims =
///        [1]>
///      * Source Layout (decided by this function):
///        #xegpu.layout<sg_layout=[4, 8], sg_data=[8, 16]>
///      * Result Layout (returned):
///        #xegpu.slice<#xegpu.layout<sg_layout=[4, 8], sg_data=[8, 16]>, dims =
///        [1]>
///      The consumer slices exactly the reduction dim, so its parent layout is
///      reused for the source: sg_layout is kept, but the source's sg_data on
///      the reduction dim is grown from 8 to 16 (= srcShape[1] / sg_layout[1] =
///      128 / 8) so the source tile is evenly distributed over the reduction
///      dim. The non-reduction dimensions keep the consumer's distribution.
///
///   2. Same shapes as above, but the consumer has no reusable slice layout.
///      Copy its subgroup distribution onto non-reduction dims and assign the
///      remaining subgroups to reduction dims.
///      2a. * Consumer Layout:
///            #xegpu.layout<sg_layout=[32], sg_data=[1]>
///          * Source Layout (decided by this function):
///            #xegpu.layout<sg_layout=[32, 1], sg_data=[1, 128]>
///          * Result Layout (returned):
///            #xegpu.slice<#xegpu.layout<sg_layout=[32, 1], sg_data=[1, 128]>,
///            dims = [1]>
///          All 32 subgroups are assigned to non-reduction dim 0. Dim 1 stays
///          within each subgroup (sg_layout=1), so its sg_data is 128.
///      2b. * Consumer Layout:
///            #xegpu.slice<#xegpu.layout<sg_layout=[8, 2, 2], sg_data=[4, 64,
///            32]>, dims = [1, 2]>
///          * Source Layout (decided by this function):
///            #xegpu.layout<sg_layout=[8, 4], sg_data=[4, 32]>
///          * Result Layout (returned):
///            #xegpu.slice<#xegpu.layout<sg_layout=[8, 4], sg_data=[4, 32]>,
///            dims = [1]>
///          The consumer slices dims [1, 2], but the reduction uses dim 1.
///          Copy its effective sg_layout=[8] onto dim 0 and assign the
///          remaining four subgroups to dim 1.

xegpu::SliceAttr xegpu::setupMultiReductionResultLayout(
    xegpu::LayoutKind layoutKind, VectorType srcVecTy,
    DistributeLayoutAttr consumerLayout, SmallVector<int64_t> reductionDims,
    int numSg, const xegpu::uArch::uArch *uArch) {

  auto srcShape = srcVecTy.getShape();
  int srcRank = srcShape.size();
  auto context = srcVecTy.getContext();

  const int subgroupSize = uArch->getSubgroupSize();
  int64_t maxReduceVectorSize = 16; // extend to spirv vector Size
  xegpu::DistributeLayoutAttr srcLayout;
  if (layoutKind == xegpu::LayoutKind::Subgroup) {
    xegpu::DistributeLayoutAttr consumerParent = getSliceParentOnDims(
        dyn_cast_if_present<xegpu::SliceAttr>(consumerLayout), reductionDims);
    if (consumerParent) {
      srcLayout = consumerParent;
      SmallVector<int64_t> sgLayoutFromConsumer =
          srcLayout.getEffectiveSgLayoutAsInt();
      auto srcSgData = computeShapeRatio(srcShape, sgLayoutFromConsumer);
      if (srcSgData)
        for (int dim = 0; dim < srcRank; dim++) {
          if (llvm::is_contained(reductionDims, dim))
            srcLayout =
                srcLayout.setDimData(dim, srcSgData.value()[dim], -1, -1);
        }
    } else {
      SmallVector<int64_t> consumerSgLayout =
          consumerLayout ? consumerLayout.getEffectiveSgLayoutAsInt()
                         : SmallVector<int64_t>();
      SmallVector<int64_t> consumerSgData =
          consumerLayout ? consumerLayout.getEffectiveSgDataAsInt()
                         : SmallVector<int64_t>();
      SmallVector<int64_t> consumerOrder =
          consumerLayout ? consumerLayout.getEffectiveOrderAsInt()
                         : SmallVector<int64_t>();
      DenseI32ArrayAttr orderAttr =
          consumerLayout ? consumerLayout.getOrder() : nullptr;
      SmallVector<int64_t> sgLayout(srcRank), sgData(srcRank);
      int remainingSgCount =
          consumerLayout ? consumerLayout.getNumSubgroups() : numSg;
      int consumerIdx = 0;

      // First pass: match the consumer's layout on non-reduction dims.
      for (int i = 0; i < srcRank; i++) {
        if (!llvm::is_contained(reductionDims, i) &&
            consumerIdx < static_cast<int>(consumerSgLayout.size())) {
          sgLayout[i] = consumerSgLayout[consumerIdx];
          sgData[i] = consumerSgData[consumerIdx];
          remainingSgCount /= sgLayout[i];
          consumerIdx++;
        }
      }

      // Second pass: distribute remaining subgroups across the reduction dims.
      // The reduction-to-scalar case is handled only by this loop.
      for (int i = 0; i < srcRank; i++) {
        if (llvm::is_contained(reductionDims, i)) {
          sgLayout[i] =
              std::min(srcShape[i], static_cast<int64_t>(remainingSgCount));
          assert((srcShape[i] % sgLayout[i] == 0) &&
                 "source shape not divisible by sg_layout");
          sgData[i] = srcShape[i] / sgLayout[i];
          remainingSgCount /= sgLayout[i];
        }
      }
      // Preserve the consumer's order on the retained dims, and place each
      // reduction dim next to its neighbor dim in row-major order.
      DenseI32ArrayAttr resOrderAttr = nullptr;
      int numRetainedDims = srcRank - static_cast<int>(reductionDims.size());
      if (orderAttr && !orderAttr.empty() &&
          static_cast<int>(consumerOrder.size()) == numRetainedDims) {
        SmallVector<int64_t> retainedDims;
        for (int64_t dim = 0; dim < srcRank; dim++)
          if (!llvm::is_contained(reductionDims, dim))
            retainedDims.push_back(dim);
        SmallVector<int64_t> order = llvm::map_to_vector(
            consumerOrder, [&](int64_t dim) { return retainedDims[dim]; });
        auto placeNextTo = [&](int64_t dim, int64_t neighbor, bool faster) {
          auto *it = llvm::find(order, neighbor);
          order.insert(faster ? it : std::next(it), dim);
        };
        int64_t firstRetained = retainedDims.front();
        for (int64_t dim = firstRetained - 1; dim >= 0; dim--)
          placeNextTo(dim, dim + 1, /*faster=*/false);
        for (int64_t dim = firstRetained + 1; dim < srcRank; dim++)
          if (llvm::is_contained(reductionDims, dim))
            placeNextTo(dim, dim - 1, /*faster=*/true);
        resOrderAttr = DenseI32ArrayAttr::get(
            context, SmallVector<int32_t>(order.begin(), order.end()));
      }
      assert(remainingSgCount == 1 && "not all subgroups distributed");
      srcLayout = buildLayout(context, sgLayout, sgData,
                              /*instData=*/{}, /*laneLayout=*/{},
                              /*laneData=*/{}, resOrderAttr);
    }
  } else if (layoutKind == xegpu::LayoutKind::InstData) {
    auto [laneLayout, laneData, instData, order] =
        computeReductionLaneLayoutAndData(srcShape, reductionDims, subgroupSize,
                                          maxReduceVectorSize, consumerLayout);
    srcLayout = buildInstDataLayoutWithLane(context, instData, laneLayout,
                                            laneData, order);
  } else if (layoutKind == xegpu::LayoutKind::Lane) {
    xegpu::DistributeLayoutAttr consumerParent = getSliceParentOnDims(
        dyn_cast_if_present<xegpu::SliceAttr>(consumerLayout), reductionDims);
    if (consumerParent) {
      // at the lane level, the consumerSliceLayout can be directly reused
      // since the inst_data propagation already insert convert_layout if
      // the layout is not consistent
      srcLayout = consumerParent;
    } else {
      auto [laneLayout, laneData, instData, order] =
          computeReductionLaneLayoutAndData(srcShape, reductionDims,
                                            subgroupSize, maxReduceVectorSize,
                                            consumerLayout);
      (void)instData;
      (void)order;
      srcLayout = buildLaneLayout(context, laneLayout, laneData);
    }
  }

  return xegpu::SliceAttr::get(context, srcLayout,
                               DenseI64ArrayAttr::get(context, reductionDims));
}

/// Sets up layout for Reduction operations by creating a SliceAttr for the
/// result.
xegpu::SliceAttr
xegpu::setupReductionResultLayout(xegpu::LayoutKind layoutKind,
                                  VectorType srcVecTy,
                                  const xegpu::uArch::uArch *uArch) {

  auto srcShape = srcVecTy.getShape();
  auto context = srcVecTy.getContext();
  auto subgroupSize = uArch->getSubgroupSize();
  xegpu::LayoutAttr srcLayout;

  if (layoutKind == xegpu::LayoutKind::Subgroup) {
    assert(false &&
           "subgroup layout assignment not supported for reduction (op "
           "is not expected at this level).");
  } else {
    SmallVector<int64_t> laneLayout(1), laneData(1);
    laneLayout[0] = std::min(static_cast<int64_t>(subgroupSize), srcShape[0]);
    laneData[0] = 1;
    srcLayout =
        layoutKind == xegpu::LayoutKind::InstData
            ? buildInstDataLayoutWithLane(context, /*instData=*/laneLayout,
                                          laneLayout, laneData)
            : buildLaneLayout(context, laneLayout, laneData);
  }

  auto result = xegpu::SliceAttr::get(context, srcLayout,
                                      DenseI64ArrayAttr::get(context, 0));
  return result;
}

/// Adjusts `consumerLayout`'s innermost-dim data field selected by
/// `layoutKind` so that the source layout can be safely inferred by dividing
/// that value by `ratio`. Doubles the value until the divisibility constraint
/// is met, bounded above by `bound` like result-shape.
///
/// Used by ops whose source relates to the result by a fixed factor along the
/// innermost dim (e.g., bitcast: bitwidth ratio; interleave: 2x).
///
/// Divisibility constraints per LayoutKind:
///   - Subgroup: sgData[innermost] % ratio == 0
///   - InstData: laneData[innermost] % ratio == 0, if present, and
///               instData[innermost] % (laneLayout[innermost] * ratio) == 0
///               (laneLayout falls back to subgroupSize if absent)
///   - Lane:     laneData[innermost] % ratio == 0
static xegpu::DistributeLayoutAttr
adjustInnermostDimForDivisibility(xegpu::DistributeLayoutAttr consumerLayout,
                                  xegpu::LayoutKind layoutKind,
                                  size_t innerMostDim, int ratio, int64_t bound,
                                  const xegpu::uArch::uArch *uArch) {
  SmallVector<int64_t> sgData = consumerLayout.getEffectiveSgDataAsInt();
  SmallVector<int64_t> instData = consumerLayout.getEffectiveInstDataAsInt();
  SmallVector<int64_t> laneData = consumerLayout.getEffectiveLaneDataAsInt();
  SmallVector<int64_t> laneLayout =
      consumerLayout.getEffectiveLaneLayoutAsInt();

  int64_t sgDataValue = -1;
  int64_t instDataValue = -1;
  int64_t laneDataValue = -1;

  if (layoutKind == xegpu::LayoutKind::Subgroup) {
    sgDataValue = sgData[innerMostDim];
    while ((sgDataValue <= bound) && (sgDataValue % ratio) != 0)
      sgDataValue *= 2;
  } else if (layoutKind == xegpu::LayoutKind::InstData) {
    instDataValue = instData[innerMostDim];
    const int innermostDimLaneLayout = laneLayout.empty()
                                           ? uArch->getSubgroupSize()
                                           : laneLayout[innerMostDim];
    // The source divides lane_data by `ratio` too, and an instruction tile
    // holds whole lanes.
    int64_t lanePack = ratio;
    if (!laneData.empty()) {
      laneDataValue = laneData[innerMostDim];
      while ((laneDataValue <= bound) && (laneDataValue % ratio) != 0)
        laneDataValue *= 2;
      lanePack = laneDataValue;
    }
    while ((instDataValue <= bound) &&
           (instDataValue % (innermostDimLaneLayout * lanePack) != 0))
      instDataValue *= 2;
    assert((bound % instDataValue) == 0 &&
           "bound, instData, and laneLayout for innermost must be 2^n!");
  } else if (layoutKind == xegpu::LayoutKind::Lane) {
    laneDataValue = laneData[innerMostDim];
    while ((laneDataValue <= bound) && (laneDataValue % ratio) != 0)
      laneDataValue *= 2;
  }

  return consumerLayout.setDimData(innerMostDim, sgDataValue, instDataValue,
                                   laneDataValue);
}

/// Sets up the result layout for a bitcast operation.
/// When casting to a smaller bitwidth, adjusts the layout dimensions (sgData,
/// instData, or laneData) by multiplying by the bitwidth ratio to ensure the
/// result layout can be correctly divided back to the source layout during
/// inference.
///
/// Examples:
///   1. Casting f32 -> f16 (32-bit to 16-bit, bitWidthRatio = 2):
///      Consumer layout: instData=[1, 16], subgroupSize=16
///      Source shape: [8, 32]
///      Result layout: instData=[1, 32] (16 * 2)
///      The innermost dimension is multiplied by 2 to maintain consistency.
///
///   2. Casting f32 -> i8 (32-bit to 8-bit, bitWidthRatio = 4):
///      Consumer instData=[1, 16], subgroupSize=16
///      Source shape: [4, 128]
///      adjust the instData from [1, 16] to [1, 16 * 4 = 64]
///
///   3. Casting i8 -> i32 (8-bit to 32-bit, bitWidthRatio = 1/4):
///      Consumer layout: laneLayout=[1, 16], laneData=[1, 4]
///      No adjustment needed - returns consumer layout directly.
///
xegpu::DistributeLayoutAttr xegpu::setupBitCastResultLayout(
    xegpu::LayoutKind layoutKind, VectorType srcVecTy, VectorType resVecTy,
    DistributeLayoutAttr consumerLayout, const xegpu::uArch::uArch *uArch) {

  int srcElemTyBitWidth = srcVecTy.getElementType().getIntOrFloatBitWidth();
  int resElemTyBitWidth = resVecTy.getElementType().getIntOrFloatBitWidth();

  ArrayRef<int64_t> srcShape = srcVecTy.getShape();
  ArrayRef<int64_t> resShape = resVecTy.getShape();

  assert(consumerLayout.getRank() == static_cast<int64_t>(srcShape.size()) &&
         "laneData must be available for all dimensions");

  // Casting to same/larger element type: result has fewer (or equal) elements
  // along the innermost dim, no adjustment needed.
  if (srcElemTyBitWidth <= resElemTyBitWidth)
    return consumerLayout;

  // Casting to smaller element type: result has more elements along innermost
  // dim. Adjust the innermost data field upward so the source layout can be
  // recovered by dividing by bitWidthRatio.
  size_t innerMostDim = srcShape.size() - 1;
  int bitWidthRatio = srcElemTyBitWidth / resElemTyBitWidth;
  return adjustInnermostDimForDivisibility(consumerLayout, layoutKind,
                                           innerMostDim, bitWidthRatio,
                                           resShape[innerMostDim], uArch);
}

/// Sets up the result layout for an interleave operation to ensure the source
/// layout can be safely derived. Interleave doubles the innermost dimension,
/// so the result layout must ensure that laneData is a multiple
/// of 2, and instData must be divisible by innermostDimLaneLayout * 2.
///
/// Example:
///   Interleave: vector<128x256xf4> -> vector<128x512xf4>
///   Consumer layout: laneLayout=[1, 16], laneData=[1, 4], instData=[1, 64]
///   Result layout adjustment to ensure source can be safely inferred:
///     - laneData must be >= 2 and multiple of 2 (so source = laneData/2 is
///     valid)
///     - instData must be divisible by (16 * 2 = 32) (so source = instData/2 is
///     valid)
///     - Adjusted instData: ensure (instData % 32 == 0)
///
xegpu::DistributeLayoutAttr xegpu::setupInterleaveResultLayout(
    xegpu::LayoutKind layoutKind, VectorType srcVecTy, VectorType resVecTy,
    DistributeLayoutAttr consumerLayout, const xegpu::uArch::uArch *uArch) {

  ArrayRef<int64_t> resShape = resVecTy.getShape();
  assert(consumerLayout.getRank() == static_cast<int64_t>(resShape.size()) &&
         "consumer layout rank must match source shape rank");

  // Interleave doubles the innermost dimension (ratio = 2). Adjust the
  // innermost data field so the source layout can be recovered by dividing
  // by 2.
  const size_t innerMostDim = resShape.size() - 1;
  constexpr int ratio = 2;
  return adjustInnermostDimForDivisibility(consumerLayout, layoutKind,
                                           innerMostDim, ratio,
                                           resShape[innerMostDim], uArch);
}

/// Checks that the tiles a split group is cut into walk the collapsed source
/// dim with one constant stride, which is what `collapseDims` assumes when it
/// multiplies a layout field across the group.
///
/// Along each dim the group is cut into `counts[dim]` tiles of `tileShape[dim]`
/// elements (empty for single-element tiles) taken from `shape[dim]`, which
/// gives the row-major strides. Walking from the innermost dim out, a dim cut
/// into several tiles steps by `tileShape[dim] * stride(dim)` and has to pick
/// up where the inner dims left off, `expectedStride`; a dim cut into one tile
/// does not step at all, so it only contributes its size.
static bool isContiguousTiling(ArrayRef<int64_t> dimGroup,
                               ArrayRef<int64_t> shape,
                               ArrayRef<int64_t> counts,
                               ArrayRef<int64_t> tileShape,
                               int64_t expectedStride) {
  int64_t stride = 1;
  for (int64_t dim : llvm::reverse(dimGroup)) {
    int64_t tileSize = tileShape.empty() ? 1 : tileShape[dim];
    if (counts[dim] != 1) {
      if (stride * tileSize != expectedStride)
        return false;
      expectedStride = stride * tileSize * counts[dim];
    }
    stride *= shape[dim];
  }
  return true;
}

/// Checks that collapsing `dimGroup` of a subgroup layout, which multiplies
/// sg_layout and sg_data across the group, distributes the collapsed dim
/// exactly like the group does. That holds in two cases:
/// - Replicas: every dim of the group is held whole, so all subgroups are
///   copies of each other.
/// - Tiling: no subgroup repeats another's tile, each sg tile is contiguous in
///   the collapsed dim, the next subgroup's tile follows it, and the group's
///   distributed dims are walked row-major. A dim may repeat its tiles
///   round-robin only when every outer dim of the group has sg_layout =
///   sg_data = 1, which the contiguity checks imply.
/// For example, sg_layout = [1, 2], sg_data = [32, 16] over 32x32 is rejected:
/// the sg tile 32x16 is not contiguous in the collapsed dim 1024.
static bool isCollapsibleSgGroup(ArrayRef<int64_t> dimGroup,
                                 ArrayRef<int64_t> shape,
                                 ArrayRef<int64_t> sgLayout,
                                 ArrayRef<int64_t> sgData,
                                 ArrayRef<int64_t> order) {
  // Each subgroup holds the whole group, so all subgroups are copies.
  if (llvm::all_of(dimGroup,
                   [&](int64_t dim) { return sgData[dim] == shape[dim]; }))
    return true;

  // Otherwise, no dim may hold copies: copies on some dims mixed with split
  // ones do not collapse.
  if (llvm::any_of(dimGroup, [&](int64_t dim) {
        return sgLayout[dim] * sgData[dim] > shape[dim];
      }))
    return false;

  // Dims split across subgroups must be ordered row-major, like the collapsed
  // dim (order[0] is the fastest).
  auto orderPos = [&](int64_t dim) {
    return std::distance(order.begin(), llvm::find(order, dim));
  };
  SmallVector<int64_t> spreadDims = llvm::filter_to_vector(
      dimGroup, [&](int64_t dim) { return sgLayout[dim] > 1; });
  for (size_t i = 1; i < spreadDims.size(); ++i)
    if (orderPos(spreadDims[i]) > orderPos(spreadDims[i - 1]))
      return false;

  int64_t collapsedSgData = 1;
  for (int64_t dim : dimGroup)
    collapsedSgData *= sgData[dim];
  return isContiguousTiling(dimGroup, shape, sgData, /*tileShape=*/{},
                            /*expectedStride=*/1) &&
         isContiguousTiling(dimGroup, shape, sgLayout, sgData,
                            /*expectedStride=*/collapsedSgData);
}

/// Subgroup level of setupShapeCastResultLayout. Keeps `consumerLayout` when
/// every split group collapses exactly (see isCollapsibleSgGroup). Otherwise,
/// the subgroups of each failing group move to its outermost dims, filling a
/// dim before moving inward. The result is a new layout, so it uses the
/// default order, under which the moved subgroups collapse exactly; a
/// convert_layout gives the consumer its own layout. Returns nullptr when the
/// subgroups do not fit the group's dims.
static xegpu::DistributeLayoutAttr
setupShapeCastSgResultLayout(ArrayRef<int64_t> resShape,
                             ArrayRef<SmallVector<int64_t>> splitDimGroups,
                             xegpu::DistributeLayoutAttr consumerLayout) {
  SmallVector<int64_t> sgLayout = consumerLayout.getEffectiveSgLayoutAsInt();
  SmallVector<int64_t> sgData = consumerLayout.getEffectiveSgDataAsInt();
  if (sgLayout.empty())
    return consumerLayout;
  SmallVector<int64_t> order = consumerLayout.getEffectiveOrderAsInt();
  if (llvm::all_of(splitDimGroups, [&](ArrayRef<int64_t> dimGroup) {
        return isCollapsibleSgGroup(dimGroup, resShape, sgLayout, sgData,
                                    order);
      }))
    return consumerLayout;

  // A slice's effective sg_layout leaves out the subgroups on its sliced dims,
  // so a layout rebuilt from it would not use all subgroups.
  if (isa<xegpu::SliceAttr>(consumerLayout))
    return nullptr;

  for (const SmallVector<int64_t> &dimGroup : splitDimGroups) {
    if (isCollapsibleSgGroup(dimGroup, resShape, sgLayout, sgData, order))
      continue;
    int64_t remaining = 1;
    for (int64_t dim : dimGroup)
      remaining *= sgLayout[dim];
    for (int64_t dim : dimGroup) {
      int64_t count = std::min(remaining, resShape[dim]);
      if (remaining % count != 0 || resShape[dim] % count != 0)
        return nullptr;
      sgLayout[dim] = count;
      sgData[dim] = resShape[dim] / count;
      remaining /= count;
    }
    if (remaining != 1)
      return nullptr;
  }
  // The inst_data and lane phases recompute their fields, so drop them.
  return buildLayout(consumerLayout.getContext(), sgLayout, sgData,
                     /*instData=*/{}, /*laneLayout=*/{}, /*laneData=*/{});
}

xegpu::DistributeLayoutAttr
xegpu::setupShapeCastResultLayout(xegpu::LayoutKind layoutKind,
                                  VectorType srcVecTy, VectorType resVecTy,
                                  DistributeLayoutAttr consumerLayout) {
  if (!consumerLayout)
    return consumerLayout;

  if (layoutKind == xegpu::LayoutKind::Subgroup) {
    SmallVector<SmallVector<int64_t>> splitDimGroups;
    if (!xegpu::matchSplitDimExpansion(srcVecTy.getShape(), resVecTy.getShape(),
                                       splitDimGroups))
      return consumerLayout;
    return setupShapeCastSgResultLayout(resVecTy.getShape(), splitDimGroups,
                                        consumerLayout);
  }

  ArrayRef<int64_t> resShape = resVecTy.getShape();
  SmallVector<SmallVector<int64_t>> splitDimGroups;
  if (!xegpu::matchSplitDimExpansion(srcVecTy.getShape(), resShape,
                                     splitDimGroups))
    return consumerLayout;

  SmallVector<int64_t> laneLayout =
      consumerLayout.getEffectiveLaneLayoutAsInt();
  SmallVector<int64_t> instData = consumerLayout.getEffectiveInstDataAsInt();

  xegpu::DistributeLayoutAttr resLayout = [&]() -> DistributeLayoutAttr {
    DistributeLayoutAttr layout = consumerLayout;
    for (const SmallVector<int64_t> &dimGroup : splitDimGroups) {
      size_t i = 0;
      while (i < dimGroup.size() && laneLayout[dimGroup[i]] == 1)
        ++i;

      for (++i; i < dimGroup.size(); ++i) {
        int64_t dim = dimGroup[i];
        int64_t dimSize = resShape[dim];
        int64_t lanes = laneLayout[dim];
        if (lanes <= 0 || dimSize % lanes != 0)
          return consumerLayout;
        layout =
            layout.setDimData(dim, /*sgData=*/-1,
                              instData.empty() ? -1 : dimSize, dimSize / lanes);
      }
    }
    return layout;
  }();

  // Stretching does not make every layout collapsible; reject the rest.
  SmallVector<int64_t> resInstData = resLayout.getEffectiveInstDataAsInt();
  SmallVector<int64_t> resLaneLayout = resLayout.getEffectiveLaneLayoutAsInt();
  SmallVector<int64_t> resLaneData = resLayout.getEffectiveLaneDataAsInt();

  for (const SmallVector<int64_t> &dimGroup : splitDimGroups) {
    // One lane's elements must be a single contiguous run of the collapsed dim.
    if (!isContiguousTiling(dimGroup, resShape, resLaneData, /*tileShape=*/{},
                            /*expectedStride=*/1))
      return nullptr;

    // Consecutive lanes must be exactly one such run apart.
    int64_t collapsedLaneData = 1;
    for (int64_t dim : dimGroup)
      collapsedLaneData *= resLaneData[dim];
    if (!isContiguousTiling(dimGroup, resShape, resLaneLayout, resLaneData,
                            /*expectedStride=*/collapsedLaneData))
      return nullptr;

    // The inst tile must walk the result shape the same way.
    if (!resInstData.empty() &&
        !isContiguousTiling(dimGroup, resShape, resInstData, /*tileShape=*/{},
                            /*expectedStride=*/1))
      return nullptr;
  }
  return resLayout;
}

/// Sets up the result layout for an insert strided slice operation.
/// Clamps lane_data to what the inserted slice holds per lane; inst_data is
/// kept (see inferInsertStridedSliceSourceLayout for the source's).
xegpu::DistributeLayoutAttr xegpu::setupInsertStridedSliceResultLayout(
    xegpu::LayoutKind layoutKind, VectorType srcVectorTy,
    VectorType resVectorTy, xegpu::DistributeLayoutAttr consumerLayout,
    const xegpu::uArch::uArch *uArch) {

  xegpu::DistributeLayoutAttr requiredResLayout;
  SmallVector<int64_t> consumerLaneData =
      consumerLayout.getEffectiveLaneDataAsInt();
  SmallVector<int64_t> consumerLaneLayout =
      consumerLayout.getEffectiveLaneLayoutAsInt();
  ArrayRef<int64_t> srcShape = srcVectorTy.getShape();
  int64_t laneDataValue = -1;

  requiredResLayout = consumerLayout;
  int srcRank = srcShape.size();

  if (layoutKind == xegpu::LayoutKind::Subgroup) {
    assert(false && "subgroup layout assignment not supported for "
                    "insertStridedSlice.");
  } else if (!consumerLaneLayout.empty() && !consumerLaneData.empty()) {
    for (int dim = 0; dim < srcRank; dim++) {
      // A size-1 source dim is broadcast across the lanes of that dim.
      if (srcShape[dim] == 1) {
        laneDataValue = 1;
      } else {
        assert(srcShape[dim] % consumerLaneLayout[dim] == 0 &&
               "srcShape must be divisible by laneLayout for all dimensions");
        laneDataValue = std::min(srcShape[dim] / consumerLaneLayout[dim],
                                 consumerLaneData[dim]);
      }
      requiredResLayout =
          requiredResLayout.setDimData(dim, -1, -1, laneDataValue);
    }
  }
  return requiredResLayout;
}

/// Back-propagates a known result layout to the layout required on `operand`
/// for a non-anchor (layout-propagating) vector op. Dispatches on the op kind —
/// broadcast, (multi)reduction, bitcast, shape/transpose, insert/extract,
/// interleave, etc. — applying the shape/permutation/bitwidth transform to
/// derive the source layout; elementwise and pass-through ops reuse resLayout
/// as-is. Returns nullptr for unknown ops or an absent result layout.
xegpu::DistributeLayoutAttr xegpu::inferSourceLayoutFromResultForNonAnchorOp(
    OpOperand &operand, xegpu::DistributeLayoutAttr resLayout) {
  if (!resLayout)
    return nullptr;
  Operation *op = operand.getOwner();
  unsigned idx = operand.getOperandNumber();

  // For vector::BroadcastOp, infer the source layout from the result layout.
  if (auto broadcast = dyn_cast<vector::BroadcastOp>(op)) {
    auto srcTy = dyn_cast<VectorType>(broadcast.getSourceType());
    if (!srcTy)
      return nullptr;
    return xegpu::inferBroadcastSourceLayout(
        resLayout, broadcast.getResultVectorType().getShape(),
        srcTy.getShape());
  }

  // For vector::MultiDimReductionOp, infer source layout from result layout
  // using reduction dims. Acc operand is expected to have the same layout as
  // the result.
  if (auto reduction = dyn_cast<vector::MultiDimReductionOp>(op)) {
    if (idx == 0) {
      SmallVector<int64_t> reductionDims(reduction.getReductionDims());
      return xegpu::inferMultiReductionSourceLayout(resLayout, reductionDims);
    }
    if (idx == 1)
      return resLayout;
  }

  if (auto reduction = dyn_cast<vector::ReductionOp>(op))
    return xegpu::inferReductionSourceLayout(resLayout);

  // For vector::BitCastOp, infer source layout from result layout using
  // element type bitwidths.
  if (auto bitcast = dyn_cast<vector::BitCastOp>(op)) {
    int resElemBitWidth =
        bitcast.getResultVectorType().getElementType().getIntOrFloatBitWidth();
    int srcElemBitWidth =
        bitcast.getSourceVectorType().getElementType().getIntOrFloatBitWidth();
    return xegpu::inferBitCastSourceLayout(resLayout, resElemBitWidth,
                                           srcElemBitWidth);
  }

  // For vector::ShapeCastOp, infer source layout from result layout using
  // shapes.
  if (auto shapeCast = dyn_cast<vector::ShapeCastOp>(op)) {
    return xegpu::inferShapeCastSourceLayout(
        resLayout, shapeCast.getResultVectorType().getShape(),
        shapeCast.getSourceVectorType().getShape());
  }

  // For vector::InsertStridedSliceOp, infer source layout from result
  // layout. Dest vector must have the same layout as the result.
  if (auto insertSlice = dyn_cast<vector::InsertStridedSliceOp>(op)) {
    if (idx == 0) {
      return xegpu::inferInsertStridedSliceSourceLayout(
          resLayout, insertSlice.getDestVectorType().getShape(),
          insertSlice.getSourceVectorType().getShape());
    }
    if (idx == 1)
      return resLayout;
  }

  // For vector::Insert Op, infer source layout from result layout using
  // shapes.
  if (auto insert = dyn_cast<vector::InsertOp>(op)) {
    VectorType resVecTy = dyn_cast<VectorType>(insert.getResult().getType());
    VectorType valueToStoreTy =
        dyn_cast<VectorType>(insert.getValueToStore().getType());

    if ((idx == 0) && valueToStoreTy) {
      return xegpu::inferInsertSourceLayout(resLayout, resVecTy.getShape(),
                                            valueToStoreTy.getShape());
    }
    if (idx == 1)
      return resLayout;
  }

  // For vector::Extract Op, infer source layout from result layout using
  // shapes.
  if (auto extract = dyn_cast<vector::ExtractOp>(op)) {
    VectorType srcVecTy = dyn_cast<VectorType>(extract.getSource().getType());
    VectorType resVecTy = dyn_cast<VectorType>(extract.getResult().getType());
    if (!srcVecTy || !resVecTy)
      return nullptr;
    return xegpu::inferExtractSourceLayout(resLayout, resVecTy.getShape(),
                                           srcVecTy.getShape());
  }

  // For vector::TransposeOp, infer source layout from result layout using
  // permutation.
  if (auto transpose = dyn_cast<vector::TransposeOp>(op)) {
    return xegpu::inferTransposeSourceLayout(resLayout,
                                             transpose.getPermutation());
  }

  // For vector::BitCastOp, infer source layout from result layout using
  // element type bitwidths.
  if (auto bitcast = dyn_cast<vector::BitCastOp>(op)) {
    int resElemBitWidth =
        bitcast.getResultVectorType().getElementType().getIntOrFloatBitWidth();
    int srcElemBitWidth =
        bitcast.getSourceVectorType().getElementType().getIntOrFloatBitWidth();
    return xegpu::inferBitCastSourceLayout(resLayout, resElemBitWidth,
                                           srcElemBitWidth);
  }

  // for vector::interleave
  if (auto interleave = dyn_cast<vector::InterleaveOp>(op)) {
    return xegpu::inferInterleaveSourceLayout(resLayout);
  }

  // for vector::deinterleave
  if (auto deinterleave = dyn_cast<vector::DeinterleaveOp>(op)) {
    return xegpu::inferDeinterleaveSourceLayout(resLayout);
  }

  // For vector::ExtractStridedSliceOp, simply return result layout
  if (dyn_cast<vector::ExtractStridedSliceOp>(op))
    return resLayout;

  // For elementwise operations, all operands must have the same layout as
  // the result.
  if (OpTrait::hasElementwiseMappableTraits(op) && op->getNumResults() == 1)
    return resLayout;

  return nullptr;
}

// For a loop terminator operand (scf.for's scf.yield, scf.while's
// scf.condition), returns the layout of the region iter_arg it forwards into,
// which is the authoritative loop-carried layout, or nullptr when that position
// was never assigned a layout. An scf.for with a static trip count of one never
// branches back into its body, so its yield operands feed no iter_arg; for
// those, returns the layout of the loop result instead.
static xegpu::DistributeLayoutAttr getLoopCarriedLayoutForYieldOperand(
    RegionBranchTerminatorOpInterface terminator, OpOperand &operand) {
  auto branch = dyn_cast<RegionBranchOpInterface>(terminator->getParentOp());
  if (!branch)
    return nullptr;
  RegionBranchSuccessorMapping mapping;
  branch.getSuccessorOperandInputMapping(mapping,
                                         RegionBranchPoint(terminator));
  auto it = mapping.find(&operand);
  if (it == mapping.end())
    return nullptr;
  // `it->second` lists where the yield operand flows: iter_arg and/or loop
  // result. A loop that runs exactly once has no iter_arg in the list; use the
  // loop result.
  if (llvm::none_of(it->second, llvm::IsaPred<BlockArgument>)) {
    for (Value input : it->second)
      if (auto result = dyn_cast<OpResult>(input))
        return xegpu::getDistributeLayoutAttr(result);
    return nullptr;
  }
  xegpu::DistributeLayoutAttr iterArgLayout;
  for (auto arg : llvm::make_isa_range<BlockArgument>(it->second)) {
    xegpu::DistributeLayoutAttr layout = xegpu::getDistributeLayoutAttr(arg);
    assert((!iterArgLayout || !layout || iterArgLayout.isEqualTo(layout)) &&
           "region inputs fed by one terminator operand disagree on layout");
    if (!iterArgLayout)
      iterArgLayout = layout;
  }
  return iterArgLayout;
}

// For the terminator of a region op that carries nothing back into its regions
// (scf.if), returns the layout of the parent result the operand feeds.
static xegpu::DistributeLayoutAttr getParentResultLayoutForYieldOperand(
    RegionBranchTerminatorOpInterface terminator, OpOperand &operand) {
  auto branch = dyn_cast<RegionBranchOpInterface>(terminator->getParentOp());
  if (!branch)
    return nullptr;
  RegionBranchSuccessorMapping mapping;
  branch.getSuccessorOperandInputMapping(mapping,
                                         RegionBranchPoint(terminator));
  auto it = mapping.find(&operand);
  if (it == mapping.end())
    return nullptr;
  for (Value input : it->second)
    if (auto result = dyn_cast<OpResult>(input))
      return xegpu::getDistributeLayoutAttr(result);
  return nullptr;
}

/// Returns the layout required on `operand`: anchor ops report their declared
/// per-operand layout directly; non-anchor ops back-derive it from their result
/// layout via inferSourceLayoutFromResultForNonAnchorOp.
xegpu::DistributeLayoutAttr xegpu::getConsumerLayoutAt(OpOperand &operand) {
  Operation *op = operand.getOwner();
  // Anchor ops declare the layout they
  // require on each operand. Trust that declaration directly so that
  // ResolveLayoutConflicts compares producer-vs-declared
  if (isa<xegpu::AnchorLayoutInterface>(op))
    return xegpu::getDistributeLayoutAttr(operand);
  // Region ops with forwarded operands (scf.for's and scf.while's inits) carry
  // the required operand layout as the layout_operand_N that
  // propagateRegionArgsToInits back-propagated from the region argument. Do not
  // re-derive it from that argument here: conflict resolution inserts
  // convert_layout ops as it walks, rewriting the argument's uses, so what
  // those uses require depends on how far the walk has progressed.
  if (isa<RegionBranchOpInterface>(op))
    return xegpu::getDistributeLayoutAttr(operand);
  // A region terminator requires the layout of the successor input its operand
  // feeds: the region iter_arg for a loop, and the parent result for a region
  // op with no loop-carried values (scf.if).
  if (auto terminator = dyn_cast<RegionBranchTerminatorOpInterface>(op)) {
    if (isa<LoopLikeOpInterface>(op->getParentOp()))
      return getLoopCarriedLayoutForYieldOperand(terminator, operand);
    return getParentResultLayoutForYieldOperand(terminator, operand);
  }
  // For non-anchor ops, derive the operand layout from the op's result
  // layout via op-specific semantics.
  xegpu::DistributeLayoutAttr resLayout;
  if (op->getNumResults() == 1 || isa<vector::DeinterleaveOp>(op))
    resLayout = xegpu::getDistributeLayoutAttr(op->getResult(0));
  return inferSourceLayoutFromResultForNonAnchorOp(operand, resLayout);
}
