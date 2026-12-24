//===- XeGPUPropagateLayout.cpp - XeGPU Layout Propagation ------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/XeGPU/IR/XeGPU.h"
#include "mlir/Dialect/XeGPU/Transforms/Passes.h"
#include "mlir/Dialect/XeGPU/Transforms/Transforms.h"
#include "mlir/Dialect/XeGPU/Transforms/XeGPULayoutImpl.h"
#include "mlir/Dialect/XeGPU/Utils/XeGPUUtils.h"
#include "mlir/Dialect/XeGPU/uArch/uArchCommon.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/RegionGraphTraits.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"
#include <numeric>

#define GEN_PASS_DEF_XEGPUPROPAGATELAYOUT
#include "mlir/Dialect/XeGPU/Transforms/Passes.h.inc"

#define DEBUG_TYPE "xegpu-propagate-layout"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")

using namespace mlir;

namespace {
/// Collects chunk constraints shared by a store and connected vector values.
/// A chunk is the innermost lane_data entry: elements held per lane.
/// getSharedLaneData finds these constraints before the backward scan reaches
/// the store's producers.
struct SharedLaneData {
  /// A chosen chunk must divide this greatest common divisor (gcd).
  std::optional<int64_t> limit;
  /// The required chunk, or 1 when the fixed layouts disagree.
  std::optional<int64_t> fixed;

  void addLimit(int64_t value) {
    limit = limit ? std::gcd(*limit, value) : value;
  }
  void addFixed(int64_t value) {
    fixed = !fixed || *fixed == value ? value : 1;
  }

  /// Returns the gcd of the store's run length and collected limits.
  /// A run contains elements next to each other in memory.
  /// Use a fixed chunk if it divides that gcd; otherwise use 1.
  /// Without a fixed chunk, return the gcd for the caller to narrow.
  /// The caller still checks the per-lane extent and access size limit.
  /// This does not prove that lowering can move elements between lanes.
  int64_t apply(int64_t contiguity) const {
    if (limit)
      contiguity = std::gcd(contiguity, *limit);
    if (fixed)
      contiguity = contiguity % *fixed == 0 ? *fixed : 1;
    return contiguity;
  }
};

//===----------------------------------------------------------------------===//
// LayoutPropagation
//===----------------------------------------------------------------------===//

/// Propagates layouts with a backward scan, then a forward fill.
///
/// Backward scan: the shared driver xegpu::walkBackward, used by both layout
/// propagation and layout recovery, calls the BackwardLayoutVisitor callbacks
/// visitTerminator / visitRegionOp / visitRegularOp.
///   - Order: ops are visited backward (consumers before producers), with an
///     op's regions before the op itself. Regions are visited against control
///     flow, so scf.while's before region comes before its after region.
///   - Exceptions: consumers across a loop back edge are visited after their
///     producer. For scf.while, that also covers the uses in its after region.
///
/// One decision per op:
///   - Values: a value takes the layout requested by its nearest consumer.
///     Requests are kept in one value -> layout map (requestedLayouts), which
///     each consumer overwrites. Because consumers are visited from farthest to
///     nearest, no program-order numbering is needed.
///   - Visitors (visit*Op) usually record layout decisions without changing
///     the IR. visitConvertLayoutOp is the exception at the inst_data level.
///     It fills missing lane fields of convert_layout during the scan.
///     Each visitor reads the layouts requested for the op's results.
///     It returns the layouts that the op requests for its operands.
///     It may also replace a result layout, as reductions require.
///     Anchor visitors also return their chosen layout attributes in
///     AnchorLayouts. commitDecisions writes the recorded decisions after
///     the scan. These include anchor attributes, temporary layouts, and
///     tensor_desc types. A reduction's scalar result also receives its
///     recorded layout.
///   - Anchor ops (AnchorLayoutInterface) honour an anchor layout given in the
///     input IR and at most complete it. Otherwise, anchor ops with results
///     (loads and dpas) decide from the layout requested for their result.
///     Their decisions are written into the IR only after the walk, so a loop
///     body walked again revises them with the layouts requested across the
///     back edge.
///
/// Region boundaries, in the backward scan:
///   - Terminators (visitTerminator): each operand takes the layout of the
///     region argument it feeds, if one has been requested, otherwise of the
///     region result, and gets it as layout_operand_N. This is
///     propagateRegionResultsToYieldOperands, shared with layout recovery,
///     which passes its use-point lookup.
///   - Init operands (visitRegionOp) take the layout of the region argument
///     they feed (propagateRegionArgsToInits).
///   - scf.while restriction: an after-region argument must be a pass-through
///     of a before-region argument. Otherwise propagation reports an error.
///
/// Forward fill (forwardFillUnassignedLayouts), in program order, does only
/// what needs information flowing forward:
///   - forwardFillRegularOp infers a result's layout from its operand
///     layouts, and warns "op has users but no layout assigned" when it
///     can't;
///   - forwardInitsToRegionArgs gives each loop init operand without a decided
///     layout the layout of its init value, to which the region argument it
///     feeds is bound;
///   - forwardYieldOperandsToRegionResults gives each region result the layout
///     of the terminator operand that feeds it;
///   - updateFunctionOpInterface updates the function signatures.
///
/// ResolveLayoutConflicts then reconciles producer and consumer layouts.
class LayoutPropagation final : public xegpu::BackwardLayoutVisitor {
public:
  LayoutPropagation(Operation *scopeRoot, xegpu::LayoutKind layoutKind)
      : scopeRoot(scopeRoot), layoutKind(layoutKind) {}

  /// Runs the backward scan over every function under `scopeRoot` and emits
  /// its diagnostics. The IR is unchanged until commitDecisions().
  LogicalResult run();

  /// Returns the layout requested by consumers of `val`, or null if unknown.
  xegpu::DistributeLayoutAttr getRequestedLayout(Value val) const {
    return requestedLayouts.lookup(val);
  }

  /// Prints requested layouts for function arguments and op results.
  void print(llvm::raw_ostream &os);

  /// Writes the decisions of the walk into the IR.
  void commitDecisions();

private:
  // Propagation functions fill `operands` with requested layouts. `results`
  // starts with layouts requested by consumers and may be overridden by the op.
  using LayoutsMutRef = MutableArrayRef<xegpu::DistributeLayoutAttr>;
  // Anchor propagation functions only read the layouts requested for their
  // results; an anchor's decision is returned in AnchorLayouts instead.
  using LayoutsRef = ArrayRef<xegpu::DistributeLayoutAttr>;
  // Layout attributes an anchor propagation function decides for its op, by
  // attribute name. The driver writes them into the IR after the walk (see
  // anchorDecisions), so the propagation functions themselves do not modify the
  // IR.
  using AnchorLayouts =
      SmallVector<std::pair<StringAttr, xegpu::DistributeLayoutAttr>, 3>;

  Operation *scopeRoot;
  xegpu::LayoutKind layoutKind;

  // Latest non-null layout requested by consumers of each value.
  DenseMap<Value, xegpu::DistributeLayoutAttr> requestedLayouts;
  // Layout attributes decided for each anchor op, written into the IR only
  // after the walk.
  DenseMap<Operation *, AnchorLayouts> anchorDecisions;
  // Layouts decided for uses (terminator and init operands, written as
  // layout_operand_N) and for values (op results, written as layout_result_N
  // or into a tensor_desc type, and tensor_desc region arguments).
  DenseMap<OpOperand *, xegpu::DistributeLayoutAttr> operandDecisions;
  DenseMap<Value, xegpu::DistributeLayoutAttr> valueDecisions;

  // A decision replaces the one from any earlier visit. A null (empty) one
  // means no decision on this visit and keeps the earlier one.
  void setOperandDecision(OpOperand &operand,
                          xegpu::DistributeLayoutAttr layout) {
    if (layout)
      operandDecisions[&operand] = layout;
  }
  void setValueDecision(Value value, xegpu::DistributeLayoutAttr layout) {
    if (layout)
      valueDecisions[value] = layout;
  }
  void setAnchorDecision(Operation *op, AnchorLayouts layouts) {
    if (!layouts.empty())
      anchorDecisions[op] = std::move(layouts);
  }
  xegpu::DistributeLayoutAttr getOperandDecision(OpOperand &operand) const {
    return operandDecisions.lookup(&operand);
  }
  // Diagnostics reported by the visits of each op, emitted only after the
  // walk: a later visit of the op replaces them, like its decisions.
  struct PendingDiagnostic {
    DiagnosticSeverity severity;
    std::string message;
  };
  llvm::MapVector<Operation *, SmallVector<PendingDiagnostic, 1>>
      pendingDiagnostics;
  // Emits the pending diagnostics; returns failure if any of them is an error.
  LogicalResult emitPendingDiagnostics();

  //===--------------------------------------------------------------------===//
  // Backward scan
  //===--------------------------------------------------------------------===//

  // A non-null requested layout replaces the one from any earlier visit.
  void recordRequestedLayout(Value val, xegpu::DistributeLayoutAttr layout) {
    if (layout)
      requestedLayouts[val] = layout;
  }
  void visitRegularOp(Operation *op) override;
  void visitTerminator(RegionBranchTerminatorOpInterface terminator) override;
  void visitRegionOp(RegionBranchOpInterface regionOp) override;
  bool shouldRevisitRegions(RegionBranchOpInterface regionOp) override;

  //===--------------------------------------------------------------------===//
  // Propagation functions
  //===--------------------------------------------------------------------===//

  void visitOperation(Operation *op, LayoutsMutRef operands,
                      LayoutsMutRef results, AnchorLayouts &anchorLayouts);

  void visitDpasOp(xegpu::DpasOp dpas, LayoutsMutRef operands,
                   LayoutsRef results, AnchorLayouts &anchorLayouts);
  void visitDpasMxOp(xegpu::DpasMxOp dpasMx, LayoutsMutRef operands,
                     LayoutsRef results, AnchorLayouts &anchorLayouts);
  void visitStoreNdOp(xegpu::StoreNdOp store, LayoutsMutRef operands,
                      LayoutsRef results, AnchorLayouts &anchorLayouts);
  void visitStoreScatterOp(xegpu::StoreScatterOp storeScatter,
                           LayoutsMutRef operands, LayoutsRef results,
                           AnchorLayouts &anchorLayouts);
  void visitLoadNdOp(xegpu::LoadNdOp load, LayoutsMutRef operands,
                     LayoutsRef results, AnchorLayouts &anchorLayouts);
  void visitLoadGatherOp(xegpu::LoadGatherOp load, LayoutsMutRef operands,
                         LayoutsRef results, AnchorLayouts &anchorLayouts);
  void visitPrefetchNdOp(xegpu::PrefetchNdOp prefetch, LayoutsMutRef operands,
                         LayoutsRef results, AnchorLayouts &anchorLayouts);
  void visitLoadMatrixOp(xegpu::LoadMatrixOp load, LayoutsMutRef operands,
                         LayoutsRef results, AnchorLayouts &anchorLayouts);
  void visitStoreMatrixOp(xegpu::StoreMatrixOp store, LayoutsMutRef operands,
                          LayoutsRef results, AnchorLayouts &anchorLayouts);
  void visitConvertLayoutOp(xegpu::ConvertLayoutOp convertLayout,
                            LayoutsMutRef operands, LayoutsMutRef results);
  void visitTransposeOp(vector::TransposeOp transpose, LayoutsMutRef operands,
                        LayoutsMutRef results);
  void visitVectorBitcastOp(vector::BitCastOp bitcast, LayoutsMutRef operands,
                            LayoutsMutRef results);
  void visitVectorInterleaveOp(vector::InterleaveOp interleave,
                               LayoutsMutRef operands, LayoutsMutRef results);
  void visitVectorDeinterleaveOp(vector::DeinterleaveOp deinterleave,
                                 LayoutsMutRef operands, LayoutsMutRef results);
  void visitVectorMultiReductionOp(vector::MultiDimReductionOp reduction,
                                   LayoutsMutRef operands,
                                   LayoutsMutRef results);
  void visitVectorReductionOp(vector::ReductionOp reduction,
                              LayoutsMutRef operands, LayoutsMutRef results);
  void visitVectorBroadCastOp(vector::BroadcastOp broadcast,
                              LayoutsMutRef operands, LayoutsMutRef results);
  void visitShapeCastOp(vector::ShapeCastOp shapeCast, LayoutsMutRef operands,
                        LayoutsMutRef results);
  void
  visitInsertStridedSliceOp(vector::InsertStridedSliceOp insertStridedSlice,
                            LayoutsMutRef operands, LayoutsMutRef results);

  bool hasParamsOfLayoutKind(xegpu::DistributeLayoutAttr anchorLayout);

  // Save each convert_layout's input_layout and target_layout before the scan.
  // visitConvertLayoutOp can fill missing lane fields while the scan runs.
  // getSharedLaneData reads these saved layouts to avoid visit-order changes.
  DenseMap<Operation *,
           std::pair<xegpu::DistributeLayoutAttr, xegpu::DistributeLayoutAttr>>
      originalConvertLayouts;
  SharedLaneData getSharedLaneData(Value value,
                                   const xegpu::uArch::uArch *uArch) const;

  // Number of subgroups for `op`. Missing count is fatal in subgroup mode.
  FailureOr<int64_t> getNumSgOrFail(Operation *op, int sgSize,
                                    xegpu::DistributeLayoutAttr consumerLayout);

  // Report a fatal propagation error.
  void markFailure(Operation *op, const llvm::Twine &message) {
    pendingDiagnostics[op].push_back(
        {DiagnosticSeverity::Error, message.str()});
  }
  // Report a propagation warning.
  void markWarning(Operation *op, const llvm::Twine &message) {
    pendingDiagnostics[op].push_back(
        {DiagnosticSeverity::Warning, message.str()});
  }
};
} // namespace

void LayoutPropagation::visitOperation(Operation *op, LayoutsMutRef operands,
                                       LayoutsMutRef results,
                                       AnchorLayouts &anchorLayouts) {
  TypeSwitch<Operation *>(op)
      .Case([&](xegpu::DpasOp op) {
        visitDpasOp(op, operands, results, anchorLayouts);
      })
      .Case([&](xegpu::DpasMxOp op) {
        visitDpasMxOp(op, operands, results, anchorLayouts);
      })
      .Case([&](xegpu::StoreNdOp op) {
        visitStoreNdOp(op, operands, results, anchorLayouts);
      })
      .Case([&](xegpu::StoreScatterOp op) {
        visitStoreScatterOp(op, operands, results, anchorLayouts);
      })
      .Case([&](xegpu::LoadNdOp op) {
        visitLoadNdOp(op, operands, results, anchorLayouts);
      })
      .Case([&](xegpu::LoadGatherOp op) {
        visitLoadGatherOp(op, operands, results, anchorLayouts);
      })
      .Case([&](xegpu::PrefetchNdOp op) {
        visitPrefetchNdOp(op, operands, results, anchorLayouts);
      })
      .Case([&](vector::TransposeOp op) {
        visitTransposeOp(op, operands, results);
      })
      .Case([&](vector::BitCastOp op) {
        visitVectorBitcastOp(op, operands, results);
      })
      .Case([&](vector::InterleaveOp op) {
        visitVectorInterleaveOp(op, operands, results);
      })
      .Case([&](vector::DeinterleaveOp op) {
        visitVectorDeinterleaveOp(op, operands, results);
      })
      .Case([&](vector::MultiDimReductionOp op) {
        visitVectorMultiReductionOp(op, operands, results);
      })
      .Case([&](vector::ReductionOp op) {
        visitVectorReductionOp(op, operands, results);
      })
      .Case([&](vector::BroadcastOp op) {
        visitVectorBroadCastOp(op, operands, results);
      })
      .Case([&](vector::ShapeCastOp op) {
        visitShapeCastOp(op, operands, results);
      })
      .Case([&](vector::InsertStridedSliceOp op) {
        visitInsertStridedSliceOp(op, operands, results);
      })
      .Case([&](xegpu::LoadMatrixOp op) {
        visitLoadMatrixOp(op, operands, results, anchorLayouts);
      })
      .Case([&](xegpu::StoreMatrixOp op) {
        visitStoreMatrixOp(op, operands, results, anchorLayouts);
      })
      .Case([&](xegpu::ConvertLayoutOp op) {
        visitConvertLayoutOp(op, operands, results);
      })
      // All other ops: every vector / tensor_desc operand takes the layout of
      // the first result that has one.
      .Default([&](Operation *op) {
        auto it = llvm::find_if(
            results, [](auto layout) { return static_cast<bool>(layout); });
        if (it == results.end())
          return;
        for (auto [operandLayout, operand] :
             llvm::zip_equal(operands, op->getOperands()))
          if (xegpu::isLayoutCarrierType(operand.getType()))
            operandLayout = *it;
      });
}

bool LayoutPropagation::hasParamsOfLayoutKind(
    xegpu::DistributeLayoutAttr anchorLayout) {
  if (anchorLayout == nullptr) {
    return false;
  }
  if (layoutKind == xegpu::LayoutKind::InstData) {
    return !(anchorLayout.getEffectiveInstDataAsInt().empty());
  }
  if (layoutKind == xegpu::LayoutKind::Lane) {
    return !(anchorLayout.getEffectiveLaneLayoutAsInt().empty() ||
             anchorLayout.getEffectiveLaneDataAsInt().empty());
  }
  if (layoutKind == xegpu::LayoutKind::Subgroup) {
    return !(anchorLayout.getEffectiveSgLayoutAsInt().empty() ||
             anchorLayout.getEffectiveSgDataAsInt().empty());
  }
  return false;
}

FailureOr<int64_t>
LayoutPropagation::getNumSgOrFail(Operation *op, int sgSize,
                                  xegpu::DistributeLayoutAttr consumerLayout) {
  // The consumer's sg_layout, when present, dictates the count.
  if (consumerLayout) {
    auto sgLayout = consumerLayout.getEffectiveSgLayoutAsInt();
    if (!sgLayout.empty())
      return llvm::product_of(sgLayout);
  }
  // Otherwise fall back to the kernel's known_block_size.
  if (FailureOr<int64_t> numSg =
          xegpu::getNumSubgroupsFromBlockSize(op, sgSize);
      succeeded(numSg))
    return *numSg;
  // Only subgroup mode needs the count; elsewhere a missing one is benign.
  if (layoutKind == xegpu::LayoutKind::Subgroup) {
    markFailure(op, "Unable to determine the number of subgroups for the "
                    "operation. Please check @known_block_size is properly "
                    "attached as kernel attributes, with power-of-two "
                    "dimensions covering at least one subgroup.");
    return failure();
  }
  return int64_t{0};
}

void LayoutPropagation::visitPrefetchNdOp(xegpu::PrefetchNdOp prefetch,
                                          LayoutsMutRef operands,
                                          LayoutsRef results,
                                          AnchorLayouts &anchorLayouts) {

  xegpu::DistributeLayoutAttr prefetchLayout;
  const auto *uArch = xegpu::uArch::getUArch(getChipStr(prefetch).value_or(""));
  if (!uArch)
    return;
  xegpu::DistributeLayoutAttr anchorLayout = prefetch.getLayoutAttr();
  if (hasParamsOfLayoutKind(anchorLayout)) {
    prefetchLayout = anchorLayout;
    if (layoutKind == xegpu::LayoutKind::InstData) {
      const auto *uArchInstruction =
          dyn_cast<xegpu::uArch::Subgroup2DBlockPrefetchInstruction>(
              uArch->getInstruction(
                  xegpu::uArch::InstructionKind::Subgroup2DBlockPrefetch));
      if (!uArchInstruction)
        return;
      auto completed = xegpu::completeBlockStoreLaneLayoutFromInstData(
          anchorLayout, prefetch.getTensorDescType().getElementType(),
          uArchInstruction, uArch->getSubgroupSize());
      if (!completed) {
        markWarning(
            prefetch,
            "Failed to identify lane layouts for the specified inst_data.");
        return;
      }
      anchorLayouts.emplace_back(prefetch.getLayoutAttrName(), *completed);
      prefetchLayout = *completed;
    }
  } else {
    auto tdescTy = prefetch.getTensorDescType();
    auto numSgOrErr =
        getNumSgOrFail(prefetch, uArch->getSubgroupSize(), nullptr);
    if (failed(numSgOrErr))
      return;

    auto layoutAttr = xegpu::setupPrefetchNdAnchorLayout(
        layoutKind, tdescTy, numSgOrErr.value_or(0), uArch);
    if (!layoutAttr) {
      markWarning(prefetch,
                  "Failed to determine required layout for prefetch_nd.");
      return;
    }
    prefetchLayout = layoutAttr;
    anchorLayouts.emplace_back(prefetch.getLayoutAttrName(), layoutAttr);
  }
  // Propagate the layout to the source tensor descriptor.
  operands[0] = prefetchLayout;
}

void LayoutPropagation::visitVectorMultiReductionOp(
    vector::MultiDimReductionOp reduction, LayoutsMutRef operands,
    LayoutsMutRef results) {
  Type resultTy = reduction.getDestType();
  // Vector reductions need a layout requested by a consumer; scalar reductions
  // choose their own result layout.
  xegpu::DistributeLayoutAttr consumerLayoutAttr;
  if (!resultTy.isIntOrFloat()) {
    consumerLayoutAttr = results[0];
    if (!consumerLayoutAttr)
      return;
  }

  VectorType sourceTy = reduction.getSourceVectorType();
  SmallVector<int64_t> reductionDims(reduction.getReductionDims());

  const auto *uArch =
      xegpu::uArch::getUArch(xegpu::getChipStr(reduction).value_or(""));
  if (!uArch)
    return;

  auto numSgOrErr =
      getNumSgOrFail(reduction, uArch->getSubgroupSize(), consumerLayoutAttr);
  if (failed(numSgOrErr))
    return;

  // Select a valid reduction layout; resolve consumer mismatches later.
  auto requiredResLayoutAttr = xegpu::setupMultiReductionResultLayout(
      layoutKind, sourceTy, consumerLayoutAttr, reductionDims,
      numSgOrErr.value_or(0), uArch);

  results[0] = requiredResLayoutAttr;

  // derive the source layout from the dominant layout and reduction dims
  auto srcLayoutAttr = xegpu::inferMultiReductionSourceLayout(
      requiredResLayoutAttr, reductionDims);

  operands[0] = srcLayoutAttr;
  // Accumulator should have the same layout as the result.
  operands[1] = requiredResLayoutAttr;
}

void LayoutPropagation::visitVectorReductionOp(vector::ReductionOp reduction,
                                               LayoutsMutRef operands,
                                               LayoutsMutRef results) {

  VectorType sourceTy = reduction.getSourceVectorType();
  const auto *uArch =
      xegpu::uArch::getUArch(xegpu::getChipStr(reduction).value_or(""));
  if (!uArch)
    return;

  auto requiredResLayoutAttr =
      xegpu::setupReductionResultLayout(layoutKind, sourceTy, uArch);
  results[0] = requiredResLayoutAttr;

  auto srcLayoutAttr = xegpu::inferReductionSourceLayout(requiredResLayoutAttr);
  operands[0] = srcLayoutAttr;
  if (reduction.getAcc())
    operands[1] = requiredResLayoutAttr;
}

void LayoutPropagation::visitVectorBroadCastOp(vector::BroadcastOp broadcast,
                                               LayoutsMutRef operands,
                                               LayoutsMutRef results) {
  // The layout of the result must be present.
  xegpu::DistributeLayoutAttr resultLayoutAttr = results[0];
  if (!resultLayoutAttr)
    return;

  // Only consider vector to vector broadcasts for now.
  VectorType resultTy = broadcast.getResultVectorType();
  VectorType sourceTy = dyn_cast<VectorType>(broadcast.getSourceType());
  // skip layout propagation for non-vector source operand.
  if (!sourceTy)
    return;

  auto srcShape = sourceTy.getShape();
  auto resShape = resultTy.getShape();

  xegpu::DistributeLayoutAttr srcLayoutAttr =
      xegpu::inferBroadcastSourceLayout(resultLayoutAttr, resShape, srcShape);

  operands[0] = srcLayoutAttr;
}

/// Returns `layout` without an explicit order, so that it walks dims from the
/// innermost.
static xegpu::DistributeLayoutAttr
withDefaultOrder(xegpu::DistributeLayoutAttr layout) {
  if (auto slice = dyn_cast<xegpu::SliceAttr>(layout))
    return xegpu::SliceAttr::get(slice.getContext(),
                                 withDefaultOrder(slice.getParent()),
                                 slice.getDims());
  auto plain = cast<xegpu::LayoutAttr>(layout);
  if (!plain.getOrder())
    return layout;
  return xegpu::LayoutAttr::get(plain.getContext(), plain.getSgLayout(),
                                plain.getSgData(), plain.getInstData(),
                                plain.getLaneLayout(), plain.getLaneData(),
                                /*order=*/nullptr);
}

void LayoutPropagation::visitShapeCastOp(vector::ShapeCastOp shapeCast,
                                         LayoutsMutRef operands,
                                         LayoutsMutRef results) {
  // The layout of the result must be present.
  xegpu::DistributeLayoutAttr resultLayoutAttr = results[0];
  if (!resultLayoutAttr)
    return;
  ArrayRef<int64_t> resShape = shapeCast.getResultVectorType().getShape();
  ArrayRef<int64_t> srcShape = shapeCast.getSourceVectorType().getShape();

  // Derives the result layout for `consumerLayout` and the source layout it
  // implies. Either is null on failure.
  auto deriveLayouts = [&](xegpu::DistributeLayoutAttr consumerLayout)
      -> std::pair<xegpu::DistributeLayoutAttr, xegpu::DistributeLayoutAttr> {
    auto resLayout = xegpu::setupShapeCastResultLayout(
        layoutKind, shapeCast.getSourceVectorType(),
        shapeCast.getResultVectorType(), consumerLayout);
    if (!resLayout)
      return {nullptr, nullptr};
    return {resLayout,
            xegpu::inferShapeCastSourceLayout(resLayout, resShape, srcShape)};
  };
  auto [requiredResLayoutAttr, srcLayoutAttr] = deriveLayouts(resultLayoutAttr);
  // The consumer's order can keep a split group from collapsing onto the
  // source. Retry with the default order, which walks the group from the
  // innermost like the row-major source dim; conflict resolution then
  // converts the result to the consumer's layout.
  if (!srcLayoutAttr) {
    xegpu::DistributeLayoutAttr defaultOrderLayout =
        withDefaultOrder(resultLayoutAttr);
    if (defaultOrderLayout != resultLayoutAttr)
      std::tie(requiredResLayoutAttr, srcLayoutAttr) =
          deriveLayouts(defaultOrderLayout);
  }
  // shape_cast is not an anchor op: another consumer of the source value may
  // still supply a valid layout, so warn and leave the value un-laid-out
  // instead of stopping the propagation.
  if (!srcLayoutAttr) {
    if (!requiredResLayoutAttr)
      // Even with the default order, the consumer layout's data, subgroups or
      // lanes do not tile the collapsed source dim contiguously.
      markWarning(shapeCast, "Failed to infer source layout for shape_cast; "
                             "the result layout required by its consumers "
                             "cannot be collapsed onto the source shape.");
    else
      markWarning(shapeCast, "Failed to infer source layout for shape_cast; "
                             "unsupported shape-cast pattern.");
    return;
  }

  results[0] = requiredResLayoutAttr;
  operands[0] = srcLayoutAttr;
}

/// Set the layouts for DPAS A, B, and C operands.
void LayoutPropagation::visitDpasOp(xegpu::DpasOp dpas, LayoutsMutRef operands,
                                    LayoutsRef results,
                                    AnchorLayouts &anchorLayouts) {
  xegpu::DistributeLayoutAttr dpasALayout;
  xegpu::DistributeLayoutAttr dpasBLayout;
  xegpu::DistributeLayoutAttr dpasCDLayout;

  const auto *uArch = xegpu::uArch::getUArch(getChipStr(dpas).value_or(""));
  if (!uArch)
    return;
  VectorType aTy = dpas.getLhsType();
  VectorType bTy = dpas.getRhsType();
  VectorType cdTy = dpas.getResultType();

  xegpu::DistributeLayoutAttr anchorLayoutCD = dpas.getLayoutCdAttr();
  if (hasParamsOfLayoutKind(anchorLayoutCD)) {
    xegpu::DistributeLayoutAttr anchorLayoutA = dpas.getLayoutAAttr();
    xegpu::DistributeLayoutAttr anchorLayoutB = dpas.getLayoutBAttr();
    assert(hasParamsOfLayoutKind(anchorLayoutA) &&
           "Expected anchor layout for DPAS A operand.");
    assert(hasParamsOfLayoutKind(anchorLayoutB) &&
           "Expected anchor layout for DPAS B operand.");
    dpasALayout = anchorLayoutA;
    dpasBLayout = anchorLayoutB;
    dpasCDLayout = anchorLayoutCD;
    if (layoutKind == xegpu::LayoutKind::InstData) {
      auto completed = xegpu::completeDpasLaneLayoutFromInstData(
          anchorLayoutA, anchorLayoutB, anchorLayoutCD, aTy, bTy, cdTy, uArch);
      if (!completed) {
        markFailure(
            dpas,
            "Failed to identify lane layouts for the specified inst_data.");
        return;
      }
      auto [completedA, completedB, completedCD] = *completed;
      anchorLayouts.emplace_back(dpas.getLayoutAAttrName(), completedA);
      anchorLayouts.emplace_back(dpas.getLayoutBAttrName(), completedB);
      anchorLayouts.emplace_back(dpas.getLayoutCdAttrName(), completedCD);
      dpasALayout = completedA;
      dpasBLayout = completedB;
      dpasCDLayout = completedCD;
    }
  } else {
    xegpu::DistributeLayoutAttr requiredCDLayoutAttr, requiredALayout,
        requiredBLayout;

    xegpu::DistributeLayoutAttr consumerLayoutAttr = results[0];
    if (!consumerLayoutAttr)
      return;

    auto numSgOrErr =
        getNumSgOrFail(dpas, uArch->getSubgroupSize(), consumerLayoutAttr);
    if (failed(numSgOrErr))
      return;

    auto layouts =
        xegpu::setupDpasLayout(layoutKind, aTy, bTy, cdTy, consumerLayoutAttr,
                               numSgOrErr.value_or(0), uArch);
    if (!layouts.has_value()) {
      markFailure(dpas,
                  "Failed to determine required layouts for DPAS operands.");
      return;
    }

    std::tie(requiredALayout, requiredBLayout, requiredCDLayoutAttr) = *layouts;

    anchorLayouts.emplace_back(dpas.getLayoutAAttrName(), requiredALayout);
    anchorLayouts.emplace_back(dpas.getLayoutBAttrName(), requiredBLayout);
    anchorLayouts.emplace_back(dpas.getLayoutCdAttrName(),
                               requiredCDLayoutAttr);
    dpasALayout = requiredALayout;
    dpasBLayout = requiredBLayout;
    dpasCDLayout = requiredCDLayoutAttr;
  }
  operands[0] = dpasALayout;
  operands[1] = dpasBLayout;
  if (operands.size() > 2)
    operands[2] = dpasCDLayout;
}

/// Propagate layout for DpasMxOp operands using the layout attributes.
/// DpasMxOp has operands: a, b, acc (optional), scale_a (optional), scale_b
/// (optional)
void LayoutPropagation::visitDpasMxOp(xegpu::DpasMxOp dpasMx,
                                      LayoutsMutRef operands,
                                      LayoutsRef results,
                                      AnchorLayouts &anchorLayouts) {

  // Initialize layout variables
  xegpu::DistributeLayoutAttr dpasMxALayout, dpasMxBLayout, dpasMxCDLayout;
  xegpu::DistributeLayoutAttr dpasMxAScaleLayout, dpasMxBScaleLayout;

  // Get existing layout attributes from the operation
  xegpu::DistributeLayoutAttr anchorLayoutA = dpasMx.getLayoutAAttr();
  xegpu::DistributeLayoutAttr anchorLayoutB = dpasMx.getLayoutBAttr();
  xegpu::DistributeLayoutAttr anchorLayoutCD = dpasMx.getLayoutCdAttr();

  const auto *uArch = xegpu::uArch::getUArch(getChipStr(dpasMx).value_or(""));
  if (!uArch)
    return;

  VectorType aTy = dpasMx.getAType();
  VectorType bTy = dpasMx.getBType();
  VectorType cdTy = dpasMx.getResultType();

  // Get scale types if present
  VectorType aScaleTy;
  VectorType bScaleTy;
  Value scaleA = dpasMx.getScaleA();
  Value scaleB = dpasMx.getScaleB();
  if (scaleA)
    aScaleTy = dyn_cast<VectorType>(scaleA.getType());
  if (scaleB)
    bScaleTy = dyn_cast<VectorType>(scaleB.getType());

  // Check if all layouts are already set
  if (anchorLayoutA && anchorLayoutB && anchorLayoutCD &&
      hasParamsOfLayoutKind(anchorLayoutA) &&
      hasParamsOfLayoutKind(anchorLayoutB) &&
      hasParamsOfLayoutKind(anchorLayoutCD)) {
    dpasMxALayout = anchorLayoutA;
    dpasMxBLayout = anchorLayoutB;
    dpasMxCDLayout = anchorLayoutCD;

    // Get scale layouts if available
    xegpu::DistributeLayoutAttr anchorLayoutAScale =
        dpasMx.getLayoutAScaleAttr();
    xegpu::DistributeLayoutAttr anchorLayoutBScale =
        dpasMx.getLayoutBScaleAttr();
    if (anchorLayoutAScale)
      dpasMxAScaleLayout = anchorLayoutAScale;
    if (anchorLayoutBScale)
      dpasMxBScaleLayout = anchorLayoutBScale;

    if (layoutKind == xegpu::LayoutKind::InstData) {
      auto completed = xegpu::completeDpasMxLaneLayoutFromInstData(
          anchorLayoutA, anchorLayoutB, anchorLayoutCD, aTy, bTy, cdTy,
          aScaleTy, bScaleTy, uArch);
      if (!completed) {
        markFailure(
            dpasMx,
            "Failed to identify lane layouts for the specified inst_data.");
        return;
      }
      auto [completedA, completedB, completedCD, completedAScale,
            completedBScale] = *completed;
      anchorLayouts.emplace_back(dpasMx.getLayoutAAttrName(), completedA);
      anchorLayouts.emplace_back(dpasMx.getLayoutBAttrName(), completedB);
      anchorLayouts.emplace_back(dpasMx.getLayoutCdAttrName(), completedCD);
      dpasMxALayout = completedA;
      dpasMxBLayout = completedB;
      dpasMxCDLayout = completedCD;
      if (completedAScale) {
        anchorLayouts.emplace_back(dpasMx.getLayoutAScaleAttrName(),
                                   completedAScale);
        dpasMxAScaleLayout = completedAScale;
      }
      if (completedBScale) {
        anchorLayouts.emplace_back(dpasMx.getLayoutBScaleAttrName(),
                                   completedBScale);
        dpasMxBScaleLayout = completedBScale;
      }
    }
  } else {
    xegpu::DistributeLayoutAttr requiredCDLayoutAttr, requiredALayout,
        requiredBLayout, requiredAScaleLayout, requiredBScaleLayout;

    xegpu::DistributeLayoutAttr consumerLayoutAttr = results[0];
    if (!consumerLayoutAttr)
      return;

    auto numSgOrErr =
        getNumSgOrFail(dpasMx, uArch->getSubgroupSize(), consumerLayoutAttr);
    if (failed(numSgOrErr))
      return;

    auto layouts = xegpu::setupDpasMxLayout(
        layoutKind, aTy, bTy, cdTy, aScaleTy, bScaleTy, consumerLayoutAttr,
        numSgOrErr.value_or(0), uArch);
    if (!layouts.has_value()) {
      markFailure(dpasMx,
                  "Failed to determine required layouts for DPAS_MX operands.");
      return;
    }

    std::tie(requiredALayout, requiredBLayout, requiredCDLayoutAttr,
             requiredAScaleLayout, requiredBScaleLayout) = *layouts;

    anchorLayouts.emplace_back(dpasMx.getLayoutAAttrName(), requiredALayout);
    anchorLayouts.emplace_back(dpasMx.getLayoutBAttrName(), requiredBLayout);
    anchorLayouts.emplace_back(dpasMx.getLayoutCdAttrName(),
                               requiredCDLayoutAttr);
    if (requiredAScaleLayout)
      anchorLayouts.emplace_back(dpasMx.getLayoutAScaleAttrName(),
                                 requiredAScaleLayout);
    if (requiredBScaleLayout)
      anchorLayouts.emplace_back(dpasMx.getLayoutBScaleAttrName(),
                                 requiredBScaleLayout);

    dpasMxALayout = requiredALayout;
    dpasMxBLayout = requiredBLayout;
    dpasMxCDLayout = requiredCDLayoutAttr;
    if (requiredAScaleLayout)
      dpasMxAScaleLayout = requiredAScaleLayout;
    if (requiredBScaleLayout)
      dpasMxBScaleLayout = requiredBScaleLayout;
  }

  // Propagate layouts to operands. Because acc, scale_a, scale_b are all
  // optional (AttrSizedOperandSegments), the index of each present operand in
  // `operands` depends on which optionals are actually supplied. Use the
  // op's accessors to determine the correct positional index.
  operands[0] = dpasMxALayout;
  operands[1] = dpasMxBLayout;
  unsigned idx = 2;
  if (dpasMx.getAcc()) {
    operands[idx] = dpasMxCDLayout;
    ++idx;
  }
  if (dpasMx.getScaleA()) {
    if (dpasMxAScaleLayout)
      operands[idx] = dpasMxAScaleLayout;
    ++idx;
  }
  if (dpasMx.getScaleB()) {
    if (dpasMxBScaleLayout)
      operands[idx] = dpasMxBScaleLayout;
    ++idx;
  }
}

/// Set the layout for the value and tensor descriptor operands in StoreNdOp.
void LayoutPropagation::visitStoreNdOp(xegpu::StoreNdOp store,
                                       LayoutsMutRef operands,
                                       LayoutsRef results,
                                       AnchorLayouts &anchorLayouts) {
  xegpu::DistributeLayoutAttr storeLayout;
  const auto *uArch = xegpu::uArch::getUArch(getChipStr(store).value_or(""));
  if (!uArch)
    return;
  xegpu::DistributeLayoutAttr anchorLayout = store.getLayoutAttr();
  if (hasParamsOfLayoutKind(anchorLayout)) {
    storeLayout = anchorLayout;
    if (layoutKind == xegpu::LayoutKind::InstData) {

      const auto *uArchInstruction =
          dyn_cast<xegpu::uArch::Subgroup2DBlockStoreInstruction>(
              uArch->getInstruction(
                  xegpu::uArch::InstructionKind::Subgroup2DBlockStore));
      if (!uArchInstruction)
        return;
      auto completed = xegpu::completeBlockStoreLaneLayoutFromInstData(
          anchorLayout, store.getValueType().getElementType(), uArchInstruction,
          uArch->getSubgroupSize());
      if (!completed) {
        markFailure(
            store,
            "Failed to identify lane layouts for the specified inst_data.");
        return;
      }
      anchorLayouts.emplace_back(store.getLayoutAttrName(), *completed);
      storeLayout = *completed;
    }
  } else {
    auto numSgOrErr = getNumSgOrFail(store, uArch->getSubgroupSize(), nullptr);
    if (failed(numSgOrErr))
      return;

    auto layoutAttr = xegpu::setupStoreNdAnchorLayout(
        layoutKind, store.getValueType(), numSgOrErr.value_or(0), uArch);
    if (!layoutAttr) {
      markFailure(store, "Failed to determine required layout for store_nd.");
      return;
    }
    storeLayout = layoutAttr;
    anchorLayouts.emplace_back(store.getLayoutAttrName(), layoutAttr);
  }
  // Propagate the layout to the value operand.
  // Both operands should have the same layout
  for (xegpu::DistributeLayoutAttr &operand : operands)
    operand = storeLayout;
}

/// Propagate the layout of the value to the tensor descriptor operand in
/// LoadNdOp.
void LayoutPropagation::visitLoadNdOp(xegpu::LoadNdOp load,
                                      LayoutsMutRef operands,
                                      LayoutsRef results,
                                      AnchorLayouts &anchorLayouts) {
  xegpu::DistributeLayoutAttr loadLayout;

  const auto *uArch = xegpu::uArch::getUArch(getChipStr(load).value_or(""));
  if (!uArch)
    return;
  xegpu::DistributeLayoutAttr consumerLayoutAttr = results[0];
  xegpu::DistributeLayoutAttr anchorLayout = load.getLayoutAttr();
  if (hasParamsOfLayoutKind(anchorLayout)) {
    loadLayout = anchorLayout;
    if (layoutKind == xegpu::LayoutKind::InstData && consumerLayoutAttr &&
        !consumerLayoutAttr.getEffectiveLaneLayoutAsInt().empty()) {
      const auto *uArchInstruction =
          dyn_cast<xegpu::uArch::Subgroup2DBlockLoadInstruction>(
              uArch->getInstruction(
                  xegpu::uArch::InstructionKind::Subgroup2DBlockLoad));
      if (!uArchInstruction)
        return;
      auto completed = xegpu::completeBlockLoadLaneLayoutFromInstData(
          anchorLayout, consumerLayoutAttr, load.getType().getElementType(),
          uArchInstruction, uArch->getSubgroupSize());
      if (!completed) {
        markWarning(
            load,
            "Failed to identify lane layouts for the specified inst_data.");
        return;
      }
      anchorLayouts.emplace_back(load.getLayoutAttrName(), *completed);
      loadLayout = *completed;
    }
  } else {
    auto numSgOrErr =
        getNumSgOrFail(load, uArch->getSubgroupSize(), consumerLayoutAttr);
    if (failed(numSgOrErr))
      return;
    auto layoutAttr = xegpu::setupLoadNdAnchorLayout(
        layoutKind, load.getType(), consumerLayoutAttr, numSgOrErr.value_or(0),
        uArch);
    if (!layoutAttr) {
      markWarning(load, "Failed to determine required layout for load_nd.");
      return;
    }
    loadLayout = layoutAttr;
    anchorLayouts.emplace_back(load.getLayoutAttrName(), layoutAttr);
  }
  // Propagate the new layout to the tensor descriptor operand.
  operands[0] = loadLayout;
}

/// Propagate the layout of the value to the tensor descriptor operand in
/// ConvertLayoutOp.
void LayoutPropagation::visitConvertLayoutOp(xegpu::ConvertLayoutOp convert,
                                             LayoutsMutRef operands,
                                             LayoutsMutRef results) {

  // TODO: fix if one of the layouts is a slice layout
  auto targetLayoutAttr =
      dyn_cast<xegpu::LayoutAttr>(convert.getTargetLayoutAttr());
  // input_layout is optional, so it may be null.
  auto inputLayoutAttr =
      dyn_cast_if_present<xegpu::LayoutAttr>(convert.getInputLayoutAttr());

  // The result's propagated layout is authoritative for the converted value.
  // Fill the lane_layout / lane_data / order parameters the target_layout is
  // missing from it (sg_layout / sg_data / inst_data are left as-is), so the
  // target stays consistent with what is actually propagated downstream.
  auto resultLayoutAttr = dyn_cast_if_present<xegpu::LayoutAttr>(results[0]);
  if (resultLayoutAttr && targetLayoutAttr) {
    if (layoutKind == xegpu::LayoutKind::InstData &&
        !targetLayoutAttr.getLaneLayout()) {
      targetLayoutAttr = xegpu::LayoutAttr::get(
          convert.getContext(), targetLayoutAttr.getSgLayout(),
          targetLayoutAttr.getSgData(), targetLayoutAttr.getInstData(),
          resultLayoutAttr.getLaneLayout(), resultLayoutAttr.getLaneData(),
          resultLayoutAttr.getOrder());
      convert.setTargetLayoutAttr(targetLayoutAttr);
    }
  }

  // Fill only the lane_layout / lane_data / order parameters the input_layout
  // is missing from the target_layout (sg_layout / sg_data / inst_data are left
  // as-is), so the producer side receives a fully-populated lane layout.
  if (inputLayoutAttr && targetLayoutAttr) {
    if (layoutKind == xegpu::LayoutKind::InstData &&
        !inputLayoutAttr.getLaneLayout()) {
      auto merged = xegpu::LayoutAttr::get(
          convert.getContext(), inputLayoutAttr.getSgLayout(),
          inputLayoutAttr.getSgData(), inputLayoutAttr.getInstData(),
          targetLayoutAttr.getLaneLayout(), targetLayoutAttr.getLaneData(),
          targetLayoutAttr.getOrder());
      convert.setInputLayoutAttr(merged);
    }
  }

  // Propagate the effective input layout to the source operand.
  operands[0] = convert.getEffectiveInputLayout();
}

/// For vector::TransposeOp, the layout of the result is transposed and
/// propagated to the operand.
void LayoutPropagation::visitTransposeOp(vector::TransposeOp transpose,
                                         LayoutsMutRef operands,
                                         LayoutsMutRef results) {
  // Need the layout of transpose result to propagate to the operands.
  xegpu::DistributeLayoutAttr consumerLayoutAttr = results[0];
  if (!consumerLayoutAttr)
    return;
  auto srcLayoutAttr = xegpu::inferTransposeSourceLayout(
      consumerLayoutAttr, transpose.getPermutation());

  // Propagate the new layout to the vector operand.
  operands[0] = srcLayoutAttr;
}

/// For vector::BitCastOp, the lane_data of the source layout is changed based
/// on the bit width of the source and result types.
void LayoutPropagation::visitVectorBitcastOp(vector::BitCastOp bitcast,
                                             LayoutsMutRef operands,
                                             LayoutsMutRef results) {
  // Need the layout of bitcast result to propagate to the operands.
  xegpu::DistributeLayoutAttr consumerLayoutAttr = results[0];
  if (!consumerLayoutAttr)
    return;

  auto srcVecType = bitcast.getSourceVectorType();
  auto resVecType = bitcast.getResultVectorType();
  const auto *uArch =
      xegpu::uArch::getUArch(xegpu::getChipStr(bitcast).value_or(""));
  if (!uArch)
    return;
  auto requiredResLayoutAttr = setupBitCastResultLayout(
      layoutKind, srcVecType, resVecType, consumerLayoutAttr, uArch);

  results[0] = requiredResLayoutAttr;

  int inElemTyBitWidth = srcVecType.getElementType().getIntOrFloatBitWidth();
  int outElemTyBitWidth = resVecType.getElementType().getIntOrFloatBitWidth();

  // derive the source layout from the dominant layout and reduction dims
  auto srcLayoutAttr = xegpu::inferBitCastSourceLayout(
      requiredResLayoutAttr, outElemTyBitWidth, inElemTyBitWidth);

  operands[0] = srcLayoutAttr;
}

/// For vector::InterleaveOp, the result has double the innermost dimension
/// size compared to each source operand. The layout is propagated from result
/// to sources, adjusting for the 2x size increase.
void LayoutPropagation::visitVectorInterleaveOp(vector::InterleaveOp interleave,
                                                LayoutsMutRef operands,
                                                LayoutsMutRef results) {
  // Need the layout of interleave result to propagate to the operands.
  xegpu::DistributeLayoutAttr consumerLayoutAttr = results[0];
  if (!consumerLayoutAttr)
    return;

  auto srcVecType = interleave.getSourceVectorType();
  auto resVecType = interleave.getResultVectorType();
  const auto *uArch =
      xegpu::uArch::getUArch(xegpu::getChipStr(interleave).value_or(""));
  if (!uArch)
    return;

  // Setup the result layout to ensure the source layout can be safely derived
  auto requiredResLayoutAttr = setupInterleaveResultLayout(
      layoutKind, srcVecType, resVecType, consumerLayoutAttr, uArch);

  results[0] = requiredResLayoutAttr;

  // Derive the source layout from the result layout (halve the innermost dim)
  auto srcLayoutAttr =
      xegpu::inferInterleaveSourceLayout(requiredResLayoutAttr);

  // Both operands (lhs and rhs) get the same source layout
  operands[0] = srcLayoutAttr;
  operands[1] = srcLayoutAttr;
}

/// For vector::DeinterleaveOp, the source has double the innermost dimension
/// size compared to each result. The layout is propagated from results to
/// source, adjusting for the 2x size decrease in results.
void LayoutPropagation::visitVectorDeinterleaveOp(
    vector::DeinterleaveOp deinterleave, LayoutsMutRef operands,
    LayoutsMutRef results) {
  // Need the layout of deinterleave results to propagate to the operand.
  // Use the first result's layout (both results should have the same layout)
  xegpu::DistributeLayoutAttr consumerLayoutAttr = results[0];
  if (!consumerLayoutAttr)
    return;

  // Derive the source layout from the result layout (double the innermost
  // dim) No setup function needed - just infer directly
  auto srcLayoutAttr = xegpu::inferDeinterleaveSourceLayout(consumerLayoutAttr);

  operands[0] = srcLayoutAttr;
}

void LayoutPropagation::visitInsertStridedSliceOp(
    vector::InsertStridedSliceOp insertStridedSlice, LayoutsMutRef operands,
    LayoutsMutRef results) {
  // The layout of the result must be present.
  xegpu::DistributeLayoutAttr consumerLayoutAttr = results[0];
  if (!consumerLayoutAttr)
    return;

  auto srcVecType = insertStridedSlice.getSourceVectorType();
  auto resVecType = insertStridedSlice.getDestVectorType();
  const auto *uArch = xegpu::uArch::getUArch(
      xegpu::getChipStr(insertStridedSlice).value_or(""));
  if (!uArch)
    return;

  auto requiredResLayoutAttr = xegpu::setupInsertStridedSliceResultLayout(
      layoutKind, srcVecType, resVecType, consumerLayoutAttr, uArch);
  results[0] = requiredResLayoutAttr;

  auto srcLayoutAttr = xegpu::inferInsertStridedSliceSourceLayout(
      requiredResLayoutAttr, resVecType.getShape(), srcVecType.getShape());
  operands[0] = srcLayoutAttr;
  operands[1] = requiredResLayoutAttr;
}

/// Propagate the layout of the result to the tensor descriptor, mask and
/// offset operands in LoadGatherOp.
void LayoutPropagation::visitLoadGatherOp(xegpu::LoadGatherOp load,
                                          LayoutsMutRef operands,
                                          LayoutsRef results,
                                          AnchorLayouts &anchorLayouts) {
  xegpu::DistributeLayoutAttr requiredAnchorLayoutAttr;
  xegpu::DistributeLayoutAttr anchorLayoutAttr = load.getLayoutAttr();
  const auto *uArch = xegpu::uArch::getUArch(getChipStr(load).value_or(""));
  if (!uArch)
    return;
  VectorType resVecTy = load.getValueType();
  // Use `contiguity` only when every mask bit is known to be equal.
  // Lowering gates the lane's whole access with its first mask bit.
  // A chosen chunk must divide `contiguity`, the length of each run.
  // Missing contiguity or unknown mask uniformity limits the chunk to 1.
  int contigChunkSize = xegpu::isUniformMask(load.getMask())
                            ? load.getContiguity().value_or(1)
                            : 1;

  xegpu::DistributeLayoutAttr consumerLayoutAttr = results[0];
  if (hasParamsOfLayoutKind(anchorLayoutAttr)) {
    requiredAnchorLayoutAttr = anchorLayoutAttr;
    if (layoutKind == xegpu::LayoutKind::InstData && consumerLayoutAttr &&
        !consumerLayoutAttr.getEffectiveLaneLayoutAsInt().empty()) {
      const auto uArchInstruction =
          dyn_cast<xegpu::uArch::LoadGatherInstruction>(
              uArch->getInstruction(xegpu::uArch::InstructionKind::LoadGather));
      if (!uArchInstruction)
        return;
      auto completed = xegpu::completeScatterLoadLaneLayoutFromInstData(
          anchorLayoutAttr, consumerLayoutAttr, resVecTy.getElementType(),
          uArchInstruction, uArch->getSubgroupSize(), contigChunkSize);
      if (!completed) {
        markFailure(
            load,
            "Failed to identify lane layouts for the specified inst_data.");
        return;
      }
      requiredAnchorLayoutAttr = *completed;
      anchorLayouts.emplace_back(load.getLayoutAttrName(),
                                 requiredAnchorLayoutAttr);
    }
  } else if (!resVecTy) {
    markWarning(load, "Not propagating, non-vector payload supplied.");
    return;
  } else {
    auto numSgOrErr =
        getNumSgOrFail(load, uArch->getSubgroupSize(), consumerLayoutAttr);
    if (failed(numSgOrErr))
      return;
    requiredAnchorLayoutAttr = xegpu::setupLoadGatherAnchorLayout(
        layoutKind, resVecTy, contigChunkSize, consumerLayoutAttr,
        numSgOrErr.value_or(0), uArch);
    if (!requiredAnchorLayoutAttr) {
      markWarning(load, "Failed to determine required layout for load_gather.");
      return;
    }
    anchorLayouts.emplace_back(load.getLayoutAttrName(),
                               requiredAnchorLayoutAttr);
  }

  // Propagate the new layout to the tensor descriptor operand.
  if (isa<xegpu::TensorDescType>(load.getSourceType()))
    operands[0] = requiredAnchorLayoutAttr;
  // The offset and mask operands share the value's anchor layout.
  operands[1] = requiredAnchorLayoutAttr;
  operands[2] = requiredAnchorLayoutAttr;
}

/// Returns the contiguous run length for a load_matrix or store_matrix tile.
/// For length C, runs start at tile positions 0, C, 2*C, ...
/// Derive the length from the mem_desc layout and innermost access offset.
/// Let W be the tile width and B the innermost block width.
/// With unit innermost stride, the following rules determine the run length:
///   - Without blocking, return W: each tile row forms one run.
///   - With blocking, require a non-negative constant innermost access offset.
///     Return W if the entire row fits inside one memory block.
///     Otherwise, return gcd(W, B, offset) to avoid crossing block edges.
///   - For a negative or unknown blocked offset, return 1 instead.
///     Blocked addressing divides by B and rounds the result toward zero.
///     Negative offsets therefore need not have block edges at multiples of B.
/// Return 1 for non-unit innermost stride, scalar payloads, or scalable
/// vectors.
/// Also return 1 when W exceeds the innermost mem_desc dimension size.
/// Stride and block lists must match the rank; blocks must be positive.
/// Return 1 for descriptors that fail any of those shape checks.
/// subgroup_block_io also requires 1: each lane receives every subgroup-size-th
/// element, rather than a run of adjacent elements in memory.
template <typename OpTy>
static int64_t getMatrixContiguity(OpTy op) {
  if (op.getSubgroupBlockIoAttr())
    return 1;
  // Reject scalable vectors: getDataShape reports only their minimum element
  // counts, not the full shape of the accessed tile.
  Type payloadTy;
  if constexpr (std::is_same_v<OpTy, xegpu::LoadMatrixOp>)
    payloadTy = op.getRes().getType();
  else
    payloadTy = op.getData().getType();
  if (auto vecTy = dyn_cast<VectorType>(payloadTy);
      !vecTy || vecTy.isScalable())
    return 1;
  ArrayRef<int64_t> dataShape = op.getDataShape();
  SmallVector<OpFoldResult> offsets = op.getMixedOffsets();
  if (dataShape.empty() || offsets.empty())
    return 1;
  xegpu::MemDescType mdescTy = op.getMemDesc().getType();
  unsigned rank = mdescTy.getRank();
  unsigned memInner = rank - 1;
  int64_t inner = dataShape.back();
  if (inner > mdescTy.getShape()[memInner])
    return 1;
  // The type verifier does not enforce these stride and block requirements.
  // Use one element per run when the descriptor fails these checks.
  ArrayAttr strideAttr = mdescTy.getStrideAttr();
  SmallVector<int64_t> blockShape = mdescTy.getBlockShape();
  if (strideAttr.size() != rank || blockShape.size() != rank ||
      llvm::any_of(blockShape, [](int64_t size) { return size <= 0; }))
    return 1;
  if (cast<IntegerAttr>(strideAttr[memInner]).getInt() != 1)
    return 1;
  if (llvm::equal(blockShape, mdescTy.getShape()))
    return inner;

  int64_t blockInner = blockShape[memInner];
  std::optional<int64_t> origin = getConstantIntValue(offsets.back());
  if (!origin || *origin < 0)
    return 1;
  // Subtract the width instead of adding it to avoid integer overflow.
  if (inner <= blockInner && *origin % blockInner <= blockInner - inner)
    return inner;
  // Reducing the offset modulo g leaves the greatest common divisor unchanged.
  int64_t g = std::gcd(inner, blockInner);
  return std::gcd(g, *origin % g);
}

/// Returns whether `op` preserves its vector operands' innermost lane_data.
/// Elementwise ops preserve it, as do reductions that keep the innermost
/// dimension. A shape_cast or broadcast qualifies when both vectors have the
/// same innermost size.
static bool keepsInnerLaneData(Operation *op) {
  if (OpTrait::hasElementwiseMappableTraits(op))
    return true;
  if (auto reduction = dyn_cast<vector::MultiDimReductionOp>(op))
    return isa<VectorType>(reduction.getType()) &&
           !reduction.isReducedDim(reduction.getSourceVectorType().getRank() -
                                   1);
  if (!isa<vector::ShapeCastOp, vector::BroadcastOp>(op))
    return false;
  auto srcTy = dyn_cast<VectorType>(op->getOperand(0).getType());
  auto resTy = cast<VectorType>(op->getResult(0).getType());
  return srcTy && srcTy.getRank() > 0 && resTy.getRank() > 0 &&
         srcTy.getShape().back() == resTy.getShape().back();
}

/// Returns the innermost lane_data from `op`'s anchor layout, or 0 if absent.
static int64_t getAnchorInnerLaneData(Operation *op) {
  auto anchorOp = dyn_cast<xegpu::AnchorLayoutInterface>(op);
  xegpu::DistributeLayoutAttr anchor =
      anchorOp ? anchorOp.getAnchorLayout() : nullptr;
  SmallVector<int64_t> laneData =
      anchor ? anchor.getEffectiveLaneDataAsInt() : SmallVector<int64_t>{};
  return laneData.empty() ? 0 : laneData.back();
}

/// Collects chunk constraints before the backward scan reaches a store's
/// producers. Follow values in both directions through ops accepted by
/// keepsInnerLaneData. Also follow bitcasts, scaling counts by the element
/// widths. Record every count in elements of the original stored `value`.
/// Matching counts avoids some unsupported moves of elements between lanes.
/// It does not prove that every required layout conversion can lower.
///
/// Constraints from the op that defines each value are handled as follows:
///   - Constants add no constraint and stop the walk at that value.
///     Each use can have its own copy with a different layout.
///   - Broadcasts that change the innermost size add no constraint.
///     Do not follow their source, whose chunk need not match.
///   - load_nd adds a fixed chunk from its anchor's innermost lane_data.
///     Without that entry, packed or transposed loads fix the chunk at 1.
///     Otherwise, divide the instruction's packed-format bit width by the
///     element bit width. Round up and use at least 1.
///     Use 1 if the 2D block-load instruction is unavailable.
///   - Gather and matrix loads with anchor lane_data add a fixed chunk.
///     Otherwise, their run length limits the chunks that stores may choose.
///     Gathers use contiguity, or 1 if absent or mask uniformity is unknown.
///     Matrix loads use the run length returned by getMatrixContiguity.
///   - convert_layout fixes the chunk when its target specifies lane_data.
///     With only input lane_data, add nothing: users determine the result.
///     With neither input nor target lane_data, follow the source instead.
///   - Bitcasts add no constraint themselves; follow their source with scaled
///     element counts.
///   - Other definitions and block arguments limit the chunk to 1.
///
/// Constraints from each user of the value are handled as follows:
///   - Scatter and matrix stores with anchor lane_data add a fixed chunk.
///     At the inst_data level, complete anchors that specify only inst_data.
///     Use their completed chunk as fixed, or limit to 1 on failure.
///     Other stores contribute their own run length, using the load rules.
///   - convert_layout fixes the chunk from its input lane_data when present.
///     Otherwise use its target lane_data, or follow the result if absent.
///   - Bitcasts add no constraint themselves; follow their result with scaled
///     element counts.
///   - Ops accepted by keepsInnerLaneData connect their operands and results
///     without adding constraints of their own.
///   - All other users limit the chunk to one element per lane.
///
/// Read convert_layout attributes saved before the scan, not partially filled
/// layouts. Complete inst_data-only store anchors just as their own visitors
/// do.
/// These rules keep the collected constraints independent of store visit order.
SharedLaneData
LayoutPropagation::getSharedLaneData(Value value,
                                     const xegpu::uArch::uArch *uArch) const {
  SharedLaneData shared;
  // Count shared-value elements per stored-value element along the innermost
  // dimension. Only bitcasts change this ratio between the two element counts.
  struct Scale {
    int64_t num = 1, den = 1;
  };
  SmallVector<Value> worklist{value};
  llvm::SmallDenseMap<Value, Scale, 16> scales;
  scales[value] = Scale();
  auto join = [&](Value v, Scale scale) {
    if (!isa<VectorType>(v.getType()))
      return;
    int64_t g = std::gcd(scale.num, scale.den);
    scale.num /= g;
    scale.den /= g;
    if (scales.try_emplace(v, scale).second)
      worklist.push_back(v);
  };
  // Express `count` in stored-value elements using the current bitcast scale.
  // Return std::nullopt when the result is not a whole element count.
  auto toValueElements = [](int64_t count,
                            Scale scale) -> std::optional<int64_t> {
    int64_t scaled = count * scale.den;
    if (scaled % scale.num != 0)
      return std::nullopt;
    return scaled / scale.num;
  };
  auto bitWidth = [](Value v) {
    return getElementTypeOrSelf(v.getType()).getIntOrFloatBitWidth();
  };
  while (!worklist.empty()) {
    Value current = worklist.pop_back_val();
    Scale scale = scales.lookup(current);
    // A fractional limit allows only one element of the stored value.
    // Skip fractional fixed counts: no whole-element chunk can match them.
    // Such counts therefore do not constrain the store's own chunk choice.
    auto addLimit = [&](int64_t count) {
      shared.addLimit(toValueElements(count, scale).value_or(1));
    };
    auto addFixed = [&](int64_t count) {
      if (std::optional<int64_t> elements = toValueElements(count, scale))
        shared.addFixed(*elements);
    };
    // Read the innermost lane_data entry, using 0 when none is present.
    auto innerLaneData = [](xegpu::DistributeLayoutAttr layout) -> int64_t {
      SmallVector<int64_t> laneData =
          layout ? layout.getEffectiveLaneDataAsInt() : SmallVector<int64_t>{};
      return laneData.empty() ? 0 : laneData.back();
    };
    // Read both chunks from the convert_layout attributes saved before the
    // scan.
    auto convertLaneData = [&](xegpu::ConvertLayoutOp convert) {
      auto [input, target] = originalConvertLayouts.lookup(convert);
      return std::make_pair(innerLaneData(input), innerLaneData(target));
    };

    Operation *def = current.getDefiningOp();
    if (isa_and_present<arith::ConstantOp>(def))
      continue;
    if (auto load = dyn_cast_if_present<xegpu::LoadNdOp>(def)) {
      int64_t laneData = getAnchorInnerLaneData(def);
      // Native packing fixes the chunk before the load receives a layout.
      if (!laneData && !load.getPacked() && !load.getTranspose()) {
        const auto *uArchInstruction =
            dyn_cast_if_present<xegpu::uArch::Subgroup2DBlockLoadInstruction>(
                uArch->getInstruction(
                    xegpu::uArch::InstructionKind::Subgroup2DBlockLoad));
        if (uArchInstruction)
          laneData = std::max<int64_t>(
              1, llvm::divideCeil(uArchInstruction->getPackedFormatBitSize(),
                                  bitWidth(current)));
      }
      addFixed(laneData ? laneData : 1);
    } else if (isa_and_present<xegpu::LoadGatherOp, xegpu::LoadMatrixOp>(def)) {
      if (int64_t laneData = getAnchorInnerLaneData(def))
        addFixed(laneData);
      else if (auto gather = dyn_cast<xegpu::LoadGatherOp>(def))
        addLimit(xegpu::isUniformMask(gather.getMask())
                     ? gather.getContiguity().value_or(1)
                     : 1);
      else
        addLimit(getMatrixContiguity(cast<xegpu::LoadMatrixOp>(def)));
    } else if (auto convert =
                   dyn_cast_if_present<xegpu::ConvertLayoutOp>(def)) {
      auto [input, target] = convertLaneData(convert);
      if (target)
        addFixed(target);
      else if (!input)
        join(convert.getSource(), scale);
    } else if (auto bitcast = dyn_cast_if_present<vector::BitCastOp>(def)) {
      // Preserve the bit count per lane when following the bitcast source.
      // Multiply result element counts by result width, then divide by source
      // width.
      join(bitcast.getSource(), {scale.num * bitWidth(current),
                                 scale.den * bitWidth(bitcast.getSource())});
    } else if (def && keepsInnerLaneData(def)) {
      for (Value operand : def->getOperands())
        join(operand, scale);
    } else if (!isa_and_present<vector::BroadcastOp>(def)) {
      addLimit(1);
    }

    for (OpOperand &use : current.getUses()) {
      Operation *user = use.getOwner();
      if (keepsInnerLaneData(user)) {
        for (Value result : user->getResults())
          join(result, scale);
        continue;
      }
      if (auto bitcast = dyn_cast<vector::BitCastOp>(user)) {
        join(bitcast.getResult(), {scale.num * bitWidth(current),
                                   scale.den * bitWidth(bitcast.getResult())});
        continue;
      }
      if (auto convert = dyn_cast<xegpu::ConvertLayoutOp>(user)) {
        auto [input, target] = convertLaneData(convert);
        if (input || target)
          addFixed(input ? input : target);
        else
          join(convert.getResult(), scale);
        continue;
      }
      std::optional<int64_t> storeLimit;
      if (auto store = dyn_cast<xegpu::StoreScatterOp>(user);
          store && &use == &store.getValueMutable())
        storeLimit = xegpu::isUniformMask(store.getMask())
                         ? store.getContiguity().value_or(1)
                         : 1;
      else if (auto store = dyn_cast<xegpu::StoreMatrixOp>(user);
               store && &use == &store.getDataMutable())
        storeLimit = getMatrixContiguity(store);
      if (!storeLimit) {
        addLimit(1);
        continue;
      }
      xegpu::DistributeLayoutAttr layout =
          cast<xegpu::AnchorLayoutInterface>(user).getAnchorLayout();
      if (int64_t laneData = getAnchorInnerLaneData(user)) {
        addFixed(laneData);
        continue;
      }
      // Complete an inst_data-only store anchor just as its own visitor does.
      // Treat the completed chunk as fixed when collecting shared constraints.
      if (layoutKind == xegpu::LayoutKind::InstData && layout &&
          !layout.getEffectiveInstDataAsInt().empty()) {
        const auto *uArchInstruction =
            dyn_cast_if_present<xegpu::uArch::StoreScatterInstruction>(
                uArch->getInstruction(
                    xegpu::uArch::InstructionKind::StoreScatter));
        std::optional<xegpu::DistributeLayoutAttr> completed;
        if (uArchInstruction)
          completed = xegpu::completeScatterStoreLaneLayoutFromInstData(
              layout, getElementTypeOrSelf(current.getType()), uArchInstruction,
              uArch->getSubgroupSize(), *storeLimit);
        int64_t laneData = completed ? innerLaneData(*completed) : 0;
        if (laneData)
          addFixed(laneData);
        else
          addLimit(1);
        continue;
      }
      addLimit(*storeLimit);
    }
  }
  return shared;
}

/// Set the layout for the value, tensor descriptor, offset and mask operands
/// in the StoreScatterOp.
void LayoutPropagation::visitStoreScatterOp(xegpu::StoreScatterOp storeScatter,
                                            LayoutsMutRef operands,
                                            LayoutsRef results,
                                            AnchorLayouts &anchorLayouts) {

  xegpu::DistributeLayoutAttr requiredAnchorLayoutAttr;
  xegpu::DistributeLayoutAttr anchorLayoutAttr = storeScatter.getLayoutAttr();
  const auto *uArch =
      xegpu::uArch::getUArch(getChipStr(storeScatter).value_or(""));
  if (!uArch)
    return;
  VectorType srcVecTy = storeScatter.getValueType();
  // Use `contiguity` only when every mask bit is known to be equal.
  // Lowering gates the lane's whole access with its first mask bit.
  // A chosen chunk must divide `contiguity`, the length of each run.
  // Missing contiguity or unknown mask uniformity limits the chunk to 1.
  int contigChunkSize = xegpu::isUniformMask(storeScatter.getMask())
                            ? storeScatter.getContiguity().value_or(1)
                            : 1;

  if (hasParamsOfLayoutKind(anchorLayoutAttr)) {
    requiredAnchorLayoutAttr = anchorLayoutAttr;
    if (layoutKind == xegpu::LayoutKind::InstData) {
      const auto uArchInstruction =
          dyn_cast<xegpu::uArch::StoreScatterInstruction>(uArch->getInstruction(
              xegpu::uArch::InstructionKind::StoreScatter));
      if (!uArchInstruction)
        return;
      auto completed = xegpu::completeScatterStoreLaneLayoutFromInstData(
          anchorLayoutAttr, srcVecTy.getElementType(), uArchInstruction,
          uArch->getSubgroupSize(), contigChunkSize);
      if (!completed) {
        markFailure(
            storeScatter,
            "Failed to identify lane layouts for the specified inst_data.");
        return;
      }
      requiredAnchorLayoutAttr = *completed;
      anchorLayouts.emplace_back(storeScatter.getLayoutAttrName(),
                                 requiredAnchorLayoutAttr);
    }
  } else {
    if (!srcVecTy) {
      markWarning(storeScatter,
                  "Not propagating, non-vector payload supplied.");
      return;
    }
    auto numSgOrErr =
        getNumSgOrFail(storeScatter, uArch->getSubgroupSize(), nullptr);
    if (failed(numSgOrErr))
      return;
    // Apply the constraints from connected values before choosing the store
    // chunk. The resulting chunk must still divide the store's run length.
    contigChunkSize = getSharedLaneData(storeScatter.getValue(), uArch)
                          .apply(contigChunkSize);
    requiredAnchorLayoutAttr = xegpu::setupStoreScatterAnchorLayout(
        layoutKind, srcVecTy, contigChunkSize, numSgOrErr.value_or(0), uArch);
    if (!requiredAnchorLayoutAttr) {
      markFailure(storeScatter,
                  "Failed to determine required layout for store scatter.");
      return;
    }
    anchorLayouts.emplace_back(storeScatter.getLayoutAttrName(),
                               requiredAnchorLayoutAttr);
  }

  // Propagate the payload operand layout
  operands[0] = requiredAnchorLayoutAttr;
  // Propagate the destination (if tdesc) operand layout
  if (isa<xegpu::TensorDescType>(storeScatter.getDestType()))
    operands[1] = requiredAnchorLayoutAttr;
  // The offset and mask operands share the value's anchor layout.
  operands[2] = requiredAnchorLayoutAttr;
  operands[3] = requiredAnchorLayoutAttr;
}

void LayoutPropagation::visitLoadMatrixOp(xegpu::LoadMatrixOp loadMatrixOp,
                                          LayoutsMutRef operands,
                                          LayoutsRef results,
                                          AnchorLayouts &anchorLayouts) {

  xegpu::DistributeLayoutAttr consumerLayoutAttr = results[0];
  xegpu::DistributeLayoutAttr anchorLayout = loadMatrixOp.getLayoutAttr();

  // only need to set anchor layout, no need to porpagate to memdesc and
  // offset
  if (!hasParamsOfLayoutKind(anchorLayout)) {
    VectorType resVecTy =
        llvm::cast<VectorType>(loadMatrixOp.getRes().getType());
    const auto *uArch =
        xegpu::uArch::getUArch(getChipStr(loadMatrixOp).value_or(""));
    if (!uArch)
      return;
    // Derive the run length from the tile's memory layout and offset.
    // The chosen per-lane chunk must divide that computed run length.
    int contigChunkSize = getMatrixContiguity(loadMatrixOp);
    auto numSgOrErr = getNumSgOrFail(loadMatrixOp, uArch->getSubgroupSize(),
                                     consumerLayoutAttr);
    if (failed(numSgOrErr))
      return;
    auto requiredAnchorLayoutAttr = xegpu::setupLoadMatrixAnchorLayout(
        layoutKind, resVecTy, contigChunkSize, consumerLayoutAttr,
        numSgOrErr.value_or(0), uArch);
    if (!requiredAnchorLayoutAttr) {
      markWarning(loadMatrixOp,
                  "Failed to determine required layout for load_matrix.");
      return;
    }
    anchorLayouts.emplace_back(loadMatrixOp.getLayoutAttrName(),
                               requiredAnchorLayoutAttr);
  }
}

void LayoutPropagation::visitStoreMatrixOp(xegpu::StoreMatrixOp storeMatrix,
                                           LayoutsMutRef operands,
                                           LayoutsRef results,
                                           AnchorLayouts &anchorLayouts) {
  xegpu::DistributeLayoutAttr requiredAnchorLayoutAttr;
  xegpu::DistributeLayoutAttr anchorLayoutAttr = storeMatrix.getLayoutAttr();
  VectorType srcVecTy = llvm::cast<VectorType>(storeMatrix.getData().getType());
  const auto *uArch =
      xegpu::uArch::getUArch(getChipStr(storeMatrix).value_or(""));
  if (!uArch)
    return;
  if (hasParamsOfLayoutKind(anchorLayoutAttr)) {
    requiredAnchorLayoutAttr = anchorLayoutAttr;
    if (layoutKind == xegpu::LayoutKind::InstData) {
      const auto uArchInstruction =
          dyn_cast<xegpu::uArch::StoreScatterInstruction>(uArch->getInstruction(
              xegpu::uArch::InstructionKind::StoreScatter));
      if (!uArchInstruction)
        return;
      auto completed = xegpu::completeScatterStoreLaneLayoutFromInstData(
          anchorLayoutAttr, srcVecTy.getElementType(), uArchInstruction,
          uArch->getSubgroupSize(), getMatrixContiguity(storeMatrix));
      if (!completed) {
        markFailure(
            storeMatrix,
            "Failed to identify lane layouts for the specified inst_data.");
        return;
      }
      requiredAnchorLayoutAttr = *completed;
      anchorLayouts.emplace_back(storeMatrix.getLayoutAttrName(),
                                 requiredAnchorLayoutAttr);
    }
  } else {
    // Combine the tile's run length with constraints from connected values.
    // As for scatter stores, the chosen chunk must divide that length.
    int contigChunkSize = getSharedLaneData(storeMatrix.getData(), uArch)
                              .apply(getMatrixContiguity(storeMatrix));
    auto numSgOrErr =
        getNumSgOrFail(storeMatrix, uArch->getSubgroupSize(), nullptr);
    if (failed(numSgOrErr))
      return;
    requiredAnchorLayoutAttr = xegpu::setupStoreMatrixAnchorLayout(
        layoutKind, srcVecTy, contigChunkSize, numSgOrErr.value_or(0), uArch);
    if (!requiredAnchorLayoutAttr) {
      markFailure(storeMatrix,
                  "Failed to determine required layout for store matrix.");
      return;
    }
    anchorLayouts.emplace_back(storeMatrix.getLayoutAttrName(),
                               requiredAnchorLayoutAttr);
  }
  operands[0] = requiredAnchorLayoutAttr;
}

//===----------------------------------------------------------------------===//
// LayoutPropagation: backward scan
//===----------------------------------------------------------------------===//

/// Writes the decisions of the walk into the IR. anchorDecisions honours the
/// user's input: an anchor layout given in the input IR is not recorded there,
/// so it stays as the user wrote it. If that layout is incomplete (it has
/// inst_data but no lane layout), anchorDecisions carries the completed
/// layout, which keeps the user's inst_data and adds the lane layout derived
/// from the consumer's request.
void LayoutPropagation::commitDecisions() {
  for (auto &[op, layouts] : anchorDecisions) {
    for (auto [name, layout] : layouts) {
      if (layout)
        op->setAttr(name, layout);
      else
        op->removeAttr(name);
    }
  }
  for (auto [operand, layout] : operandDecisions)
    xegpu::setTemporaryLayout(*operand, layout);
  for (auto [value, layout] : valueDecisions) {
    if (isa<xegpu::TensorDescType>(value.getType()))
      xegpu::setTensorDescLayout(value, layout);
    else if (auto result = dyn_cast<OpResult>(value))
      xegpu::setTemporaryLayout(result, layout);
  }
}

LogicalResult LayoutPropagation::emitPendingDiagnostics() {
  bool failed = false;
  for (auto &[op, diagnostics] : pendingDiagnostics) {
    for (const PendingDiagnostic &diag : diagnostics) {
      if (diag.severity == DiagnosticSeverity::Error) {
        op->emitError(diag.message);
        failed = true;
      } else {
        op->emitWarning(diag.message);
      }
    }
  }
  return failure(failed);
}

LogicalResult LayoutPropagation::run() {
  scopeRoot->walk([&](xegpu::ConvertLayoutOp convert) {
    originalConvertLayouts[convert] = {convert.getInputLayoutAttr(),
                                       convert.getTargetLayoutAttr()};
  });
  xegpu::walkBackward(scopeRoot, *this);
  return emitPendingDiagnostics();
}

void LayoutPropagation::visitRegularOp(Operation *op) {
  pendingDiagnostics.erase(op);
  SmallVector<xegpu::DistributeLayoutAttr> resultLayouts =
      llvm::map_to_vector(op->getResults(), [&](Value result) {
        return getRequestedLayout(result);
      });
  SmallVector<xegpu::DistributeLayoutAttr> operandLayouts(op->getNumOperands());
  AnchorLayouts anchorLayouts;
  visitOperation(op, operandLayouts, resultLayouts, anchorLayouts);

  for (auto [operand, layout] :
       llvm::zip_equal(op->getOperands(), operandLayouts))
    recordRequestedLayout(operand, layout);

  if (isa<xegpu::AnchorLayoutInterface>(op)) {
    setAnchorDecision(op, std::move(anchorLayouts));
    return;
  }
  // Scalar reductions also need a result layout: conflict resolution uses it
  // to derive operand layouts and insert an anchor convert_layout.
  for (auto [result, layout] :
       llvm::zip_equal(op->getResults(), resultLayouts)) {
    if (isa<xegpu::TensorDescType, VectorType>(result.getType()) ||
        isa<vector::MultiDimReductionOp, vector::ReductionOp>(op))
      setValueDecision(result, layout);
  }
}

void LayoutPropagation::visitTerminator(
    RegionBranchTerminatorOpInterface terminator) {
  pendingDiagnostics.erase(terminator);
  auto regionOp = cast<RegionBranchOpInterface>(terminator->getParentOp());
  RegionBranchSuccessorMapping mapping;
  regionOp.getSuccessorOperandInputMapping(mapping,
                                           RegionBranchPoint(terminator));
  // As in layout recovery, each operand takes the layout requested for the
  // value it feeds. For scf.condition, the after region has not been visited,
  // so only the parent's requested result layout is known.
  xegpu::propagateRegionResultsToYieldOperands(
      terminator, [&](Value val) { return getRequestedLayout(val); },
      [&](OpOperand &operand, xegpu::DistributeLayoutAttr layout) {
        setOperandDecision(operand, layout);
      });
  for (OpOperand &operand : llvm::reverse(terminator->getOpOperands()))
    recordRequestedLayout(operand.get(), getOperandDecision(operand));

  for (const auto &[successorOperand, successorInputs] : mapping) {
    // Layout lookup for scf.while's after arguments follows pass-through
    // before arguments to their tied init operands.
    auto loop = dyn_cast<LoopLikeOpInterface>(regionOp.getOperation());
    for (auto arg : llvm::make_isa_range<BlockArgument>(successorInputs)) {
      if (isa<VectorType>(arg.getType()) &&
          !(loop && loop.getTiedLoopInit(arg)) &&
          !isa<BlockArgument>(successorOperand->get())) {
        markFailure(terminator,
                    "unsupported region structure: the successor argument it "
                    "feeds is not tied to an init operand, so its value must "
                    "be passed through from predecessor region argument.");
      }
    }
  }
}

/// Returns true when a region argument of `regionOp` now has a requested
/// layout that differs from the layout given to the terminator operand that
/// feeds it. The walk visits the terminator before the ops that read the
/// argument, so the terminator could not see their request. Walking the
/// regions again lets the terminator, and the ops before it, use the request.
bool LayoutPropagation::shouldRevisitRegions(RegionBranchOpInterface regionOp) {
  for (Region &region : regionOp->getRegions()) {
    for (Block &block : region) {
      auto terminator =
          dyn_cast<RegionBranchTerminatorOpInterface>(block.getTerminator());
      if (!terminator)
        continue;
      RegionBranchSuccessorMapping mapping;
      regionOp.getSuccessorOperandInputMapping(mapping,
                                               RegionBranchPoint(terminator));
      // operand: a terminator operand.
      for (const auto &[operand, inputs] : mapping) {
        if (!xegpu::isLayoutCarrierType(operand->get().getType()))
          continue;
        // arg: the region argument it feeds.
        for (auto arg : llvm::make_isa_range<BlockArgument>(inputs)) {
          if (arg.getOwner()->getParentOp() != regionOp.getOperation())
            continue;
          xegpu::DistributeLayoutAttr requested = getRequestedLayout(arg);
          xegpu::DistributeLayoutAttr given = getOperandDecision(*operand);
          if (requested && (!given || !given.isEqualTo(requested)))
            return true;
        }
      }
    }
  }
  return false;
}

void LayoutPropagation::visitRegionOp(RegionBranchOpInterface regionOp) {
  // Propagate layouts requested for region arguments to init operands. The
  // region results are filled by the forward pass.
  (void)xegpu::propagateRegionArgsToInits(
      regionOp, [&](Value val) { return getRequestedLayout(val); },
      [&](OpOperand &operand, xegpu::DistributeLayoutAttr layout) {
        setOperandDecision(operand, layout);
      },
      [&](BlockArgument arg, xegpu::DistributeLayoutAttr layout) {
        setValueDecision(arg, layout);
      });
  for (OpOperand &operand : llvm::reverse(regionOp->getOpOperands()))
    recordRequestedLayout(operand.get(), getOperandDecision(operand));
}

void LayoutPropagation::print(llvm::raw_ostream &os) {
  auto printLayout = [&](Value val) {
    if (xegpu::DistributeLayoutAttr layout = getRequestedLayout(val))
      os << layout;
    else
      os << "Not assigned.";
    os << "\n";
  };
  auto printFunctionResult = [&](FunctionOpInterface funcOp) {
    os << "function: " << funcOp.getName() << ":\n";
    for (BlockArgument arg : funcOp.getArguments()) {
      os << "argument: " << arg << "\n";
      os << "layout  : ";
      printLayout(arg);
    }
    funcOp.walk([&](Operation *op) {
      if (op->getResults().empty())
        return;
      os << "op    : ";
      // For control-flow ops, print the op name only.
      if (isa<BranchOpInterface, RegionBranchOpInterface>(op))
        os << op->getName();
      else
        op->print(os);
      os << "\n";
      for (auto [i, r] : llvm::enumerate(op->getResults())) {
        os << "layout for result #" << i << ": ";
        printLayout(r);
      }
    });
  };

  auto modOp = dyn_cast<ModuleOp>(scopeRoot);
  if (!modOp)
    return;
  for (auto funcOp : modOp.getOps<FunctionOpInterface>())
    printFunctionResult(funcOp);
  for (auto gpuModOp : modOp.getOps<gpu::GPUModuleOp>())
    for (auto gpuFuncOp : gpuModOp.getOps<FunctionOpInterface>())
      printFunctionResult(gpuFuncOp);
}

namespace {
//===----------------------------------------------------------------------===//
// ResolveLayoutConflicts
//===----------------------------------------------------------------------===//

/// Helper to get the defining CreateNdDescOp of a tensor descriptor value.
/// This function tries to find the defining CreateNdDescOp recursively
/// accross control-flow boundaries.
static xegpu::CreateNdDescOp getDefiningCreateNdDescOp(Value tdescValue) {
  // Try to get the defining CreateNdDescOp of the tensor descriptor.
  auto definingOp = tdescValue.getDefiningOp<xegpu::CreateNdDescOp>();
  if (definingOp)
    return definingOp;
  // If tdescValue is an argument, try to get the tied init value from the
  // parent loop-like op.
  if (auto arg = dyn_cast<BlockArgument>(tdescValue)) {
    auto *parentOp = arg.getOwner()->getParentOp();
    if (auto loop = dyn_cast<LoopLikeOpInterface>(parentOp)) {
      OpOperand *tiedInit = loop.getTiedLoopInit(arg);
      if (tiedInit)
        return getDefiningCreateNdDescOp(tiedInit->get());
    }
  }
  // If not found, return null.
  return nullptr;
}

struct ResolveLayoutConflicts {
  ResolveLayoutConflicts(Operation *parentOp)
      : parentOp(parentOp), builder(parentOp->getContext()) {}
  LogicalResult run();

private:
  Operation *parentOp;
  OpBuilder builder;
  LogicalResult resolveTensorDescConsumer(OpOperand &operand);
  LogicalResult resolveVectorConsumer(OpOperand &operand);
  LogicalResult assignResultLayout(OpResult &result);
};
} // namespace

LogicalResult ResolveLayoutConflicts::run() {
  // Scan all operations in the parent op and resolve layout conflicts at
  // tensor descriptor and vector use points.
  auto r = parentOp->walk([&](Operation *op) -> WalkResult {
    for (OpResult result : op->getResults()) {
      // if the operation inputs vector and output scalar, like multi-reduction
      // we need to check if the result has layout and add a convert_layout to
      // serve as anchor op for the reduction op's layout.
      if (result.getType().isIntOrFloat() &&
          (isa<vector::MultiDimReductionOp>(op) ||
           isa<vector::ReductionOp>(op))) {
        auto res = assignResultLayout(result);
        if (failed(res)) {
          DBGS() << "Failed to assign layout for scalar consumer of reduction "
                 << *op << "\n";
          return WalkResult::interrupt();
        }
      }
      // If the op is a region branch op with a vector result that has no uses,
      // we need to add a convert_layout to serve as an anchor op for the
      // result's layout.
      if (isa<VectorType>(result.getType()) && result.use_empty() &&
          isa<RegionBranchOpInterface>(op)) {
        auto res = assignResultLayout(result);
        if (failed(res)) {
          DBGS() << "Failed to assign layout for vector consumer of region op "
                 << *op << "\n";
          return WalkResult::interrupt();
        }
      }
    }
    for (OpOperand &operand : op->getOpOperands()) {
      // Handle conflicts in tensor descriptor operands.
      Type operandType = operand.get().getType();
      if (isa<xegpu::AnchorLayoutInterface>(op) &&
          isa<xegpu::TensorDescType>(operandType)) {
        auto res = resolveTensorDescConsumer(operand);
        if (failed(res)) {
          DBGS() << "Failed to resolve tensor descriptor consumer: " << *op
                 << "\n";
          return WalkResult::interrupt();
        }
      }
      // Handle conflicts in vector operands.
      if (isa<VectorType>(operandType)) {
        auto res = resolveVectorConsumer(operand);
        if (failed(res)) {
          DBGS() << "Failed to resolve vector consumer: " << *op << "\n";
          return WalkResult::interrupt();
        }
      }
    }
    return WalkResult::advance();
  });

  if (r.wasInterrupted())
    return failure();

  LLVM_DEBUG({
    DBGS() << "IR after resolving layout conflicts:\n";
    parentOp->dump();
  });

  return success();
}

LogicalResult ResolveLayoutConflicts::assignResultLayout(OpResult &result) {
  Operation *producerOp = result.getDefiningOp();
  auto producerLayout = xegpu::getDistributeLayoutAttr(result);
  // Insert a convert_layout op to assign the layout.
  builder.setInsertionPointAfterValue(result);
  auto convertOp = xegpu::ConvertLayoutOp::create(
      builder, producerOp->getLoc(), result.getType(), result, producerLayout,
      producerLayout);
  result.replaceAllUsesExcept(convertOp.getResult(), convertOp);
  return success();
}

LogicalResult
ResolveLayoutConflicts::resolveVectorConsumer(OpOperand &operand) {
  Value vectorValue = operand.get();
  Operation *consumerOp = operand.getOwner();
  // Get the current layout of the vector value.
  auto producerLayout = xegpu::getDistributeLayoutAttr(vectorValue);
  if (!producerLayout) {
    if (auto vectorTy = dyn_cast<VectorType>(vectorValue.getType());
        vectorTy && vectorTy.getRank() > 1)
      consumerOp->emitWarning("Expected layout for non-1D vectors.");
    return success(); // uniform non-tensor-data vector does not require
                      // layout
  }
  // getConsumerLayoutAt also covers region-carried operands (loop init and
  // yield operands), so a layout conflict there is reconciled below rather than
  // silently trusted to region forwarding.
  auto consumerLayout = xegpu::getConsumerLayoutAt(operand);
  if (!consumerLayout) {
    if (isa<func::ReturnOp>(consumerOp) || isa<gpu::ReturnOp>(consumerOp))
      return success();
    return consumerOp->emitError(
        "No consumer layout found for vector operand.");
  }

  // If layouts are same, no conflict exists, return success.
  if (consumerLayout.isEqualTo(producerLayout))
    return success();

  // Consumer is a convert_layout: retarget its input_layout to the producer
  // instead of chaining a second convert. Always safe (single source
  // operand).
  if (auto consumerConvert = dyn_cast<xegpu::ConvertLayoutOp>(consumerOp)) {
    consumerConvert.setInputLayoutAttr(producerLayout);
    return success();
  }

  // Producer is a convert_layout feeding only this use: retarget its
  // target_layout to the consumer instead of appending another convert.
  if (auto producerConvert =
          vectorValue.getDefiningOp<xegpu::ConvertLayoutOp>();
      producerConvert && vectorValue.hasOneUse()) {
    // Pin the effective input before retargeting target, else an omitted
    // input_layout would follow target and make the conversion a no-op.
    producerConvert.setInputLayoutAttr(
        producerConvert.getEffectiveInputLayout());
    producerConvert.setTargetLayoutAttr(consumerLayout);
    return success();
  }

  // Insert a convert_layout op to resolve the conflict.
  builder.setInsertionPointAfterValue(vectorValue);
  auto convertOp = xegpu::ConvertLayoutOp::create(
      builder, consumerOp->getLoc(), vectorValue.getType(), vectorValue,
      producerLayout, consumerLayout);

  // Update the operand to use the converted value.
  operand.set(convertOp.getResult());
  return success();
}

LogicalResult
ResolveLayoutConflicts::resolveTensorDescConsumer(OpOperand &operand) {
  Operation *consumerOp = operand.getOwner();
  Value tdescValue = operand.get();
  auto anchorOp = dyn_cast<xegpu::AnchorLayoutInterface>(consumerOp);
  auto currTDescType = dyn_cast<xegpu::TensorDescType>(tdescValue.getType());
  assert(anchorOp && currTDescType &&
         "Expected anchor layout op and tensor descriptor consumer.");
  Attribute currLayout = currTDescType.getLayout();
  Attribute expectedLayout = anchorOp.getAnchorLayout();
  // A conflict exists in tensor descriptor operand if tensor descriptor's
  // layout is different from the anchor layout expected by the consumer.
  if (expectedLayout && currLayout && expectedLayout != currLayout) {
    // Try to get the defining CreateNdDescOp of the tensor descriptor.
    auto conflictingCreateNdOp = getDefiningCreateNdDescOp(tdescValue);
    if (!conflictingCreateNdOp) {
      DBGS() << "Unable to find defining CreateNdDescOp for tensor descriptor: "
             << tdescValue << "\n";
      return failure();
    }
    // Duplicate the CreateNdDescOp with the expected layout.
    builder.setInsertionPointAfter(conflictingCreateNdOp);
    auto newTensorDescType = xegpu::TensorDescType::get(
        conflictingCreateNdOp.getContext(), currTDescType.getShape(),
        currTDescType.getElementType(), currTDescType.getEncoding(),
        expectedLayout);
    auto newOp = xegpu::CreateNdDescOp::create(
        builder, consumerOp->getLoc(), TypeRange{newTensorDescType},
        conflictingCreateNdOp->getOperands(),
        conflictingCreateNdOp.getProperties(),
        conflictingCreateNdOp->getDiscardableAttrDictionary().getValue());
    // Replace the tensor descriptor operand in the consumer op with the new
    // tensor descriptor.
    consumerOp->replaceUsesOfWith(tdescValue, newOp.getResult());
  }
  return success();
}

using GetLayoutFnTy = function_ref<xegpu::DistributeLayoutAttr(Value)>;

/// Update an operation with the layout of its results. For a vector result a
/// temporary layout attribute is added to the op; for a tensor descriptor
/// result the layout is written into its type.
///
/// If the global propagation left a result without a layout, forward-fill it
/// locally from the operand layouts.
static LogicalResult forwardFillRegularOp(mlir::OpBuilder &builder,
                                          mlir::Operation *op,
                                          GetLayoutFnTy getLayoutOfValue) {
  // Iterate over all the results.
  for (OpResult result : op->getResults()) {
    Type resultType = result.getType();
    // Layouts are needed only for vector and tensor descriptor types.
    if (!xegpu::isLayoutCarrierType(resultType))
      continue;
    xegpu::DistributeLayoutAttr layout = getLayoutOfValue(result);
    if (!layout) {
      // Gather operand layouts, indexed by operand number.
      SmallVector<xegpu::DistributeLayoutAttr> srcLayouts;
      srcLayouts.reserve(op->getNumOperands());
      bool anyAssigned = false;
      for (Value operand : op->getOperands()) {
        auto srclayout = xegpu::getDistributeLayoutAttr(operand);
        srcLayouts.push_back(srclayout);
        anyAssigned |= (srclayout != nullptr);
      }
      if (anyAssigned) {
        layout =
            xegpu::inferResultLayoutFromSourceForNonAnchorOp(op, srcLayouts);
      }
    }
    if (!layout && result.getNumUses() > 0) {
      op->emitWarning("op has users but no layout assigned for its result");
    }
    // If the result is a tensor descriptor type, update the tensor desc type
    // with layout.
    if (isa<xegpu::TensorDescType>(resultType)) {
      xegpu::setTensorDescLayout(result, layout);
      continue;
    }
    // If the result is a vector type, add a temporary layout attribute to the
    // op.
    xegpu::setDistributeLayoutAttr(result, layout);
  }
  return success();
}

/// Replace layout conversions of cheap producer chains by recomputation.
///
///   %step = vector.step                       {L1}
///   %cast = arith.index_castui %step           {L1}
///   %cvt  = xegpu.convert_layout %cast : L1 -> L2
///   use(%cast)                                {L1}
///   use(%cvt)                                 {L2}
///
/// becomes
///
///   %step  = vector.step                      {L1}
///   %step' = vector.step
///   %cast  = arith.index_castui %step          {L1}
///   %cast' = arith.index_castui %step'
///   use(%cast)                                {L1}
///   use(%cast')                               {L2}
///
/// Clone the whole vector producer chain so the original and rematerialized
/// values can serve consumers with different layouts. Clones carry no layout
/// attributes; layout-dependent passes recover them from the use points. For
/// small, layout-preserving chains, recomputation can avoid cross-subgroup data
/// movement through SLM.
void xegpu::rematerializeConversionSources(OpBuilder &builder,
                                           Operation *parentOp) {
  SmallVector<xegpu::ConvertLayoutOp> conversions;
  parentOp->walk(
      [&](xegpu::ConvertLayoutOp convert) { conversions.push_back(convert); });
  for (xegpu::ConvertLayoutOp convert : conversions) {
    Value clone = xegpu::rematerialize(builder, convert.getSource());
    if (!clone)
      continue;
    convert.getResult().replaceAllUsesWith(clone);
    convert.erase();
  }
}

/// Optimize elementwise operations by sinking costly layout conversion.
///
///   %m  = vector.create_mask ...                        {L1}
///   %d  = arith.mulf ...                                {L1}
///   %cm = xegpu.convert_layout %m : L1 -> L2
///   %cd = xegpu.convert_layout %d : L1 -> L2
///   %s  = arith.select %cm, %cd, %splat                 {L2}
///
/// becomes
///
///   %s' = arith.select %m, %d, %splat                   {L1}
///   %s  = xegpu.convert_layout %s' : L1 -> L2
///
/// We only sink if a coarser layout applies to an elementwise op
///
void xegpu::sinkElementwiseConversions(OpBuilder &builder,
                                       Operation *parentOp) {
  llvm::SmallSetVector<xegpu::ConvertLayoutOp, 8> deadConverts;
  parentOp->walk([&](Operation *op) {
    if (!OpTrait::hasElementwiseMappableTraits(op) || op->getNumResults() != 1)
      return;
    OpResult result = op->getResult(0);
    if (!isa<VectorType>(result.getType()))
      return;
    xegpu::DistributeLayoutAttr resultLayout =
        xegpu::getDistributeLayoutAttr(result);
    if (!resultLayout)
      return;

    // Ensure that all feeding conversions have the same layout.
    SmallVector<std::pair<OpOperand *, xegpu::ConvertLayoutOp>> conversions;
    xegpu::DistributeLayoutAttr uniformConvSrcLayout;
    for (OpOperand &operand : op->getOpOperands()) {
      Value operandValue = operand.get();
      if (!isa<VectorType>(operandValue.getType()))
        continue;
      auto operandConversionOp =
          operandValue.getDefiningOp<xegpu::ConvertLayoutOp>();
      // Those that are not a conversion should be easily materializable with
      // another layout.
      if (!operandConversionOp) {
        Operation *definingOp = operandValue.getDefiningOp();
        if (!definingOp || !xegpu::isTriviallyRematerializable(definingOp))
          return;
        continue;
      }
      xegpu::DistributeLayoutAttr input =
          operandConversionOp.getEffectiveInputLayout();
      if (!input)
        return;
      if (!uniformConvSrcLayout)
        uniformConvSrcLayout = input;
      else if (!uniformConvSrcLayout.isEqualTo(input))
        return;
      conversions.emplace_back(&operand, operandConversionOp);
    }

    if (!uniformConvSrcLayout)
      return;

    // Sink only when it leaves the op coarser.
    // Conversion's source layout must be larger than the elemwise result
    // layout.
    SmallVector<int64_t> resultLayoutInstData =
        resultLayout.getEffectiveInstDataAsInt();
    SmallVector<int64_t> sourceInstData =
        uniformConvSrcLayout.getEffectiveInstDataAsInt();
    if (resultLayoutInstData.empty() || sourceInstData.empty() ||
        computeProduct(sourceInstData) <= computeProduct(resultLayoutInstData))
      return;

    // Rewire the conversions, then rematerialize the remaining operands in the
    // source layout.
    llvm::SmallDenseSet<unsigned> rewiredOpIdxs;
    for (auto [operand, convert] : conversions) {
      operand->set(convert.getSource());
      rewiredOpIdxs.insert(operand->getOperandNumber());
    }
    for (OpOperand &operand : op->getOpOperands()) {
      Value operandValue = operand.get();
      if (!isa<VectorType>(operandValue.getType()))
        continue;
      if (rewiredOpIdxs.contains(operand.getOperandNumber()))
        continue;
      Operation *definingOp = operandValue.getDefiningOp();
      assert(definingOp && xegpu::isTriviallyRematerializable(definingOp) &&
             "operand should have been rejected above");
      // Rematerialize with uniform source layout.
      builder.setInsertionPointAfter(definingOp);
      Operation *clone = builder.clone(*definingOp);
      OpResult cloneResult =
          clone->getResult(cast<OpResult>(operandValue).getResultNumber());
      xegpu::removeLayoutAttr(cloneResult);
      xegpu::setDistributeLayoutAttr(cloneResult, uniformConvSrcLayout);
      operand.set(cloneResult);
    }

    // Run the op in the source layout and bridge its result back, so that
    // `getConsumerLayoutAt` now reports the source layout for every operand.
    builder.setInsertionPointAfterValue(result);
    auto newConvOp = xegpu::ConvertLayoutOp::create(
        builder, op->getLoc(), result.getType(), result, uniformConvSrcLayout,
        resultLayout);
    result.replaceAllUsesExcept(newConvOp.getResult(), newConvOp);
    xegpu::removeLayoutAttr(result);
    xegpu::setDistributeLayoutAttr(result, uniformConvSrcLayout);

    for (auto [operand, convert] : conversions)
      if (convert.getResult().use_empty())
        deadConverts.insert(convert);
  });

  // Memory effects block dce
  for (xegpu::ConvertLayoutOp convert : deadConverts)
    convert.erase();
}

namespace {
struct XeGPUPropagateLayoutPass final
    : public xegpu::impl::XeGPUPropagateLayoutBase<XeGPUPropagateLayoutPass> {
  XeGPUPropagateLayoutPass() = default;
  XeGPUPropagateLayoutPass(const XeGPUPropagateLayoutPass &other) = default;
  XeGPUPropagateLayoutPass(xegpu::XeGPUPropagateLayoutOptions options)
      : XeGPUPropagateLayoutBase(std::move(options)) {}
  void runOnOperation() override;
};
} // namespace

/// Give each init operand of a loop without a layout decided for it the layout
/// of its init value: the region argument it feeds is bound to that value.
static void forwardInitsToRegionArgs(RegionBranchOpInterface regionOp,
                                     GetLayoutFnTy getLayoutOfValue) {
  auto loop = dyn_cast<LoopLikeOpInterface>(regionOp.getOperation());
  if (!loop)
    return;
  for (OpOperand &init : loop.getInitsMutable()) {
    if (!isa<VectorType>(init.get().getType()) ||
        xegpu::getTemporaryLayout(init))
      continue;
    if (xegpu::DistributeLayoutAttr layout = getLayoutOfValue(init.get()))
      xegpu::setTemporaryLayout(init, layout);
  }
}

/// Assign each region result the layout of the terminator operand forwarded
/// to it. Fails if a forwarded vector operand has no layout.
static LogicalResult forwardYieldOperandsToRegionResults(
    RegionBranchTerminatorOpInterface terminator,
    GetLayoutFnTy getLayoutOfValue) {
  // Only process if the terminator is inside a region branch op.
  auto branchOp = dyn_cast<RegionBranchOpInterface>(terminator->getParentOp());
  if (!branchOp)
    return success();

  RegionBranchSuccessorMapping mapping;
  branchOp.getSuccessorOperandInputMapping(mapping,
                                           RegionBranchPoint(terminator));
  for (const auto &[successorOperand, successorInputs] : mapping) {
    for (Value successorInput : successorInputs) {
      // We only need to operate on vector types.
      if (!isa<VectorType>(successorInput.getType()))
        continue;
      xegpu::DistributeLayoutAttr successorOperandLayout =
          xegpu::getTemporaryLayout(*successorOperand);
      // Without a layout decided for the operand, use the layout that forward
      // filling has just found for the forwarded value.
      if (!successorOperandLayout)
        successorOperandLayout = getLayoutOfValue(successorOperand->get());
      // The forwarded operand must carry a layout to propagate.
      if (!successorOperandLayout)
        return failure();
      // Assign the yield operand's layout to the region op result it feeds.
      if (auto result = dyn_cast<OpResult>(successorInput))
        xegpu::setDistributeLayoutAttr(result, successorOperandLayout);
    }
  }
  return success();
}

static LogicalResult updateFunctionOpInterface(mlir::OpBuilder &builder,
                                               mlir::FunctionOpInterface funcOp,
                                               GetLayoutFnTy getLayoutOfValue) {
  // Only process functions whose type is a standard MLIR FunctionType.
  // Functions using a different type representation (e.g. llvm.func with
  // LLVMFunctionType) are not targets for XeGPU layout propagation, and
  // calling setType(FunctionType{}) on them would corrupt their type.
  if (!isa<FunctionType>(funcOp.getFunctionType()))
    return success();
  SmallVector<Type> newArgTypes;
  // Update the function arguments.
  for (BlockArgument arg : funcOp.getArguments()) {
    Type argType = arg.getType();
    newArgTypes.push_back(argType);
    if (!xegpu::isLayoutCarrierType(argType))
      continue;
    xegpu::DistributeLayoutAttr layout = getLayoutOfValue(arg);
    if (!layout) {
      LLVM_DEBUG(DBGS() << "Expecting layout for function argument: " << arg
                        << " but got none.\n");
      return failure();
    }
    if (isa<xegpu::TensorDescType>(argType)) {
      xegpu::setTensorDescLayout(arg, layout);
      newArgTypes.back() = arg.getType();
    }
  }
  // Update the function type with the new argument types.
  // NOTE: We assume that function results are not expected to have layouts.
  funcOp.setType(FunctionType::get(funcOp.getContext(), newArgTypes,
                                   funcOp.getResultTypes()));
  return success();
}

/// Fill the layouts the backward scan leaves to the forward pass, in program
/// order: the results of an op from its operand layouts, the region results
/// from the terminator operands forwarded to them, and the function
/// signatures.
static LogicalResult
forwardFillUnassignedLayouts(OpBuilder &builder, Operation *target,
                             GetLayoutFnTy getLayoutOfValue) {
  // Pre-order: a region op is visited before its regions, so its init
  // operands are filled before the ops that use the region arguments.
  WalkResult walkResult =
      target->walk<WalkOrder::PreOrder>([&](Operation *op) -> WalkResult {
        if (op == target)
          return WalkResult::advance();
        LogicalResult r = success();
        TypeSwitch<Operation *>(op)
            .Case([&](RegionBranchTerminatorOpInterface terminator) {
              r = forwardYieldOperandsToRegionResults(terminator,
                                                      getLayoutOfValue);
            })
            .Case([&](FunctionOpInterface funcOp) {
              r = updateFunctionOpInterface(builder, funcOp, getLayoutOfValue);
            })
            .Case([&](RegionBranchOpInterface regionOp) {
              forwardInitsToRegionArgs(regionOp, getLayoutOfValue);
            })
            .Default([&](Operation *op) {
              r = forwardFillRegularOp(builder, op, getLayoutOfValue);
            });
        if (failed(r)) {
          op->emitError("Failed to update operation with the layout.");
          return WalkResult::interrupt();
        }
        return WalkResult::advance();
      });
  return failure(walkResult.wasInterrupted());
}

LogicalResult xegpu::propagateLayouts(OpBuilder &builder, Operation *target,
                                      LayoutKind layoutKind,
                                      unsigned /*indexBitWidth*/,
                                      bool printOnly) {
  // Compute contiguity before memory-op visitors use it to choose lane_data.
  // Only the inst_data and lane levels choose per-lane element counts.
  // Keep these offset facts even if propagation only prints or fails.
  if (layoutKind != LayoutKind::Subgroup)
    runContiguityAnalysis(target);
  LayoutPropagation propagation(target, layoutKind);
  LogicalResult result = propagation.run();
  // Printing or failure skips committing layout decisions without undoing
  // earlier IR changes. Keep the contiguity attributes computed before the
  // scan in either case. Also keep the convert_layout lane fields filled
  // during the scan.
  if (printOnly || failed(result)) {
    if (printOnly)
      propagation.print(llvm::outs());
    return result;
  }
  // Write the decisions into the IR now that no visit can revise them.
  propagation.commitDecisions();
  // Prefer the producer layout in the IR. Fall back to the requested layout
  // for values without one, such as vector function arguments.
  return forwardFillUnassignedLayouts(
      builder, target, [&](Value val) -> xegpu::DistributeLayoutAttr {
        if (xegpu::DistributeLayoutAttr layout =
                xegpu::getDistributeLayoutAttr(val))
          return layout;
        return propagation.getRequestedLayout(val);
      });
}

LogicalResult xegpu::resolveLayoutConflicts(Operation *target) {
  ResolveLayoutConflicts resolver(target);
  return resolver.run();
}

void XeGPUPropagateLayoutPass::runOnOperation() {

  xegpu::removeTemporaryLayoutAttrs(getOperation());

  xegpu::LayoutKind layoutKind;
  if (this->layoutKind == "lane") {
    layoutKind = xegpu::LayoutKind::Lane;
  } else if (this->layoutKind == "inst") {
    layoutKind = xegpu::LayoutKind::InstData;
  } else if (this->layoutKind == "subgroup") {
    layoutKind = xegpu::LayoutKind::Subgroup;
  } else {
    getOperation()->emitError("Unsupported layout kind option: " +
                              this->layoutKind);
    signalPassFailure();
    return;
  }
  OpBuilder builder(&getContext());
  if (failed(xegpu::propagateLayouts(builder, getOperation(), layoutKind,
                                     this->indexBitWidth, this->printOnly))) {
    signalPassFailure();
    return;
  }
  // Resolve layout conflicts if any.
  if (failed(xegpu::resolveLayoutConflicts(getOperation()))) {
    signalPassFailure();
    return;
  }
  xegpu::rematerializeConversionSources(builder, getOperation());
  if (layoutKind == xegpu::LayoutKind::InstData)
    xegpu::sinkElementwiseConversions(builder, getOperation());
}
