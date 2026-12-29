//===- XeGPULayoutImpl.h - Layout utility functions ------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_XEGPU_UTILS_XeGPULayoutImpl_H_
#define MLIR_DIALECT_XEGPU_UTILS_XeGPULayoutImpl_H_

#include "mlir/Dialect/XeGPU/IR/XeGPU.h"
#include "mlir/Dialect/XeGPU/Utils/XeGPUUtils.h"
#include "mlir/Dialect/XeGPU/uArch/uArchCommon.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "llvm/ADT/STLFunctionalExtras.h"

namespace mlir {
class VectorType;
class OpOperand;
class OpResult;
class OpBuilder;
class ValueRange;
class TypeConverter;
class OpFoldResult;

namespace xegpu {
class DistributeLayoutAttr;
class LayoutAttr;
class TensorDescType;
} // namespace xegpu

namespace xegpu {
LogicalResult propagateLayouts(OpBuilder &builder, Operation *target,
                               LayoutKind layoutKind, bool printOnly = false);

LogicalResult resolveLayoutConflicts(Operation *target);

/// Replace layout conversions of cheap producer chains by recomputation.
void rematerializeConversionSources(OpBuilder &builder, Operation *target);

/// Sink `xegpu.convert_layout` ops past the elementwise operations they feed,
/// so that an elementwise op runs in the coarser layout.
void sinkElementwiseConversions(OpBuilder &builder, Operation *target);

/// Callable returning the propagated layout for a given Value, used by the
/// layout-propagation helpers below.
using GetLayoutFnTy = llvm::function_ref<DistributeLayoutAttr(Value)>;

/// The region helpers below choose layouts and pass each one to a callback;
/// the caller decides when it reaches the IR. Layout recovery writes it at
/// once; layout propagation keeps it and writes it after its walk.
///
/// Called with the layout chosen for a use, which ends up as the operand's
/// temporary layout (layout_operand_N). A null layout means none was chosen.
using SetOperandLayoutFnTy =
    llvm::function_ref<void(OpOperand &, DistributeLayoutAttr)>;
/// Called with the layout chosen for a tensor_desc region argument (e.g. an
/// scf.for iter_arg), which ends up in the argument's type.
using SetTDescArgLayoutFnTy =
    llvm::function_ref<void(BlockArgument, DistributeLayoutAttr)>;

/// Propagate layouts from a region branch op's region entry block arguments
/// back to its init operands. The block argument's layout is obtained via
/// `getLayoutOfValue`; the matching layout is then recorded, via
/// `setOperandLayout`, on each init operand that flows into that block
/// argument (e.g. scf.for's iter_args inits), and, via
/// `setTDescArgLayout`, for tensor descriptor block arguments.
LogicalResult
propagateRegionArgsToInits(RegionBranchOpInterface regionOp,
                           GetLayoutFnTy getLayoutOfValue,
                           SetOperandLayoutFnTy setOperandLayout,
                           SetTDescArgLayoutFnTy setTDescArgLayout);

/// Propagate layouts to the operands of a region branch terminator: each
/// operand gets, via `getLayoutOfValue`, the layout of the region argument it
/// feeds, or else of the region result it feeds, recorded via
/// `setOperandLayout`.
void propagateRegionResultsToYieldOperands(
    RegionBranchTerminatorOpInterface terminator,
    GetLayoutFnTy getLayoutOfValue, SetOperandLayoutFnTy setOperandLayout);

/// Callbacks for walkBackward.
class BackwardLayoutVisitor {
public:
  virtual ~BackwardLayoutVisitor() = default;
  /// A terminator forwarding values between regions or to their parent op.
  virtual void
  visitTerminator(RegionBranchTerminatorOpInterface terminator) = 0;
  /// A region branch op (e.g. scf.for), visited after all of its regions.
  virtual void visitRegionOp(RegionBranchOpInterface regionOp) = 0;
  /// Any other op.
  virtual void visitRegularOp(Operation *op) = 0;
  /// Called after visitRegionOp. Return true when a region argument of
  /// `regionOp` now has a requested layout that differs from the layout the
  /// terminator feeding it gave its operand.
  virtual bool shouldRevisitRegions(RegionBranchOpInterface regionOp) {
    return false;
  }
};

/// Walk function bodies under `root` in CFG post-order, visiting ops within
/// each block back to front and nested regions before their parent op.
///
/// Region successors are visited before predecessors where possible. To
/// break cycles, prefer a region that exits to the parent op; this visits
/// scf.while's before region before its after region. The only consumers
/// visited after the producer of their value are those across a loop back
/// edge (scf.for's yield -> iter_args) and, for scf.while, the uses in its
/// after region of what scf.condition passes on. A visitor can ask for the
/// regions of a region op to be walked again (shouldRevisitRegions) once such
/// a consumer has been seen; this happens at most once more than the number of
/// region arguments of the op, per visit of the op.
void walkBackward(Operation *root, BackwardLayoutVisitor &visitor);

/// Attach layout attributes to all vector-type operands of operations within
/// the given operation's nested region. Reports an error if any vector operand
/// lacks a layout attribute.
bool recoverTemporaryLayouts(Operation *rootOp);

/// Removes the LayoutAttr for a given OpOperand or OpResult if it exists.
template <typename T,
          typename = std::enable_if_t<std::is_same_v<T, OpOperand> ||
                                      std::is_same_v<T, OpResult>>>
void removeLayoutAttr(const T &operandOrResult);

/// Removes the DistributeLayoutAttr for each OpOperand and OpResult of the
/// given operation if they exist. If the operation contains regions, it is also
/// applied recursively to the contained operations
void removeLayoutAttrs(Operation *op);

/// Removes the temporary layout attributes for each OpOperand and OpResult of
/// the given operation. Recursive for contained operations if the given
/// operation contains regions.
void removeTemporaryLayoutAttrs(Operation *op);

/// Updates the NamedAttribute sequence by dropping sg-layout and
/// sg-data information from any DistributeLayoutAttr found.
SmallVector<NamedAttribute>
dropSgLayoutAndDataOnAttrs(ArrayRef<NamedAttribute> attrs);

/// Updates the NamedAttribute sequence by dropping inst-data information from
/// any DistributeLayoutAttr found.
SmallVector<NamedAttribute> dropInstDataOnAttrs(ArrayRef<NamedAttribute> attrs);

/// Drops inst-data information from DistributeLayoutAttrs stored as inherent
/// attributes on the operation.
void dropInstDataOnInherentAttrs(Operation *op);

//===----------------------------------------------------------------------===//
// Backward layout inference (result layout -> source layout)
//===----------------------------------------------------------------------===//
//
// The infer*SourceLayout helpers below derive the layout of an operation's
// source operand from the layout of its result. They are the layout rules
// that the per-op propagation functions of the backward layout propagation
// apply; it flows layouts from anchor ops (dpas, store_nd, ...) back to their
// producers.

/// Infers the source layout attribute for a broadcast operation given the
/// result layout attribute, result shape, and source shape.
DistributeLayoutAttr inferBroadcastSourceLayout(DistributeLayoutAttr resLayout,
                                                ArrayRef<int64_t> resShape,
                                                ArrayRef<int64_t> srcShape);

/// Infers the source layout attribute for a reduction operation given the
/// result layout attribute and reduced dims.
DistributeLayoutAttr
inferMultiReductionSourceLayout(DistributeLayoutAttr resLayout,
                                SmallVector<int64_t> reduceDims);

/// Infers the source layout attribute for a reduction operation given the
/// result layout attribute and reduced dims.
DistributeLayoutAttr inferReductionSourceLayout(DistributeLayoutAttr resLayout);

/// Infers the source layout attribute for a transpose operation given the
/// result layout attribute and permutation.
DistributeLayoutAttr inferTransposeSourceLayout(DistributeLayoutAttr resLayout,
                                                ArrayRef<int64_t> permutation);

/// Infers the source layout attribute for a bitcast operation given the
/// result layout attribute, result element type bitwidth, and source element
/// type bitwidth.
DistributeLayoutAttr inferBitCastSourceLayout(DistributeLayoutAttr resLayout,
                                              int resElemTyBitWidth,
                                              int srcElemTyBitWidth);

/// Infers the source layout attribute for an interleave operation given the
/// result layout attribute. Interleave doubles the innermost dimension size.
DistributeLayoutAttr
inferInterleaveSourceLayout(DistributeLayoutAttr resLayout);

/// Infers the source layout attribute for a deinterleave operation given the
/// result layout attribute. Deinterleave halves the innermost dimension size.
DistributeLayoutAttr
inferDeinterleaveSourceLayout(DistributeLayoutAttr resLayout);

/// Infers the source layout attribute for a shape cast operation given the
/// result layout attribute, result shape, and source shape.
DistributeLayoutAttr inferShapeCastSourceLayout(DistributeLayoutAttr resLayout,
                                                ArrayRef<int64_t> resShape,
                                                ArrayRef<int64_t> srcShape);

/// Infers the source layout attribute for an insert strided slice operation
/// given the result layout attribute, result shape, and source shape. Removes
/// leading dimensions from the result layout to match the source shape size.
DistributeLayoutAttr
inferInsertStridedSliceSourceLayout(DistributeLayoutAttr resLayout,
                                    ArrayRef<int64_t> resShape,
                                    ArrayRef<int64_t> srcShape);

/// Infers the source layout attribute for an insert operation.
/// using same logic as inferInsertStridedSliceSourceLayout
DistributeLayoutAttr inferInsertSourceLayout(DistributeLayoutAttr resLayout,
                                             ArrayRef<int64_t> resShape,
                                             ArrayRef<int64_t> srcShape);

/// Infers the source layout attribute for an extract operation. Adds
/// leading dimensions to the source layout to match the source shape size.
DistributeLayoutAttr inferExtractSourceLayout(DistributeLayoutAttr resLayout,
                                              ArrayRef<int64_t> resShape,
                                              ArrayRef<int64_t> srcShape);

/// Infers the source layout attribute for an operand using result layout
/// attribute
DistributeLayoutAttr
inferSourceLayoutFromResultForNonAnchorOp(OpOperand &operand,
                                          DistributeLayoutAttr resLayout);

//===----------------------------------------------------------------------===//
// Forward layout inference (source layout -> result layout)
//===----------------------------------------------------------------------===//
//
// The infer*ResultLayout helpers below are the forward counterparts of the
// infer*SourceLayout helpers above: given the layout of an operation's source
// operand they derive the layout of its result. They are used by the local
// forward-fill step in XeGPUPropagateLayout that assigns layouts to values not
// reached by the backward propagation analysis (e.g. loop-carried values whose
// only consumer is the next iteration).

/// Infers the result layout attribute for a transpose operation given the
/// source layout attribute and permutation. Inverse of
/// inferTransposeSourceLayout.
DistributeLayoutAttr inferTransposeResultLayout(DistributeLayoutAttr srcLayout,
                                                ArrayRef<int64_t> permutation);

/// Infers the result layout attribute for a shape cast operation given the
/// source layout attribute, source shape, and result shape. Inverse of
/// inferShapeCastSourceLayout. Returns nullptr for shape-cast patterns whose
/// forward direction is ambiguous (e.g. unit-dim expansion).
DistributeLayoutAttr inferShapeCastResultLayout(DistributeLayoutAttr srcLayout,
                                                ArrayRef<int64_t> srcShape,
                                                ArrayRef<int64_t> resShape);

/// Infers the result layout attribute for a non-anchor operation from the
/// layouts of its source operands (the forward counterpart of
/// inferSourceLayoutFromResultForNonAnchorOp). `operandLayouts` is indexed by
/// operand number; entries may be null for operands without a known layout.
/// Returns nullptr when no forward rule applies (the result is then left
/// un-laid-out).
DistributeLayoutAttr inferResultLayoutFromSourceForNonAnchorOp(
    Operation *op, ArrayRef<DistributeLayoutAttr> operandLayouts);

/// Note on the `consumerLayout` argument used by the consumer-driven setup* /
/// complete* helpers below:
///
/// Layout propagation visits a producer after its consumers, in one backward
/// scan. The `consumerLayout` passed to these helpers is the layout requested
/// by the nearest consumer, or null if none requests one. They do not pick
/// among or merge several consumers' layouts; an inconsistent consumer is
/// reconciled afterwards by `ResolveLayoutConflicts`, which inserts a
/// `convert_layout` on that edge.

/// Sets up layout for Multi-Reduction operations by creating a SliceAttr for
/// the result.
///
/// This function first attempts to construct a source layout that, when
/// sliced along reduction dimensions, produces a result layout compatible
/// with the consumer's preferred layout. This minimizes data redistribution
/// overhead. The SliceAttr for the result is then created based on the
/// derived source layout and the specified reduction dimensions.
SliceAttr setupMultiReductionResultLayout(LayoutKind layoutKind,
                                          VectorType srcVectorTy,
                                          DistributeLayoutAttr consumerLayout,
                                          SmallVector<int64_t> reductionDims,
                                          int numSg, const uArch::uArch *uArch);

/// Sets up layout for Reduction operations by creating a SliceAttr for the
/// result.
SliceAttr setupReductionResultLayout(LayoutKind layoutKind,
                                     VectorType srcVectorTy,
                                     const uArch::uArch *uArch);

/// Setup the result layout attribute for a bitcast operation based on element
/// type bitwidths. This ensures the source layout can always be derived from
/// the result layout.
///
/// When casting from a narrower to a wider element type (srcElemTyBitWidth <
/// resElemTyBitWidth), the result layout's innermost dimension data sizes
/// (inst_data, lane_data) are scaled up by the bitwidth ratio. This maintains
/// the invariant that the source layout can be recovered by adjusting the
/// result layout based on bitwidth ratio of input vs output.
DistributeLayoutAttr setupBitCastResultLayout(
    LayoutKind layoutKind, VectorType srcVectorTy, VectorType resVectorTy,
    DistributeLayoutAttr consumerLayout, const uArch::uArch *uArch);

/// Sets up the result layout for an interleave operation to ensure the source
/// layout can be safely derived. Interleave doubles the innermost dimension,
/// so the result layout must ensure that laneData is at least 2 (or a multiple
/// of 2), and instData must be divisible by innermostDimLaneLayout * 2.
DistributeLayoutAttr setupInterleaveResultLayout(
    LayoutKind layoutKind, VectorType srcVectorTy, VectorType resVectorTy,
    DistributeLayoutAttr consumerLayout, const uArch::uArch *uArch);

/// Sets up the result layout for a shape cast that splits one source dim into
/// several consecutive result dims, so that the source layout can be safely
/// derived by collapsing each split group.
///
/// Within a group, the leading dims the lanes do not split and the first dim
/// they do split may stay partial. Every dim after that is stretched to full:
/// lane_data becomes dim_size / lane_layout, and inst_data the dim size.
///
/// Example:
///   shape_cast: vector<16x1024xf32> -> vector<16x32x32xf32>
///   Consumer layout: inst_data = [1, 2, 8], lane_layout = [1, 2, 8],
///                    lane_data = [1, 1, 1]
///   Adjusted:        inst_data = [1, 2, 32], lane_layout = [1, 2, 8],
///                    lane_data = [1, 1, 4]
///   The adjusted layout collapses to inst_data = [1, 64],
///   lane_layout = [1, 16], lane_data = [1, 4] on the source, whereas the
///   unadjusted one would have collapsed to a strided inst_data = [1, 16].
///
/// Stretching does not guarantee the result layout is collapsible: collapsing
/// also requires each lane to own one contiguous run of the source dim, which
/// the consumer's lane_layout can rule out. This function checks that
/// restriction on the stretched layout and returns nullptr when it does not
/// hold, rejecting the consumer layout.
///
/// Example of a rejected layout:
///   shape_cast: vector<16x128xf32> -> vector<16x2x4x16xf32>
///   Consumer layout: inst_data = [1, 2, 2, 4], lane_layout = [1, 2, 2, 4],
///                    lane_data = [1, 1, 1, 1]
///   Adjusted:        inst_data = [1, 2, 4, 16], lane_layout = [1, 2, 2, 4],
///                    lane_data = [1, 1, 2, 4]
///   Each lane owns two runs of 4 elements, 16 apart, instead of the 8
///   contiguous source elements the collapsed lane_data = [1, 8] claims.
///
/// At subgroup level, if a group's sg tile is not contiguous in the collapsed
/// source dim, the group's subgroups are moved to its outermost dims; the
/// consumer then receives its layout through a convert_layout.
///
/// Example:
///   shape_cast: vector<32x1024xbf16> -> vector<32x32x32xbf16>
///   Consumer layout: sg_layout = [2, 1, 2], sg_data = [16, 32, 16]
///   Adjusted:        sg_layout = [2, 2, 1], sg_data = [16, 16, 32]
///   The consumer's sg tile 32x16 is not contiguous in the collapsed dim 1024,
///   so it has no source layout. The adjusted sg tile 16x32 is, and collapses
///   to sg_layout = [2, 2], sg_data = [16, 512].
DistributeLayoutAttr
setupShapeCastResultLayout(LayoutKind layoutKind, VectorType srcVectorTy,
                           VectorType resVectorTy,
                           DistributeLayoutAttr consumerLayout);

/// Sets up the result layout for an insert strided slice operation.
/// Creates a result layout for the InstData kind.
DistributeLayoutAttr setupInsertStridedSliceResultLayout(
    LayoutKind layoutKind, VectorType srcVectorTy, VectorType resVectorTy,
    DistributeLayoutAttr consumerLayout, const uArch::uArch *uArch);

/// Sets up the anchor layout for a load gather operation.
/// `contigChunkSize` is the per-lane contiguous run the offsets allow, from
/// the op's `contiguity` attribute (1 when it is absent).
/// Use a default scatter IO layout when `consumerLayout` is absent.
/// `numSg` is needed only for that default in Subgroup mode.
DistributeLayoutAttr setupLoadGatherAnchorLayout(
    LayoutKind layoutKind, VectorType vectorTy, int contigChunkSize,
    DistributeLayoutAttr consumerLayout, int numSg, const uArch::uArch *uArch);

/// Sets up the anchor layout for load matrix operation.
/// Use a default scatter IO layout when `consumerLayout` is absent.
/// `numSg` is needed only for that default in Subgroup mode.
DistributeLayoutAttr setupLoadMatrixAnchorLayout(
    LayoutKind layoutKind, VectorType vectorTy, int contigChunkSize,
    DistributeLayoutAttr consumerLayout, int numSg, const uArch::uArch *uArch);

/// Sets up the anchor layout for a store scatter operation.
/// `contigChunkSize` is the per-lane contiguous run the offsets allow, from
/// the op's `contiguity` attribute (1 when it is absent).
/// `numSg` is only used for Subgroup-kind layouts.
DistributeLayoutAttr setupStoreScatterAnchorLayout(LayoutKind layoutKind,
                                                   VectorType vectorTy,
                                                   int contigChunkSize,
                                                   int numSg,
                                                   const uArch::uArch *uArch);

/// Sets up the anchor layout for a store matrix operation.
/// `numSg` is only used for Subgroup-kind layouts.
DistributeLayoutAttr setupStoreMatrixAnchorLayout(LayoutKind layoutKind,
                                                  VectorType vectorTy,
                                                  int contigChunkSize,
                                                  int numSg,
                                                  const uArch::uArch *uArch);

/// Fills the lane_layout, lane_data and order that `layout` is missing from
/// `reference`, a layout of the same value. Either may be a slice. Returns
/// `layout` unchanged if it already has lane fields, if `reference` has none,
/// or if they do not fit the inst_data of a slice `layout`.
DistributeLayoutAttr completeLaneFieldsFrom(DistributeLayoutAttr layout,
                                            DistributeLayoutAttr reference);

/// If the consumer layout has only inst_data (no lane_layout/lane_data),
/// completes it by running the corresponding scatter-style Lane-kind setup
/// rule with inst_data as the destination shape. The resulting lane info is
/// merged with the consumer's inst_data so downstream setup* paths see a
/// fully-populated layout.
/// Returns the layout unchanged when it is null, has no inst_data, or already
/// carries lane info; returns nullopt when the derived lane factorization does
/// not divide the user's inst_data (an invalid inst_data).
std::optional<DistributeLayoutAttr> completeScatterLoadLaneLayoutFromInstData(
    DistributeLayoutAttr userSpecifiedLayout,
    DistributeLayoutAttr consumerLayout, Type elemTy,
    const xegpu::uArch::LoadGatherInstruction *uArchInstruction,
    const int subgroupSize);

/// Like completeScatterLoadLaneLayoutFromInstData, but for scatter stores
/// (store_scatter / store_matrix). A store is a data sink: lane info is derived
/// purely from inst_data using the uArch's StoreScatter per-lane store width,
/// with no consumer layout to reuse.
std::optional<DistributeLayoutAttr> completeScatterStoreLaneLayoutFromInstData(
    DistributeLayoutAttr specifiedLayout, Type elemTy,
    const xegpu::uArch::StoreScatterInstruction *uArchInstruction,
    const int subgroupSize);

/// Completes a user-provided 2D-block store_nd / prefetch_nd anchor that has
/// only inst_data. These ops are data sinks, so lane info is derived purely
/// from inst_data using the shared BlockIOInstructionInterface; one helper
/// serves both store_nd and prefetch_nd.
std::optional<DistributeLayoutAttr> completeBlockStoreLaneLayoutFromInstData(
    DistributeLayoutAttr specifiedLayout, Type elemTy,
    const xegpu::uArch::BlockIOInstructionInterface *uArchInstruction,
    const int subgroupSize);

/// Like completeBlockStoreLaneLayoutFromInstData, but for load_nd. The consumer
/// layout supplies the transform / transpose / packing properties; the lane
/// factorization is recomputed from inst_data (load-side lane counts differ
/// from the consumer's).
std::optional<DistributeLayoutAttr> completeBlockLoadLaneLayoutFromInstData(
    DistributeLayoutAttr specifiedLayout, DistributeLayoutAttr consumerLayout,
    Type elemTy,
    const xegpu::uArch::BlockIOInstructionInterface *uArchInstruction,
    const int subgroupSize);

/// Sets up the anchor layout for a store_nd operation. StoreNd does not
/// consider a consumer layout (it is a data sink), and picks its layout from
/// uArch block parameters. `numSg` is only used for Subgroup-kind layouts.
/// See setupLoadNdAnchorLayout for `lowLevelAnchorLayout`.
DistributeLayoutAttr
setupStoreNdAnchorLayout(LayoutKind layoutKind, VectorType vectorTy, int numSg,
                         const uArch::uArch *uArch,
                         DistributeLayoutAttr lowLevelAnchorLayout = nullptr);

/// Sets up the anchor layout for a prefetch_nd operation. PrefetchNd has no
/// value result and thus no consumer; it picks its layout from uArch block
/// parameters. `numSg` is only used for Subgroup-kind layouts.
/// See setupLoadNdAnchorLayout for `lowLevelAnchorLayout`.
DistributeLayoutAttr setupPrefetchNdAnchorLayout(
    LayoutKind layoutKind, TensorDescType tdescTy, int numSg,
    const uArch::uArch *uArch,
    DistributeLayoutAttr lowLevelAnchorLayout = nullptr);

/// Sets up the anchor layout for a load_nd operation. LoadNd takes a
/// (downstream) consumer layout and validates it against uArch constraints;
/// when valid, the consumer's `inst_data` / `sg_layout` are honored.
/// Otherwise defaults derived from uArch block parameters are used.
/// Use the block load's default when `consumerLayout` is absent.
/// `boundaryCheck` reports whether the tensor descriptor checks bounds.
/// Try 1D before the consumer if no plain 2D block fits or 2D is unavailable.
/// This fallback is limited to Lane and InstData with `boundaryCheck` false.
/// It requires unit leading dimensions and one byte per lane of sub-byte data.
/// `numSg` is needed only for that default in Subgroup mode.
/// `lowLevelAnchorLayout` carries only levels below `layoutKind` (e.g.
/// inst_data for LayoutKind::Subgroup); an anchor that already has the
/// `layoutKind` level is used as is by propagation and never reaches here.
/// For LayoutKind::Subgroup, the user's inst_data is kept on the consumer's
/// sg_data, or on a grid chosen to fit it if there is no consumer; returns
/// null if sg_data is not a multiple of it, or if the user's order differs from
/// the consumer's.
DistributeLayoutAttr
setupLoadNdAnchorLayout(LayoutKind layoutKind, VectorType vectorTy,
                        bool boundaryCheck, DistributeLayoutAttr consumerLayout,
                        int numSg, const uArch::uArch *uArch,
                        DistributeLayoutAttr lowLevelAnchorLayout = nullptr);

/// Sets up the anchor layouts for a dpas operands (A, B, and C/D).
/// The numSg and consumerLayout (optional) are only used by sg layout creation.
std::optional<std::tuple<DistributeLayoutAttr, DistributeLayoutAttr,
                         DistributeLayoutAttr>>
setupDpasLayout(LayoutKind layoutKind, VectorType aTy, VectorType bTy,
                VectorType cdTy, DistributeLayoutAttr consumerLayout, int numSg,
                const uArch::uArch *uArch);

/// Infers the DPAS A and B anchor layouts from a user-provided C/D anchor, for
/// dpas ops that specify only layout_cd. For `layoutKind`:
///   - Subgroup: A / B reuse the C/D sg_layout and the M / N sg_data, with the
///     K dim broadcast (each subgroup holds the full K extent).
///   - InstData: A / B take the C/D M / N inst_data and the uArch K; the
///     result carries only inst_data (see completeDpasLaneLayoutFromInstData).
///     If C/D has only lane fields, A / B use the default DPAS layouts and the
///     C/D lane layout must be the native one.
/// Returns nullopt if the C/D layout cannot be realized by DPAS.
std::optional<std::pair<DistributeLayoutAttr, DistributeLayoutAttr>>
inferDpasABLayoutsFromCD(LayoutKind layoutKind, DistributeLayoutAttr cdLayout,
                         VectorType aTy, VectorType bTy, VectorType cdTy,
                         const uArch::uArch *uArch);

/// Sets up the anchor layouts for dpas_mx operands (A, B, C/D, A_scale, and
/// B_scale). The numSg and consumerLayout (optional) are only used by sg layout
/// creation. A_scale and B_scale are optional.
std::optional<
    std::tuple<DistributeLayoutAttr, DistributeLayoutAttr, DistributeLayoutAttr,
               DistributeLayoutAttr, DistributeLayoutAttr>>
setupDpasMxLayout(LayoutKind layoutKind, VectorType aTy, VectorType bTy,
                  VectorType cdTy, VectorType aScaleTy, VectorType bScaleTy,
                  DistributeLayoutAttr consumerLayout, int numSg,
                  const uArch::uArch *uArch);

/// Completes user-provided DPAS A/B/C-D anchors that carry only inst_data by
/// filling in lane_layout / lane_data derived from the operand shapes (mirrors
/// the InstData branch of setupDpasLayout). Returns nullopt if the uArch lacks
/// the matmul instruction.
std::optional<std::tuple<DistributeLayoutAttr, DistributeLayoutAttr,
                         DistributeLayoutAttr>>
completeDpasLaneLayoutFromInstData(DistributeLayoutAttr aLayout,
                                   DistributeLayoutAttr bLayout,
                                   DistributeLayoutAttr cdLayout,
                                   VectorType aTy, VectorType bTy,
                                   VectorType cdTy, const uArch::uArch *uArch);

/// Completes a user-provided anchor that has only lane fields with an inst_data
/// that fits them: the largest block `blockIOInstruction` supports, or, for the
/// scatter-style ops (null `blockIOInstruction`), what the lanes hold. If there
/// is none, the whole op becomes one instruction tile. The lane fields are
/// never changed.
DistributeLayoutAttr completeInstDataFromLaneLayout(
    DistributeLayoutAttr layout, ArrayRef<int64_t> dataShape, Type elemTy,
    const xegpu::uArch::BlockIOInstructionInterface *blockIOInstruction);

/// Like completeInstDataFromLaneLayout, but for the DPAS A/B/C-D anchors.
/// Anchors that already have inst_data are kept. Returns nullopt if the uArch
/// supports no matmul on the operand types.
std::optional<std::tuple<DistributeLayoutAttr, DistributeLayoutAttr,
                         DistributeLayoutAttr>>
completeDpasInstDataFromLaneLayout(DistributeLayoutAttr aLayout,
                                   DistributeLayoutAttr bLayout,
                                   DistributeLayoutAttr cdLayout,
                                   VectorType aTy, VectorType bTy,
                                   VectorType cdTy, const uArch::uArch *uArch);

/// Like completeDpasLaneLayoutFromInstData, but for dpas_mx: additionally
/// re-derives the A_scale / B_scale layouts from the completed A / B layouts.
std::optional<
    std::tuple<DistributeLayoutAttr, DistributeLayoutAttr, DistributeLayoutAttr,
               DistributeLayoutAttr, DistributeLayoutAttr>>
completeDpasMxLaneLayoutFromInstData(DistributeLayoutAttr aLayout,
                                     DistributeLayoutAttr bLayout,
                                     DistributeLayoutAttr cdLayout,
                                     VectorType aTy, VectorType bTy,
                                     VectorType cdTy, VectorType aScaleTy,
                                     VectorType bScaleTy,
                                     const uArch::uArch *uArch);

/// Gets the expected layout for a given consumer operand. This will check if
/// the owning operation of the consumer operand is one of the special layout
/// users and determine the expected layout accordingly.
DistributeLayoutAttr getConsumerLayoutAt(OpOperand &operand);

/// Returns true if the vector produced by `op` is cheap to recompute in any
/// layout, i.e. `rematerialize` would succeed: a bounded chain of pure vector
/// generators (`vector.step`, splat `arith.constant`, `vector.create_mask`,
/// scalar `vector.broadcast`) and layout-preserving elementwise ops.
bool isTriviallyRematerializable(Operation *op);

/// Clone a bounded chain of pure vector generators and layout-preserving
/// elementwise ops without layout attributes. Each producer is cloned once,
/// immediately after its original; scalar operands remain shared. Return null
/// if the chain is ineligible, without modifying the IR.
Value rematerialize(OpBuilder &builder, Value value);
} // namespace xegpu
} // namespace mlir

#endif // MLIR_DIALECT_XEGPU_UTILS_XEGPUUTILS_H_
