//===- VectorTransformOps.td - Vector transform ops --------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef VECTOR_TRANSFORM_OPS
#define VECTOR_TRANSFORM_OPS

include "mlir/Dialect/Transform/IR/TransformDialect.td"
include "mlir/Dialect/Transform/Interfaces/TransformInterfaces.td"
include "mlir/Dialect/Vector/Transforms/VectorTransformsBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/IR/OpBase.td"
include "mlir/Dialect/Transform/IR/TransformTypes.td"

def ApplyVectorToLLVMConversionPatternsOp : Op<Transform_Dialect,
    "apply_conversion_patterns.vector.vector_to_llvm",
    [DeclareOpInterfaceMethods<ConversionPatternDescriptorOpInterface,
                               ["verifyTypeConverter"]>]> {
  let description = [{
    Collects patterns that convert vector dialect ops to LLVM dialect ops. These
    patterns require an "LLVMTypeConverter".

    The patterns can be customized as follows:
    - `reassociate_fp_reductions`: Allows LLVM to reassociate floating-point
      reductions for speed.
    - `force_32bit_vector_indices`: Allows the compiler to assume that vector
      indices fit in 32-bit if that yields faster code.
  }];

  let arguments = (ins
      DefaultValuedAttr<BoolAttr, "false">:$reassociate_fp_reductions,
      DefaultValuedAttr<BoolAttr, "true">:$force_32bit_vector_indices,
      DefaultValuedAttr<BoolAttr, "false">:$use_vector_alignment);
  let assemblyFormat = [{
    oilist (`reassociate_fp_reductions` `=` $reassociate_fp_reductions
          | `force_32bit_vector_indices` `=` $force_32bit_vector_indices
          | `use_vector_alignment` `=` $use_vector_alignment)
    attr-dict
  }];
}

def ApplyVectorLinearizeConversionPatternsOp : Op<Transform_Dialect,
    "apply_conversion_patterns.vector.linearize",
    [DeclareOpInterfaceMethods<ConversionPatternDescriptorOpInterface,
                               ["populateConversionTargetRules",
                                "verifyTypeConverter"]>]> {
  let description = [{
    Collects patterns for ND vector (n >= 2) vector linearization.
    
    These patterns require the type converter built by the corresponding
    linearize type converter op.

    The patterns can be customized as follows:
    - `shuffle_like_ops`: Linearizes ND vector ops into 1D vector shuffles.
    - `target_vector_bitwidth`: If set, ops whose inner-most vector dimension
      is at least this many bits wide are not linearized.
  }];

  let arguments = (ins
      DefaultValuedAttr<BoolAttr, "false">:$shuffle_like_ops,
      OptionalAttr<ConfinedAttr<I64Attr, [IntNonNegative]>>:$target_vector_bitwidth);
  let assemblyFormat = [{
    oilist (`shuffle_like_ops` `=` $shuffle_like_ops
          | `target_vector_bitwidth` `=` $target_vector_bitwidth)
    attr-dict
  }];
}

def VectorLinearizeTypeConverterOp : Op<Transform_Dialect,
    "apply_conversion_patterns.vector.linearize_type_converter",
    [DeclareOpInterfaceMethods<TypeConverterBuilderOpInterface,
                               ["getTypeConverter",
                                "getTypeConverterType"]>]> {
  let description = [{
    Builds a type converter that controls which ND (n >= 2) vector types are
    linearized into 1D forms, and materializes conversions.
  }];

  let assemblyFormat = "attr-dict";
}


def ApplyCastAwayVectorLeadingOneDimPatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.cast_away_vector_leading_one_dim",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Collect a set of leading one dimension removal patterns.

    These patterns insert vector.shape_cast to remove leading one dimensions
    to expose more canonical forms of read/write/insert/extract operations.
    With them, there are more chances that we can cancel out extract-insert
    pairs or forward write-read pairs.
  }];

  let assemblyFormat = "attr-dict";
}

def ApplyRankReducingSubviewPatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.rank_reducing_subview_patterns",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Apply opt-in vector transfer permutation patterns that include:
      - TransferReadDropUnitDimsPattern
      - TransferWriteDropUnitDimsPattern

    These patterns have the effect of rewriting a vector.transfer with unit
    dimensions into a rank-reduced version thanks to subview operations.
    This is complemented by shape_cast folding patterns.
  }];

  let assemblyFormat = "attr-dict";
}

def ApplyDropUnitDimWithShapeCastPatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.drop_unit_dims_with_shape_cast",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
     Apply vector patterns to fold unit dims with vector.shape_cast Ops:
      - DropUnitDimFromElementwiseOps
      - DropUnitDimsFromScfForOp
      - DropUnitDimsFromTransposeOp

    Excludes patterns for vector.transfer Ops. This is complemented by
    shape_cast folding patterns.
  }];

  let assemblyFormat = "attr-dict";
}

def ApplyDropInnerMostUnitDimsFromXferOpsPatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.drop_inner_most_unit_dims_from_xfer_ops",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Apply vector patterns to drop the inner most unit dims from
    vector.transfer_read and vector.transfer_write Ops by taking a subview (via
    memref.subview) of the original source/destination MemRef. Since it
    requires the input/ouptu to be MemRefs, this Op is only helpful
    past-bufferization.
  }];

  let assemblyFormat = "attr-dict";
}

def ApplyTransferPermutationPatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.transfer_permutation_patterns",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Apply opt-in vector transfer permutation patterns that include:
      - TransferReadPermutationLowering
      - TransferWritePermutationLowering
      - TransferOpReduceRank
      - TransferWriteNonPermutationLowering

    These patterns have the effect of rewriting a vector.transfer with an
    arbitrary permutation_map to a vector.transfer with a permutation_map that
    is a minor identity followed by a vector.transpose.

    In other words, this makes the vector.transfer contiguous on the most minor
    dimensions and materializes the permutation_map as a vector.transpose.
  }];

  let assemblyFormat = "attr-dict";
}

def ApplyLowerBitCastPatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.lower_bitcast",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Indicates that vector bitcast operations should be lowered to
    finer-grained vector primitives.

    This is usally a late step that is run after bufferization as part of the
    process of lowering to e.g. LLVM or NVVM.
  }];

  let assemblyFormat = "attr-dict";
}

def ApplyLowerBroadcastPatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.lower_broadcast",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Indicates that vector broadcast operations should be lowered to
    finer-grained vector primitives.

    This is usally a late step that is run after bufferization as part of the
    process of lowering to e.g. LLVM or NVVM.
  }];

  let assemblyFormat = "attr-dict";
}

def ApplyLowerContractionPatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.lower_contraction",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Indicates that vector contraction-like operations should be lowered to
    finer-grained vector primitives.

    This is usually a late step that is run after bufferization as part of the
    process of lowering to e.g. LLVM or NVVM.
  }];

  let arguments = (ins DefaultValuedAttr<VectorContractLoweringAttr,
      "vector::VectorContractLowering::OuterProduct">:$lowering_strategy
  );
  let assemblyFormat = [{
    (`lowering_strategy` `=` $lowering_strategy^)? attr-dict
  }];
}

def ApplyRemoveMasksFromComputeOpsPatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.remove_masks_from_compute_ops",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Apply patterns to remove masks from compute/arithmetic Ops, e.g.
    `vector.contract`.
    This operation is intended to be used when targeting ISA (or extensions)
    for which arithmetic operations (e.g. FMLA) are mask-free. In those cases
    one would normally rely on memory operations (e.g. read/write) to be
    masked. Callers must ensure that executing previously masked-off lanes
    preserves observable results.
  }];

  let assemblyFormat = "attr-dict";
}

def ApplyLowerCreateMaskPatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.lower_create_mask",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Indicates that vector.create_mask and vector.constant_mask operations
    should be lowered to finer-grained vector primitives.

    This is usually a late step that is run after bufferization as part of the
    process of lowering to e.g. LLVM or NVVM.
  }];

  let assemblyFormat = "attr-dict";
}

def ApplyLowerMaskedTransfersPatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.lower_masked_transfers",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Apply opt-in patterns that lower vector.mask operations surrounding
    side-effecting ops:
      - MaskedTransferReadOpPattern
      - MaskedTransferWriteOpPattern
      - MaskedGatherOpPattern

    This is usually a late step that is run after bufferization as part of the
    process of lowering to e.g. LLVM or NVVM.
  }];

  let assemblyFormat = "attr-dict";
}

def ApplyMaterializeMasksPatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.materialize_masks",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Indicates that mask operations should be lowered to fine-grained arithemtic
    operations.

    This is usually the last step that is run after bufferization as part of the
    process of lowering to e.g. LLVM or NVVM.
  }];

  let assemblyFormat = "attr-dict";
}

def ApplyReorderMultiReductionPatternsOp: Op<Transform_Dialect,
    "apply_patterns.vector.reorder_multi_reduction_dims",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Indicates that vector multi_reduction-like operations should be
    transformed such that all reduction dimensions become innermost or
    outermost, depending on `lowering_strategy`.

    This populates the patterns from
    `populateVectorMultiReductionReorderPatterns`, i.e.:
    * `InnerOuterDimReductionConversion`
  }];

  let arguments = (ins DefaultValuedAttr<VectorMultiReductionLoweringAttr,
      "vector::VectorMultiReductionLowering::InnerParallel">:$lowering_strategy
  );

  let assemblyFormat = [{
    (`lowering_strategy` `=` $lowering_strategy^)? attr-dict
  }];
}

def ApplyMultiReductionFlatteningPatternsOp: Op<Transform_Dialect,
    "apply_patterns.vector.multi_reduction_flattening",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Indicates that vector multi_reduction operations should be flattened from
    more than 2-D to 2-D.
  }];

  let arguments = (ins DefaultValuedAttr<VectorMultiReductionLoweringAttr,
      "vector::VectorMultiReductionLowering::InnerParallel">:$lowering_strategy
  );

  let assemblyFormat = [{
    (`lowering_strategy` `=` $lowering_strategy^)? attr-dict
  }];
}

def ApplyMultiReductionUnrollingPatternsOp: Op<Transform_Dialect,
    "apply_patterns.vector.multi_reduction_unrolling",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Indicates that vector multi_reduction operations should be unrolled.
    1-D multi_reductions are converted directly to vector.reduction.
    2-D multi_reductions are unrolled into either a sequence of
    vector.reduction ops (innerreduction) or element-wise arith ops
    (innerparallel).

    This populates the patterns from
    `populateVectorMultiReductionUnrollingPatterns`, i.e.:
    * `OneDimMultiReductionToReduction`
    * `TwoDimMultiReductionToReduction` (innerreduction)
    * `TwoDimMultiReductionToElementWise` (innerparallel)
  }];

  let arguments = (ins DefaultValuedAttr<VectorMultiReductionLoweringAttr,
      "vector::VectorMultiReductionLowering::InnerParallel">:$lowering_strategy
  );

  let assemblyFormat = [{
    (`lowering_strategy` `=` $lowering_strategy^)? attr-dict
  }];
}

def ApplyLowerOuterProductPatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.lower_outerproduct",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Indicates that the vector outerproduct operations should be lowered to
    finer-grained vector primitives.

    This is usually a late step that is run after bufferization as part of the
    process of lowering to e.g. LLVM or NVVM.
  }];

  let assemblyFormat = "attr-dict";
}

def ApplyLowerGatherPatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.lower_gather",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Indicates that vector.gather operations should be lowered to
    finer-grained vector primitives.
  }];

  let assemblyFormat = "attr-dict";
}

def ApplyUnrollFromElementsPatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.unroll_from_elements",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Indicates that vector from_elements operations should be unrolled
    along the outermost dimension.
  }];

  let assemblyFormat = "attr-dict";
}

def ApplyUnrollContractPatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.unroll_contract",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Apply unroll patterns for `vector.contract` using the given shapes as the
    target shape. If no `vector.contract` Op is present in the target block, no
    unrolling takes place.

    This op assumes that the target `vector.contract` Op models a matrix
    multiplication. Generalising this Op to other cases is left as a TODO.
  }];

  let arguments = (ins I64Attr:$m,
                       I64Attr:$n,
                       I64Attr:$k);

  let assemblyFormat = [{
    `[` $m `,` $n `,` $k `]` attr-dict
  }];
}

def ApplyUnrollToElementsPatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.unroll_to_elements",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Indicates that vector to_elements operations should be unrolled
    along the outermost dimension.
  }];

  let assemblyFormat = "attr-dict";
}

def ApplyLowerScanPatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.lower_scan",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Indicates that vector.scan operations should be lowered to
    finer-grained vector primitives.
  }];

  let assemblyFormat = "attr-dict";
}

def ApplyLowerShapeCastPatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.lower_shape_cast",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Indicates that vector shape_cast operations should be lowered to
    finer-grained vector primitives.

    This is usually a late step that is run after bufferization as part of the
    process of lowering to e.g. LLVM or NVVM.
  }];

  let assemblyFormat = "attr-dict";
}

def ApplyLowerStepPatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.lower_step",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Indicates that vector.step operations should be lowered to finer-grained
    vector primitives.

    `index_bitwidth` is the bitwidth used to materialize `index`-typed steps; a
    bitwidth of 0 leaves them untouched (e.g. to defer to a later, target-aware
    lowering). It must not exceed the index storage bitwidth. Integer-typed
    steps are unaffected by this option.
  }];

  let arguments = (ins I64Attr:$index_bitwidth);

  let assemblyFormat = [{
    `index_bitwidth` `=` $index_bitwidth attr-dict
  }];
}

def ApplyLowerTransferPatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.lower_transfer",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Indicates that vector transfer operations should be lowered to finer-grained
    vector primitives.

    This is usually a late step that is run after bufferization as part of the
    process of lowering to e.g. LLVM or NVVM.
  }];

  let arguments = (ins DefaultValuedAttr<I64Attr, "1">:$max_transfer_rank);

  let assemblyFormat = [{
    (`max_transfer_rank` `=` $max_transfer_rank^)? attr-dict
  }];
}

def ApplyLowerTransposePatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.lower_transpose",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Indicates that vector transpose-like operations should be lowered to
    finer-grained vector primitives.

    This is usually a late step that is run after bufferization as part of the
    process of lowering to e.g. LLVM or NVVM.
  }];

  let arguments = (ins
     DefaultValuedAttr<VectorTransposeLoweringAttr,
       "vector::VectorTransposeLowering::EltWise">:$lowering_strategy,
     DefaultValuedAttr<BoolAttr, "false">:$avx2_lowering_strategy
  );

  let assemblyFormat = [{
    oilist (
      `lowering_strategy` `=` $lowering_strategy
      | `avx2_lowering_strategy` `=` $avx2_lowering_strategy
    ) attr-dict
  }];
}

def ApplyLowerTransposeToInterleavePatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.lower_transpose_to_interleave",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Collects patterns that lower fixed-size rank-2 `vector.transpose`
    operations to fixed-size `vector.interleave` or `vector.deinterleave`
    operations. One of the transposed dimensions must be exactly 2.
  }];
  let assemblyFormat = "attr-dict";
}

def ApplyLowerInterleavePatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.lower_interleave",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Indicates that vector interleave operations should be lowered to
    finer-grained vector primitives.

    This is usally a late step that is run after bufferization as part of the
    process of lowering to e.g. LLVM or NVVM.
  }];

  let assemblyFormat = "attr-dict";
}

def ApplyInterleaveAndDeinterleaveToShufflePatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.interleave_and_deinterleave_to_shuffle",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Indicates that 1D vector interleave and deinterleave operations should be
    rewritten as vector shuffle operations.

    This is motivated by some current codegen backends not handling vector
    interleave and deinterleave operations.
  }];

  let assemblyFormat = "attr-dict";
}

def ApplyRewriteNarrowTypePatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.rewrite_narrow_types",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Indicates that vector narrow rewrite operations should be applied.

    This is usually a late step that is run after bufferization as part of the
    process of lowering to e.g. LLVM or NVVM.

    Warning: these patterns currently only work for little endian targets.
  }];

  let assemblyFormat = "attr-dict";
}

def ApplySplitTransferFullPartialPatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.split_transfer_full_partial",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Indicates that vector transfer operations should be split to full and
    partial parts.

    This is usually a late step that is run after bufferization as part of the
    process of lowering to e.g. LLVM or NVVM.
  }];

  let arguments = (ins
     DefaultValuedAttr<VectorTransferSplitAttr,
       "vector::VectorTransferSplit::MemRefCopy">:$split_transfer_strategy
  );

  let assemblyFormat = [{
    (`split_transfer_strategy` `=` $split_transfer_strategy^)? attr-dict
  }];
}

def ApplyTransferToScfPatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.transfer_to_scf",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Indicates that vector transfer operations should be rewritten with scf.for
    loops over finer-grained vector primitives.

    This is usually a late step that is run after bufferization as part of the
    process of lowering to e.g. LLVM or NVVM.
  }];

  let arguments = (ins
     DefaultValuedAttr<I64Attr, "1">:$max_transfer_rank,
     DefaultValuedAttr<BoolAttr, "false">:$full_unroll
  );

  let assemblyFormat = [{
    oilist (
        `max_transfer_rank` `=` $max_transfer_rank
      | `full_unroll` `=` $full_unroll
    ) attr-dict
  }];
}

def ApplyFoldArithExtensionPatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.fold_arith_extension",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Collect a set of patterns that fold arithmetic extension on floating point
    into vector contract for the backends with native support.
  }];

  let assemblyFormat = "attr-dict";
}

def ApplyFoldElementwiseToVectorPatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.elementwise_to_vector",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Collect a set of patterns that fold elementwise op on vectors to the vector
    dialect.
  }];

  let assemblyFormat = "attr-dict";
}

def ApplyVectorReductionToContractPatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.reduction_to_contract",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Apply opt-in patterns that convert reductions to contract:
      - MultiReduceToContract
      - CombineContractBroadcast
      - CombineContractABTranspose
      - CombineContractResultTranspose
      - ReorderElementwiseOpsOnTranspose
      - ReorderElementwiseOpsOnBroadcast
      - ReorderCastOpsOnBroadcast

    These patterns have the effect of rewriting a vector.multi_reduce into a
    vector.contract.

    The new contract keeps only the fast-math flags that both the multiply and
    the reduction carry. With `allow_fast_math_flag_loss = false`, a multiply
    and a reduction whose flags differ are not rewritten, so no flag is lost.
  }];

  let arguments = (ins
     DefaultValuedAttr<BoolAttr, "true">:$allow_fast_math_flag_loss
  );

  let assemblyFormat = [{
    oilist (
      `allow_fast_math_flag_loss` `=` $allow_fast_math_flag_loss
    ) attr-dict
  }];
}

def ApplySinkVectorPatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.sink_ops",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Patterns that remove redundant Vector Ops by re-ordering them with
    e.g. elementwise Ops.

    Example:
    ```
    %at = vector.transpose %a, [1, 0]: vector<4x2xf32> to vector<2x4xf32>
    %bt = vector.transpose %b, [1, 0]: vector<4x2xf32> to vector<2x4xf32>
    %r = arith.addf %at, %bt : vector<2x4xf32>
    ```
    gets converted to:
    ```
    %0 = arith.addf %a, %b : vector<4x2xf32>
    %r = vector.transpose %0, [1, 0] : vector<2x4xf32>
    ```
    At the moment, these patterns are limited to vector.broadcast,
    vector.transpose and vector.extract.
  }];

  let assemblyFormat = "attr-dict";
}

def ApplySinkVectorMemPatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.sink_mem_ops",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Patterns that replace redundant Vector Ops (followed by
    `vector.load`/`vector.store`) with either vector.load/vector.store or
    `memref.load`/`memref.store`. Currently limited to 1-element vectors.

    Example:
    ```
    vector.load %arg0[%arg1] : memref<?xf32>, vector<4xf32>
    vector.extract %0[1] : f32 from vector<4xf32>
    ```
    Gets converted to:
    ```
    %c1 = arith.constant 1 : index
    %0 = arith.addi %arg1, %c1 overflow<nsw> : index
    %1 = memref.load %arg0[%0] : memref<?xf32>
    ```
  }];

  let assemblyFormat = "attr-dict";
}

def ApplyFlattenVectorTransferOpsPatternsOp : Op<Transform_Dialect,
    "apply_patterns.vector.flatten_vector_transfer_ops",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Collect patterns to rewrite contiguous row-major vector.transfer_read or 
    vector.transfer_write operations to a 1D operation.
  }];

  let arguments = (ins
  DefaultValuedAttr<UI32Attr,
    "std::numeric_limits<unsigned>::max()">:$target_vector_bitwidth
  );

  let assemblyFormat = [{
    (`target_vector_bitwidth` `=` $target_vector_bitwidth^)? attr-dict
  }];
}

#endif // VECTOR_TRANSFORM_OPS
