# RUN: %PYTHON %s | FileCheck %s

from mlir.ir import *
from mlir.dialects import transform
from mlir.dialects.transform import vector


def run(f):
    with Context(), Location.unknown():
        print("\nTEST:", f.__name__)
        f()
    return f


def run_apply_patterns(f):
    with Context(), Location.unknown():
        module = Module.create()
        with InsertionPoint(module.body):
            sequence = transform.SequenceOp(
                transform.FailurePropagationMode.Propagate,
                [],
                transform.AnyOpType.get(),
            )
            with InsertionPoint(sequence.body):
                apply = transform.ApplyPatternsOp(sequence.bodyTarget)
                with InsertionPoint(apply.patterns):
                    f()
                transform.YieldOp()
        print("\nTEST:", f.__name__)
        print(module)
    return f


@run_apply_patterns
def non_configurable_patterns():
    # CHECK-LABEL: TEST: non_configurable_patterns
    # CHECK: apply_patterns
    # CHECK: transform.apply_patterns.vector.cast_away_vector_leading_one_dim
    vector.ApplyCastAwayVectorLeadingOneDimPatternsOp()
    # CHECK: transform.apply_patterns.vector.rank_reducing_subview_patterns
    vector.ApplyRankReducingSubviewPatternsOp()
    # CHECK: transform.apply_patterns.vector.transfer_permutation_patterns
    vector.ApplyTransferPermutationPatternsOp()
    # CHECK: transform.apply_patterns.vector.lower_broadcast
    vector.ApplyLowerBroadcastPatternsOp()
    # CHECK: transform.apply_patterns.vector.lower_create_mask
    vector.ApplyLowerCreateMaskPatternsOp()
    # CHECK: transform.apply_patterns.vector.lower_masked_transfers
    vector.ApplyLowerMaskedTransfersPatternsOp()
    # CHECK: transform.apply_patterns.vector.materialize_masks
    vector.ApplyMaterializeMasksPatternsOp()
    # CHECK: transform.apply_patterns.vector.lower_outerproduct
    vector.ApplyLowerOuterProductPatternsOp()
    # CHECK: transform.apply_patterns.vector.lower_gather
    vector.ApplyLowerGatherPatternsOp()
    # CHECK: transform.apply_patterns.vector.unroll_from_elements
    vector.ApplyUnrollFromElementsPatternsOp()
    # CHECK: transform.apply_patterns.vector.unroll_to_elements
    vector.ApplyUnrollToElementsPatternsOp()
    # CHECK: transform.apply_patterns.vector.lower_scan
    vector.ApplyLowerScanPatternsOp()
    # CHECK: transform.apply_patterns.vector.lower_shape_cast
    vector.ApplyLowerShapeCastPatternsOp()


@run_apply_patterns
def configurable_patterns():
    # CHECK-LABEL: TEST: configurable_patterns
    # CHECK: apply_patterns
    # CHECK: transform.apply_patterns.vector.lower_transfer
    # CHECK-SAME: max_transfer_rank = 4
    vector.ApplyLowerTransferPatternsOp(max_transfer_rank=4)
    # CHECK: transform.apply_patterns.vector.transfer_to_scf
    # CHECK-SAME: max_transfer_rank = 3
    # CHECK-SAME: full_unroll = true
    vector.ApplyTransferToScfPatternsOp(max_transfer_rank=3, full_unroll=True)
    # CHECK: transform.apply_patterns.vector.flatten_vector_transfer_ops
    # CHECK-SAME: target_vector_bitwidth = 1
    vector.ApplyFlattenVectorTransferOpsPatternsOp(target_vector_bitwidth=1)
    # CHECK: transform.apply_patterns.vector.reduction_to_contract
    # CHECK-SAME: allow_fast_math_flag_loss = false
    vector.ApplyVectorReductionToContractPatternsOp(allow_fast_math_flag_loss=False)


@run_apply_patterns
def enum_configurable_patterns():
    # CHECK: transform.apply_patterns.vector.lower_contraction
    vector.ApplyLowerContractionPatternsOp()
    # CHECK: transform.apply_patterns.vector.lower_contraction
    # CHECK-SAME: lowering_strategy = llvmintr
    vector.ApplyLowerContractionPatternsOp(
        lowering_strategy=vector.VectorContractLowering.LLVMIntr
    )
    # CHECK: transform.apply_patterns.vector.lower_contraction
    # CHECK-SAME: lowering_strategy = parallelarith
    vector.ApplyLowerContractionPatternsOp(
        lowering_strategy=vector.VectorContractLowering.ParallelArith
    )

    # CHECK: transform.apply_patterns.vector.reorder_multi_reduction_dims
    vector.ApplyReorderMultiReductionPatternsOp()
    # CHECK: transform.apply_patterns.vector.reorder_multi_reduction_dims
    # CHECK-SAME: lowering_strategy = innerreduction
    vector.ApplyReorderMultiReductionPatternsOp(
        lowering_strategy=vector.VectorMultiReductionLowering.InnerReduction
    )

    # CHECK: transform.apply_patterns.vector.multi_reduction_flattening
    vector.ApplyMultiReductionFlatteningPatternsOp()
    # CHECK: transform.apply_patterns.vector.multi_reduction_flattening
    # CHECK-SAME: lowering_strategy = innerreduction
    vector.ApplyMultiReductionFlatteningPatternsOp(
        lowering_strategy=vector.VectorMultiReductionLowering.InnerReduction
    )

    # CHECK: transform.apply_patterns.vector.multi_reduction_unrolling
    vector.ApplyMultiReductionUnrollingPatternsOp()
    # CHECK: transform.apply_patterns.vector.multi_reduction_unrolling
    # CHECK-SAME: lowering_strategy = innerreduction
    vector.ApplyMultiReductionUnrollingPatternsOp(
        lowering_strategy=vector.VectorMultiReductionLowering.InnerReduction
    )

    # CHECK: transform.apply_patterns.vector.lower_transpose
    vector.ApplyLowerTransposePatternsOp()
    # CHECK: transform.apply_patterns.vector.lower_transpose
    # This is the default strategy, not printed.
    vector.ApplyLowerTransposePatternsOp(
        lowering_strategy=vector.VectorTransposeLowering.EltWise
    )
    # CHECK: transform.apply_patterns.vector.lower_transpose
    # CHECK-SAME: lowering_strategy = llvmintr
    vector.ApplyLowerTransposePatternsOp(
        lowering_strategy=vector.VectorTransposeLowering.LLVMIntr
    )
    # CHECK: transform.apply_patterns.vector.lower_transpose
    # CHECK-SAME: lowering_strategy = shuffle_1d
    vector.ApplyLowerTransposePatternsOp(
        lowering_strategy=vector.VectorTransposeLowering.Shuffle1D
    )
    # CHECK: transform.apply_patterns.vector.lower_transpose
    # CHECK-SAME: lowering_strategy = shuffle_16x16
    vector.ApplyLowerTransposePatternsOp(
        lowering_strategy=vector.VectorTransposeLowering.Shuffle16x16
    )
    # CHECK: transform.apply_patterns.vector.lower_transpose
    # CHECK-SAME: lowering_strategy = llvmintr
    # CHECK-SAME: avx2_lowering_strategy = true
    vector.ApplyLowerTransposePatternsOp(
        lowering_strategy=vector.VectorTransposeLowering.LLVMIntr,
        avx2_lowering_strategy=True,
    )

    # CHECK: transform.apply_patterns.vector.lower_transpose_to_interleave
    vector.ApplyLowerTransposeToInterleavePatternsOp()

    # CHECK: transform.apply_patterns.vector.split_transfer_full_partial
    vector.ApplySplitTransferFullPartialPatternsOp()
    # CHECK: transform.apply_patterns.vector.split_transfer_full_partial
    # CHECK-SAME: split_transfer_strategy = none
    vector.ApplySplitTransferFullPartialPatternsOp(
        split_transfer_strategy=vector.VectorTransferSplit.None_
    )
    # CHECK: transform.apply_patterns.vector.split_transfer_full_partial
    # CHECK-SAME: split_transfer_strategy = "vector-transfer"
    vector.ApplySplitTransferFullPartialPatternsOp(
        split_transfer_strategy=vector.VectorTransferSplit.VectorTransfer
    )
    # CHECK: transform.apply_patterns.vector.split_transfer_full_partial
    # This is the default mode, not printed.
    vector.ApplySplitTransferFullPartialPatternsOp(
        split_transfer_strategy=vector.VectorTransferSplit.MemRefCopy
    )
    # CHECK: transform.apply_patterns.vector.split_transfer_full_partial
    # CHECK-SAME: split_transfer_strategy = "force-in-bounds"
    vector.ApplySplitTransferFullPartialPatternsOp(
        split_transfer_strategy=vector.VectorTransferSplit.ForceInBounds
    )


# CHECK-LABEL: TEST: linearize_conversion_patterns
@run
def linearize_conversion_patterns():
    sequence = transform.SequenceOp(
        transform.FailurePropagationMode.Propagate,
        [],
        transform.AnyOpType.get(),
    )
    with InsertionPoint(sequence.body):
        apply = transform.ApplyConversionPatternsOp(
            sequence.bodyTarget, 1, partial_conversion=True
        )
        with InsertionPoint(apply.patterns.blocks.append()):
            vector.ApplyVectorLinearizeConversionPatternsOp(
                shuffle_like_ops=True, target_vector_bitwidth=128
            )
        with InsertionPoint(apply.default_type_converter_region[0].blocks.append()):
            vector.VectorLinearizeTypeConverterOp()
        transform.YieldOp()
    # CHECK: apply_conversion_patterns to
    # CHECK-NEXT: transform.apply_conversion_patterns.vector.linearize
    # CHECK-SAME: shuffle_like_ops = true
    # CHECK-SAME: target_vector_bitwidth = 128
    # CHECK-NEXT: } with type_converter {
    # CHECK-NEXT: transform.apply_conversion_patterns.vector.linearize_type_converter
    # CHECK-NEXT: } <partial_conversion>
    print(sequence)
