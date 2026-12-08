//===- X86TransformOps.td - X86 transform ops --------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef X86_TRANSFORM_OPS
#define X86_TRANSFORM_OPS

include "mlir/Dialect/Transform/IR/TransformDialect.td"
include "mlir/Dialect/Transform/Interfaces/TransformInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/IR/OpBase.td"
include "mlir/Dialect/Transform/IR/TransformAttrs.td"
include "mlir/Dialect/Transform/IR/TransformTypes.td"
include "mlir/IR/RegionKindInterface.td"

def ApplyVectorContractToFMAPatternsOp : Op<Transform_Dialect,
    "apply_patterns.x86.vector_contract_to_fma",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Collect patterns to lower a F32 type vector.contract operation to a FMA.
  }];
  
  let assemblyFormat = "attr-dict";
}

def ApplyVectorContractToPackedTypeDotProductPatternsOp : Op<Transform_Dialect,
    "apply_patterns.x86.vector_contract_to_packed_type_dot_product",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Collect patterns to lower a BF16/Int8 type vector.contract operation 
	to a BF16/Int8 dot-product.
  }];

  let assemblyFormat = "attr-dict";
}

def ApplyVectorContract16BitFPToFMAPatternsOp : Op<Transform_Dialect,
    "apply_patterns.x86.vector_contract_16bit_fp_to_fma",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Collect patterns to lower a BF16/F16 type vector.contract operation
        to a FMA via emulation lowering using BF16/F16 packed operations.

    With `bf16_fallback`, BF16 operands are instead up-converted to F32 with
    integer bit operations, for targets without AVX2_BF16 ops. This also
    accepts 16-wide contractions for AVX512 targets.
  }];

  let arguments = (ins UnitAttr:$fallback);
  let assemblyFormat = "(`bf16_fallback` $fallback^)? attr-dict";
}

def ApplySinkVectorProducerOpsPatternsOp : Op<Transform_Dialect,
    "apply_patterns.x86.sink_vector_producer_ops",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Collect patterns to sink vector producer operations forward in a block to 
         place them immediately before their first use.
  }];

  let assemblyFormat = "attr-dict";
}

def ApplyShuffleVectorFMAOpsPatternsOp : Op<Transform_Dialect,
    "apply_patterns.x86.shuffle_vector_fma_ops",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Collect patterns to shuffle FMAs with x86 operations as operands 
    such that FMAs are grouped with respect to odd/even packed index.
  }];

  let assemblyFormat = "attr-dict";
}

def ApplyVectorContractToAMXDotProductPatternsOp : Op<Transform_Dialect,
    "apply_patterns.x86.vector_contract_to_amx_dot_product",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Collect patterns to lower a BF16/Int8 type vector.contract operation 
	to a BF16/Int8 AMX tiled dot-product.
  }];

  let assemblyFormat = "attr-dict";
}

def ApplyMoveAccumulatorForContractLoopPatternsOp : Op<Transform_Dialect,
    "apply_patterns.x86.move_accumulator_for_contract_loop",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
         Rewrites an additive vector contraction by zeroing the accumulator input
         and materializing the accumulation as a separate add after the contraction.
  }];

  let assemblyFormat = "attr-dict";
}

def ApplyPrepareVectorContractLoopsPatternsOp : Op<Transform_Dialect,
    "apply_patterns.x86.prepare_vector_contract_loops",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Apply patterns that rewrite bf16 and i8 matmul loops to contract packed
    VNNI operands directly, avoiding RHS unpacking. Supported unpacking uses
    shape casts and transposes, or split-and-join sequences. Splits may use
    deinterleave (binary) or transpose/extract (any width dividing the VNNI
    factor); joins may use interleave (binary) or slice inserts (any width
    dividing the VNNI factor).
  }];

  let assemblyFormat = "attr-dict";
}

def ApplyVectorContractMultiLevelUnrollForAMXPatternsOp : Op<Transform_Dialect,
    "apply_patterns.x86.vector_contract_multi_level_unroll_for_amx",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Collect patterns that tile and unroll contractions in order to prepare them
    for the AMX nanokernel lowerings.
  }];

  let assemblyFormat = "attr-dict";
}

def ApplyMathRsqrtApproximationPatternsOp : Op<Transform_Dialect,
    "apply_patterns.x86.math_rsqrt_approximation",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Collect patterns that approximate vectorized f32 `math.rsqrt` operations
    using the AVX `vrsqrtps` instruction (`x86.avx.rsqrt`) followed by one
    Newton-Raphson step. The inner vector dimension must be a multiple of 8.
  }];

  let assemblyFormat = "attr-dict";
}

def ApplyVectorContractToACEOuterProductPatternsOp : Op<Transform_Dialect,
    "apply_patterns.x86.vector_contract_to_ace_outer_product",
    [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let description = [{
    Collect patterns to lower a BF16/F8/Int8 type vector.contract operation
        to a BF16/F8/Int8 ACE tiled outer-product.
  }];

  let assemblyFormat = "attr-dict";
}

#endif // X86_TRANSFORM_OPS
