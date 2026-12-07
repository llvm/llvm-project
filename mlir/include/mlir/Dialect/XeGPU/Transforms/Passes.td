//===-- Passes.td - XeGPU transformation definition file ---*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_XEGPU_TRANSFORMS_PASSES_TD
#define MLIR_DIALECT_XEGPU_TRANSFORMS_PASSES_TD

include "mlir/Pass/PassBase.td"

def XeGPUPropagateLayout : Pass<"xegpu-propagate-layout"> {
  let summary = "Propagate and assign XeGPU layout information";
  let description = [{
    This pass propagates the XeGPU layout information accross ops. Starting
    from a set of anchor operations (e.g. `dpas`, `store_nd`), this will
    propagate the layouts required for their operands to the producers. With
    this propagated layout information, pass will then update op result type
    with the layout information.

    `layout-kind` option values:
    - `inst`
      Propagate the `inst_data` field of the layout attribute. The default is chosen to
       maximize instruction-level granularity so that the user shape can be processed
       with the fewest instructions. For N-D operations, this granularity depends on
       W (width) and H (height) of the instruction shape.
       The B (block) dimension (or array length) is not included in the default
       configuration and must be enabled via a separate optimization pass.

    - `lane`
      Propagate the `lane_layout` and `lane_data` fields of the layout attribute.
      Default values are selected to align with hardware.

    - `subgroup`
      Propagate the `sg_layout` and `sg_data` fields of the layout attribute.
      Default values are selected to align with hardware.
  }];
  let dependentDialects = ["memref::MemRefDialect", "vector::VectorDialect"];
  let options = [Option<
    "printOnly", "print-analysis-only", "bool",
    /*default=*/"false",
    "Print the result of layout propagation analysis and exit.">,
    Option<
    "layoutKind", "layout-kind", "std::string",
    /*default=*/"\"lane\"",
    "Propagate `subgroup` / `inst` / `lane` level of xegpu layouts.">,
    Option<
    "indexBitWidth", "index-bitwidth", "unsigned",
    /*default=*/"64",
    "Vectors of `index` type should also be distributable, inst-data and lower levels need to know the index size.">
  ];
}

def XeGPUWgToSgDistribute : Pass<"xegpu-wg-to-sg-distribute"> {
  let summary = "Transform WorkGroup level XeGPU code to SubGroup level";
  let description = [{
    This transform pass distributes the workgroup level computation to
    multiple subgroups based on the sg_layout and sg_data attributes.
  }];

  let dependentDialects = ["memref::MemRefDialect", "vector::VectorDialect",
                           "arith::ArithDialect", "gpu::GPUDialect",
                           "index::IndexDialect"];
}

def XeGPUBlocking: Pass<"xegpu-blocking"> {
  let summary = "Block XeGPU ops into smaller size.";
  let description = [{
    This pass partitions operations that process large shapes into multiple
    operations on smaller shapes, as specified by the inst_data in the layout
    attribute. This enables each resulting operation to be efficiently mapped
    to a hardware instruction.
  }];
  let dependentDialects = [
      "memref::MemRefDialect", "vector::VectorDialect",
      "index::IndexDialect"];
}

def XeGPUVectorLinearize : Pass<"xegpu-vector-linearize"> {
  let summary = "Linearize n-D vectors to 1-D vectors";
  let description = [{
    This pass linearizes n-D vectors to 1-D vectors for lowering to XeVM.
  }];
  let dependentDialects = ["arith::ArithDialect", "memref::MemRefDialect",
                           "scf::SCFDialect", "ub::UBDialect", "vector::VectorDialect"];
}

def XeGPUPeepHoleOptimizer : Pass<"xegpu-optimize-peephole"> {
  let summary = "Optimize XeGPU block load operations";
  let description = [{
    This pass rewrites XeGPU loadNd operations into more optimal forms
    to improve performance. This includes,
    - Rewriting transpose B loads into more optimal forms to use HW block
      transpose instructions for better performance.
  }];
  let dependentDialects = ["memref::MemRefDialect",
                           "vector::VectorDialect"];
}

def XeGPUInsertPrefetch : Pass<"xegpu-insert-prefetch"> {
  let summary = "Insert prefetch_nd ops for load_nd ops in scf.for loops";
  let description = [{
    For every `scf.for` loop carrying the discardable attribute
    `xegpu.prefetch_distance = N : i64`, this pass prefetches the tiles read by
    the `xegpu.load_nd` ops in the loop body N iterations ahead. A `load_nd` may
    carry its own `xegpu.prefetch_distance` to override the loop's value; a
    distance of 0 disables prefetching for that load.

    For a loop `for %iv = %lb to %ub step %s`, prefetching distance N emits
      - a prologue before the loop prefetching iterations 0 .. N-1, and
      - a prefetch right before the load for iteration `%iv + N * %s`.
    With a static trip count below N, the prologue only prefetches the
    iterations the loop executes, and a load whose distance is not below the
    trip count gets no in-loop prefetch. Without a static trip count, each
    prologue prefetch is guarded by an overflow-safe check that its iteration
    executes, unless the loop is nested in another loop.

    The discardable string attribute `xegpu.prefetch_placement`, on the loop
    or overriding it per load, selects where the in-loop prefetch goes:
    `"before_load"` (the default) or `"loop_top"`, the start of the loop body.

    Load offsets may be computed from the induction variable, from loop
    invariant values, and from scalar integer or index iter_args whose
    yielded value is `iter_arg + invariant`. Loads with any other offset
    dependence are left alone.

    The inserted `prefetch_nd` ops use a fresh `create_nd_tdesc` and carry no
    layout. Layout propagation assigns them a cooperative layout that splits
    the tile across all subgroups. The pass is meant to run at workgroup level,
    before layout propagation. It skips loads whose descriptors have rank
    below two or whose prefetch layout cannot be determined from the Xe target
    and kernel `known_block_size`. It removes the `xegpu.prefetch_distance`
    and `xegpu.prefetch_placement` attributes it consumes.

    In-loop prefetches are not guarded, so the last N iterations prefetch past
    the loop's upper bound. Block prefetches outside the tensor descriptor's
    shape are dropped by hardware.
  }];
  let dependentDialects = ["arith::ArithDialect"];
}

def XeGPUSgToLaneDistribute : Pass<"xegpu-sg-to-lane-distribute"> {
  let summary = "Distribute XeGPU ops to lanes";
  let description = [{
    The pass distributes subgroup level XeGPU ops to lane level XeGPU ops.
  }];
  let dependentDialects = ["memref::MemRefDialect", "vector::VectorDialect",
                           "index::IndexDialect"];
}


#endif // MLIR_DIALECT_XEGPU_TRANSFORMS_PASSES_TD
