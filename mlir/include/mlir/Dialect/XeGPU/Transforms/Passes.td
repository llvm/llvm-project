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

class XeGPUPass<string passArg, string operation = "">
    : Pass<passArg, operation> {
  let cppNamespace = "::mlir::xegpu";
}

def XeGPUPropagateLayout : XeGPUPass<"xegpu-propagate-layout"> {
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

def XeGPUWgToSgDistribute : XeGPUPass<"xegpu-wg-to-sg-distribute"> {
  let summary = "Transform WorkGroup level XeGPU code to SubGroup level";
  let description = [{
    This transform pass distributes the workgroup level computation to
    multiple subgroups based on the sg_layout and sg_data attributes.
  }];

  let dependentDialects = ["memref::MemRefDialect", "vector::VectorDialect",
                           "arith::ArithDialect", "gpu::GPUDialect",
                           "index::IndexDialect"];
}

def XeGPUBlocking: XeGPUPass<"xegpu-blocking"> {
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

def XeGPUVectorLinearize : XeGPUPass<"xegpu-vector-linearize"> {
  let summary = "Linearize n-D vectors to 1-D vectors";
  let description = [{
    This pass linearizes n-D vectors to 1-D vectors for lowering to XeVM.
  }];
  let dependentDialects = ["arith::ArithDialect", "memref::MemRefDialect",
                           "scf::SCFDialect", "tensor::TensorDialect",
                           "ub::UBDialect", "vector::VectorDialect"];
}

def XeGPUPeepHoleOptimizer : XeGPUPass<"xegpu-optimize-peephole"> {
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

def XeGPUInsertPrefetch : XeGPUPass<"xegpu-insert-prefetch"> {
  let summary = "Insert prefetch_nd ops for load_nd ops in scf.for loops";
  let description = [{
    For every `scf.for` loop carrying the discardable attribute
    `xegpu.prefetch = #xegpu.prefetch_policy<distance = N>`, this pass
    prefetches the tiles read by the `xegpu.load_nd` ops in the loop body N
    iterations ahead. A `load_nd` may carry its own `xegpu.prefetch` to
    override individual fields of the loop's policy; a distance of 0 disables
    prefetching for that load. If neither sets a distance, it is 1. See
    `#xegpu.prefetch_policy` for the fields.

    For a loop `for %iv = %lb to %ub step %s`, prefetching distance N emits
      - a prologue before the loop prefetching iterations 0 .. N-1, and
      - an in-loop prefetch for iteration `%iv + N * %s`, right before the
        load (`placement = near_load`, the default) or at the start of the
        loop body (`placement = loop_start`). Loop-start prefetches keep the
        program order of their loads.
    If the static trip count is at most N, prefetch only the live iterations
    in the prologue. If the trip count is unknown, emit the prologue without
    runtime checks.

    Load offsets may be computed from the induction variable, from loop
    invariant values, and from scalar integer or index iter_args whose
    yielded value is `iter_arg + invariant`. Loads with any other offset
    dependence are left alone.

    The inserted `prefetch_nd` ops use a fresh `create_nd_tdesc`. They carry
    the `layout` of the load's policy, if any, independent of the load's own
    layout. That layout may distribute the tile over at most the subgroups
    that execute the load: the kernel's subgroups, or those of an enclosing
    `sg_id_range`. If it covers fewer, only the first of them issue the
    prefetches, inside an `scf.if` with a matching `sg_id_range`.
    Without one, layout propagation assigns the prefetches a cooperative
    layout that splits the tile across all subgroups. The pass is meant to run
    at workgroup level, before layout propagation. It skips loads whose
    descriptors have rank below two or whose prefetch layout cannot be
    determined from the Xe target and kernel `known_block_size`.

    Loads that only inherit the loop's policy are skipped silently when they
    cannot be prefetched. A load whose own policy sets `distance` or `layout`
    is an error in that case. The pass removes the `xegpu.prefetch`
    attributes it consumes.

    In-loop prefetches may go past the loop's upper bound. No guard is
    emitted: block prefetches outside the tensor descriptor's shape are
    dropped by hardware.

    The policy only tunes prefetches derived from a load: they read the load's
    descriptor at the load's offsets for a later iteration, guarded only by
    the subgroup id when the policy layout covers fewer subgroups. Prefetches
    through a different view of the data, under other conditions such as a
    bound on the prefetched iteration, or at another point in the loop body
    should be written as explicit `xegpu.prefetch_nd` ops.
  }];
  let dependentDialects = ["arith::ArithDialect"];
}

def XeGPUSgToLaneDistribute : XeGPUPass<"xegpu-sg-to-lane-distribute"> {
  let summary = "Distribute XeGPU ops to lanes";
  let description = [{
    The pass distributes subgroup level XeGPU ops to lane level XeGPU ops.
  }];
  let dependentDialects = ["memref::MemRefDialect", "vector::VectorDialect",
                           "index::IndexDialect"];
}

#endif // MLIR_DIALECT_XEGPU_TRANSFORMS_PASSES_TD
