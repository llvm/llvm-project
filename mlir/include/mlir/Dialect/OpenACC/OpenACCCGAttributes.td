//===- OpenACCCGAttributes.td - OpenACC codegen attributes *- tablegen -*-===//
//
// Part of the MLIR Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Defines OpenACC codegen attributes (GPU parallel dimensions used for
// privatization, barrier management, and loop work-sharing, active
// parallel dimensions for predication analysis, and loop chunk size).
//
//===----------------------------------------------------------------------===//

#ifndef OPENACCCG_ATTRIBUTES
#define OPENACCCG_ATTRIBUTES

include "mlir/Dialect/GPU/IR/CompilationAttrInterfaces.td"

def OpenACC_GPUParallelDimAttr : OpenACC_Attr<"GPUParallelDim", "par_dim"> {
  let summary = "GPU parallel dimension for use in OpenACC parallelism assignment.";
  let description = [{
    Identifies a single GPU parallel dimension. Used for privatization scope,
    barrier placement, and loop work-sharing in OpenACC codegen.
  }];
  let parameters = (ins "::mlir::IntegerAttr":$value);
  let extraClassDeclaration = [{
    // GPU dimension predicates
    bool isSeq() const;
    bool isThreadX() const;
    bool isThreadY() const;
    bool isThreadZ() const;
    bool isBlockX() const;
    bool isBlockY() const;
    bool isBlockZ() const;
    bool isAnyThread() const;
    bool isAnyBlock() const;

    // Attribute creation from gpu::Processor
    static GPUParallelDimAttr get(::mlir::MLIRContext *, ::mlir::gpu::Processor);

    // Get the underlying gpu::Processor
    ::mlir::gpu::Processor getProcessor() const;

    // Factory functions for each dimension
    static GPUParallelDimAttr seqDim(::mlir::MLIRContext *);
    static GPUParallelDimAttr threadXDim(::mlir::MLIRContext *);
    static GPUParallelDimAttr threadYDim(::mlir::MLIRContext *);
    static GPUParallelDimAttr threadZDim(::mlir::MLIRContext *);
    static GPUParallelDimAttr blockXDim(::mlir::MLIRContext *);
    static GPUParallelDimAttr blockYDim(::mlir::MLIRContext *);
    static GPUParallelDimAttr blockZDim(::mlir::MLIRContext *);

    // Factory functions by index (0=X, 1=Y, 2=Z)
    static GPUParallelDimAttr threadDim(::mlir::MLIRContext *, unsigned index);
    static GPUParallelDimAttr blockDim(::mlir::MLIRContext *, unsigned index);

    // Ordering (for nesting validation: seq < thread < block)
    int getOrder() const;

    // Get the next higher/lower parallel dimension in the hierarchy
    GPUParallelDimAttr getOneHigher() const;
    GPUParallelDimAttr getOneLower() const;
  }];
  let hasCustomAssemblyFormat = 1;
}

def OpenACC_GPUParallelDimsAttr : OpenACC_Attr<"GPUParallelDims", "par_dims"> {
  let summary = "List of GPU parallel dimensions for use in OpenACC parallelism assignment.";
  let description = [{
    Ordered list of GPU parallel dimensions. Used for privatization scope, barrier
    placement, and loop work-sharing in OpenACC codegen.
  }];
  let parameters = (ins ArrayRefParameter<"::mlir::acc::GPUParallelDimAttr">:$array);
  let extraClassDeclaration = [{
    // Factory for sequential execution
    static GPUParallelDimsAttr seq(::mlir::MLIRContext *);

    // Check if this represents sequential execution (single seq dimension)
    bool isSeq() const;

    // Check if this represents parallel execution (not sequential)
    bool isParallel() const;

    // Check if this has multiple dimensions
    bool isMultiDim() const;

    // GPU dimension predicates
    bool hasAnyBlockLevel() const;
    bool hasOnlyBlockLevel() const;
    bool hasOnlyThreadYLevel() const;
    bool hasOnlyThreadXLevel() const;
  }];
  let hasCustomAssemblyFormat = 1;
}

def OpenACC_GPUBlockRedundantAttr
    : OpenACC_Attr<"GPUBlockRedundant", "gpu_block_redundant"> {
  let summary = "Loop runs redundantly across all thread blocks.";
  let description = [{
    Marks an op that executes redundantly on every thread block and therefore
    must not be assigned block/grid-level work-sharing. Only thread-level
    parallelism may be assigned, and during GPU code generation its enclosing
    block dimensions are treated as active (not predicated away).
  }];
}

def OpenACC_ChunkSizeAttr : OpenACC_Attr<"ChunkSize", "chunk_size"> {
  let summary = "Static gang chunk size for an OpenACC loop.";
  let description = [{
    Records the constant chunk size from an OpenACC `gang(static:N)` clause.
  }];
  let parameters = (ins "int64_t":$chunk_size);
  let assemblyFormat = "`<` $chunk_size `>`";
}

def OpenACC_VectorChunkSizeAttr
    : OpenACC_Attr<"VectorChunkSize", "vector_chunk_size"> {
  let summary = "Static vector chunk size for an OpenACC loop.";
  let description = [{
    Records the chunk size from an OpenACC `vector(static:N)` clause. A size of
    -1 represents `static:*`.
  }];
  let parameters = (ins "int64_t":$chunk_size);
  let assemblyFormat = "`<` $chunk_size `>`";
}

def OpenACC_VectorUnrollAttr : OpenACC_Attr<"VectorUnroll", "vector_unroll"> {
  let summary = "Vector unroll factor for an OpenACC loop.";
  let description = [{
    Records the unroll factor from an OpenACC `vector(unroll:N)` clause. A
    factor of -1 represents `unroll:*`.
  }];
  let parameters = (ins "int64_t":$factor);
  let assemblyFormat = "`<` $factor `>`";
}

def OpenACC_ActiveParDimsAttr
    : OpenACC_Attr<"ActiveParDims", "active_par_dims"> {
  let summary = "Active GPU parallel dimensions for an OpenACC operation.";
  let description = [{
    Ordered list of GPU parallel dimensions that are active (not predicated
    away) for an operation. Distinct from ownership `par_dims`: ownership
    records which dimensions a privatization or reduction is associated with,
    while active dimensions record which launch dimensions execute the op
    without predication. Used by privatization / private_local analysis ahead
    of GPU code generation.
  }];
  let parameters = (ins ArrayRefParameter<"::mlir::acc::GPUParallelDimAttr">:$array);
  let hasCustomAssemblyFormat = 1;
}

//===----------------------------------------------------------------------===//
// acc.offload_packager
//===----------------------------------------------------------------------===//

def OpenACC_OffloadPackagerAttr
    : OpenACC_Attr<"OffloadPackager", "offload_packager",
                   [OffloadingTranslationAttrTrait]> {
  let summary = "Offloading handler that embeds the device image in the host";
  let description = [{
    Offloading handler for `gpu.module` and `gpu.binary` operations.  The LLVM
    IR translation wraps each object of a `gpu.binary` in an LLVM offloading
    binary of kind OpenACC and places it in the `.llvm.offloading` section of
    the host object. This format is supported by the  offloading linker wrapper
    which inserts the registration with the OpenACC runtime libacctarget.
  }];
}

#endif // OPENACCCG_ATTRIBUTES
