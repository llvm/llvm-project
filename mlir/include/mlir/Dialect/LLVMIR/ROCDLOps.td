//===-- ROCDLOps.td - ROCDL IR dialect op definition file --*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This is the ROCDL IR operation definition file.
//
//===----------------------------------------------------------------------===//

#ifndef ROCDLIR_OPS
#define ROCDLIR_OPS

include "mlir/Dialect/GPU/IR/CompilationAttrInterfaces.td"
include "mlir/Dialect/LLVMIR/ROCDLAttrs.td"
include "mlir/Dialect/LLVMIR/LLVMOpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// ROCDL op definitions
//===----------------------------------------------------------------------===//

class ROCDL_Op<string mnemonic, list<Trait> traits = []> :
  LLVM_OpBase<ROCDL_Dialect, mnemonic, traits> {
}

class ROCDL_IntrPure1Op<string mnemonic> :
  LLVM_IntrOpBase<ROCDL_Dialect, mnemonic,
  "amdgcn_" # !subst(".", "_", mnemonic), [], [], [Pure], 1>;

class ROCDL_IntrOp<string mnemonic, list<int> overloadedResults,
  list<int> overloadedOperands, list<Trait> traits, int numResults,
  int requiresAccessGroup = 0, int requiresAliasAnalysis = 0,
  int requiresArgAndResultAttrs = 0,
  list<int> immArgPositions = [],
  list<string> immArgAttrNames = []> :
  LLVM_IntrOpBase<ROCDL_Dialect,  mnemonic,
    "amdgcn_" # !subst(".", "_", mnemonic), overloadedResults,
    overloadedOperands, traits, numResults, requiresAccessGroup,
    requiresAliasAnalysis, 0, requiresArgAndResultAttrs, 0,
    immArgPositions, immArgAttrNames>;

// Subclass to save typing and ease readibility when there aren't overloaded
// operands or memory accesses.
class ROCDL_ConcreteNonMemIntrOp<string mnemonic, list<Trait> traits,
    int numResults, list<int> immArgPositions = [],
    list<string> immArgNames = []>
  : ROCDL_IntrOp<mnemonic, [], [], traits, numResults, 0, 0, 0,
      immArgPositions, immArgNames>;

// Op partitions: see dialect documentation for what operations go in which one.
// Note that if you add a new partition, you'll need to also update the CMake
// for the dialect and update the umbrella `ROCDLDialect.h` header.
def ROCDL_IndexPartition : Partition<"Index">;
def ROCDL_LanePartition : Partition<"Lane">;
def ROCDL_SyncPartition : Partition<"Sync">;
def ROCDL_SchedPartition : Partition<"Sched">;
def ROCDL_MfmaPartition : Partition<"Mfma">;
def ROCDL_WmmaPartition : Partition<"Wmma">;
def ROCDL_DotPartition : Partition<"Dot">;
def ROCDL_MathPartition : Partition<"Math">;
def ROCDL_ConvertPartition : Partition<"Convert">;
def ROCDL_BufferPartition : Partition<"Buffer">;
def ROCDL_LDSDMAPartition : Partition<"LDSDMA">;
def ROCDL_MemoryPartition : Partition<"Memory">;
def ROCDL_DeprecatedPartition : Partition<"Deprecated">;

//===----------------------------------------------------------------------===//
// ROCDL special register op definitions
//===----------------------------------------------------------------------===//

class ROCDL_SpecialIdRegisterOp<string mnemonic> :
    ROCDL_IntrPure1Op<mnemonic>,
    Arguments<(ins OptionalAttr<LLVM_ConstantRangeAttr>:$range)> {
  let partition = ROCDL_IndexPartition;
  string llvmBuilder = baseLlvmBuilder # setRangeRetAttrCode # baseLlvmBuilderCoda;
  string mlirBuilder = baseMlirBuilder # importRangeRetAttrCode # baseMlirBuilderCoda;

  let assemblyFormat = "(`range` $range^)? attr-dict `:` type($res)";

    // Temporaly builder until Nvidia ops also support range attributes.
  let builders = [
    OpBuilder<(ins "Type":$resultType), [{
      build($_builder, $_state, resultType, ::mlir::LLVM::ConstantRangeAttr{});
    }]>
  ];
  let description = [{
    Read a hardware register for thread/workgroup/cluster identification.
    An optional `range` attribute can constrain the returned value.

    Example:
    ```mlir
    // Read the workitem id in the x dimension.
    %0 = rocdl.workitem.id.x : i32

    // Read with a known range constraint.
    %1 = rocdl.workitem.id.x range <i32, 0, 64> : i32
    ```
  }];
}

//===----------------------------------------------------------------------===//
// ROCDL vector types definitions
//===----------------------------------------------------------------------===//

class ROCDL_NamedType<string name> {
  string typeName = name;
}

class ROCDL_ConcreteVector<Type elem, int length> :
  FixedVectorOfRankAndLengthAndType<[1], [length], [elem]>,
  BuildableType<
    "::mlir::VectorType::get({" # length # "} ,"
      # elem.builderCall # ")">,
  ROCDL_NamedType<"vector<" # length # "x"
    # !tolower(!cast<string>(elem)) # ">">;

class ROCDL_Scalar<Type elem> :
  Type<elem.predicate, elem.summary>,
  BuildableType<elem.builderCall>,
  ROCDL_NamedType<!tolower(!cast<string>(elem))>;

def ROCDL_V2I16Type : ROCDL_ConcreteVector<I16, 2>;
def ROCDL_V2F16Type : ROCDL_ConcreteVector<F16, 2>;
def ROCDL_V2I32Type : ROCDL_ConcreteVector<I32, 2>;
def ROCDL_V2BF16Type : ROCDL_ConcreteVector<BF16, 2>;
def ROCDL_V2F32Type : ROCDL_ConcreteVector<F32, 2>;
def ROCDL_V3I32Type : ROCDL_ConcreteVector<I32, 3>;
def ROCDL_V4I32Type : ROCDL_ConcreteVector<I32, 4>;
def ROCDL_V6I32Type : ROCDL_ConcreteVector<I32, 6>;
def ROCDL_V8I32Type : ROCDL_ConcreteVector<I32, 8>;
def ROCDL_V8BF16Type : ROCDL_ConcreteVector<BF16, 8>;
def ROCDL_V8F16Type : ROCDL_ConcreteVector<F16, 8>;
def ROCDL_V8F32Type : ROCDL_ConcreteVector<F32, 8>;
def ROCDL_V16BF16Type : ROCDL_ConcreteVector<BF16, 16>;
def ROCDL_V16F16Type : ROCDL_ConcreteVector<F16, 16>;
def ROCDL_V16F32Type : ROCDL_ConcreteVector<F32, 16>;
def ROCDL_V32F16Type : ROCDL_ConcreteVector<F16, 32>;
def ROCDL_V32BF16Type : ROCDL_ConcreteVector<BF16, 32>;
def ROCDL_V32F32Type : ROCDL_ConcreteVector<F32, 32>;

//===----------------------------------------------------------------------===//
// Wave-level primitives
//===----------------------------------------------------------------------===//

let partition = ROCDL_LanePartition in {
class ROCDL_MbcntOp<string mnemonic> :
    ROCDL_IntrOp<"mbcnt." # mnemonic, [], [], [Pure], 1,
    0, 0, /*requiresArgAndResultAttrs=*/1> {
  dag args = (ins I32:$in0, I32:$in1);
  let arguments = !con(args, baseArgs);
  let results = (outs I32:$res);
  let assemblyFormat = [{
    $in0 `,` $in1  prop-dict attr-dict `:` `(` type($in0) `,` type($in1) `)` `->` type($res)
   }];
  let description = [{
    Masked bit count of threads below the current lane in a wavefront.

    `in0` is a 32-bit mask that is AND-ed with the relevant half of the
    execution mask and the bits below the current lane; `in1` is added
    to the resulting popcount:

    - **lo**: `in1 + popcount(in0 & exec_lo & ((1 << min(lane_id, 32)) - 1))`
    - **hi**: `in1 + popcount(in0 & exec_hi & ((1 << saturating_usub(lane_id, 32)) - 1))`

    To obtain a unique thread index within a wave64, chain the two ops
    with `in0 = -1` (all bits set):

    Example:
    ```mlir
    %all_ones = arith.constant -1 : i32
    %zero = arith.constant 0 : i32

    // Count active threads below this lane in the low 32 lanes.
    %lo = rocdl.mbcnt.lo %all_ones, %zero : (i32, i32) -> i32

    // Add the count from the high 32 lanes to get the full lane index.
    %hi = rocdl.mbcnt.hi %all_ones, %lo : (i32, i32) -> i32
    ```
  }];
}

def ROCDL_MbcntLoOp : ROCDL_MbcntOp<"lo">;
def ROCDL_MbcntHiOp : ROCDL_MbcntOp<"hi">;

def ROCDL_DsSwizzleOp : ROCDL_ConcreteNonMemIntrOp<"ds_swizzle", [], 1>,
  Arguments<(ins I32:$src,
                 I32:$offset)> {
  let results = (outs I32:$res);
  let assemblyFormat = [{
    $src `,` $offset  attr-dict `:` `(` type($src) `,` type($offset) `)` `->` type($res)
   }];
  let description = [{
    Perform a data-sharing swizzle operation within a wavefront.

    The `offset` operand encodes the *swizzle pattern* that will be placed in the
    instruction's `offset` field (i.e., the pattern used by `ds_swizzle_b32`).
    See https://llvm.org/docs/AMDGPUModifierSyntax.html#swizzle-pattern for
    how this 16-bit pattern is constructed.

    Example:
    ```mlir
    // Swizzle data within a wavefront.
    %0 = rocdl.ds_swizzle %src, %offset : (i32, i32) -> i32
    ```
  }];
}

def ROCDL_DsPermuteOp : ROCDL_ConcreteNonMemIntrOp<"ds_permute", [], 1>,
  Arguments<(ins I32:$index,
                 I32:$src)> {
  let results = (outs I32:$res);
  let assemblyFormat = [{
    $index `,` $src  attr-dict `:` `(` type($index) `,` type($src) `)` `->` type($res)
   }];
  let description = [{
    Perform a forward permute (push/scatter) across lanes using DS/LDS permute hardware.

    Each active lane writes its `src` value to the lane whose byte address is
    given by `index` (i.e. lane id = `index / 4`). This is the forward
    counterpart of `rocdl.ds_bpermute`, which takes `index` in the same
    byte-address form but reads `src` from the selected lane instead.

    On targets without wave-wide permutes (gfx10, gfx11 and gfx13), a wave64
    permute only moves values within each 32-lane half of the wave, so
    `index / 4` selects a lane in the same half.

    Example:
    ```mlir
    // Push each lane's value to the lane at byte address %index.
    %0 = rocdl.ds_permute %index, %src : (i32, i32) -> i32
    ```
  }];
}

def ROCDL_DsBpermuteOp : ROCDL_ConcreteNonMemIntrOp<"ds_bpermute", [], 1>,
  Arguments<(ins I32:$index,
                 I32:$src)> {
  let results = (outs I32:$res);
  let assemblyFormat = [{
    $index `,` $src  attr-dict `:` `(` type($index) `,` type($src) `)` `->` type($res)
   }];
  let description = [{
    Perform a backward permute (pull) operation across lanes using DS/LDS permute hardware.

    Each lane reads the value of `src` from the lane whose byte address is
    given by `index` (i.e. lane id = `index / 4`).

    This is “backward” (pull) in contrast to `rocdl.ds_permute`, which is
    “forward” (push/scatter).

    On targets without wave-wide permutes (gfx10, gfx11 and gfx13), a wave64
    permute only moves values within each 32-lane half of the wave, so
    `index / 4` selects a lane in the same half.

    Example:
    ```mlir
    // Backward permute across lanes (pull from selected lane).
    %0 = rocdl.ds_bpermute %index, %src : (i32, i32) -> i32
    ```
  }];
}

def ROCDL_BallotOp :
  ROCDL_IntrOp<"ballot", [0], [], [], 1>,
  Arguments<(ins I1:$pred)> {
  let summary = "Vote across thread group";

  let description = [{
      Ballot provides a bit mask containing the 1-bit predicate value from each lane.
      The nth bit of the result contains the 1 bit contributed by the nth warp lane.

      Example:
      ```mlir
      // Ballot across thread group.
      %0 = rocdl.ballot %pred : i64
      ```
  }];

  let assemblyFormat = "$pred attr-dict `:` type($res)";
}

def ROCDL_ReadfirstlaneOp : ROCDL_IntrOp<"readfirstlane", [], [0], [AllTypesMatch<["res", "src"]>], 1>,
  Arguments<(ins LLVM_Type:$src)> {
  let results = (outs LLVM_Type:$res);
  let summary = "Get the value in first active lane.";

  let description = [{
    Returns the value in the lowest active lane of the input operand.

    Example:
    ```mlir
    // Scalar readfirstlane.
    %0 = rocdl.readfirstlane %src0 : f32

    // Vector readfirstlane.
    %1 = rocdl.readfirstlane %src1 : vector<2xf32>
    ```
  }];

  let assemblyFormat = [{
    $src attr-dict `:` type($res)
  }];
}

def ROCDL_ReadlaneOp : ROCDL_IntrOp<"readlane", [], [0], [AllTypesMatch<["res", "src0"]>], 1>,
  Arguments<(ins LLVM_Type:$src0,
                 I32:$src1)> {
  let results = (outs LLVM_Type:$res);
  let summary = "Get the value in the specific lane.";

  let description = [{
    Get the value in lane `src1` from input `src0`.

    Example:
    ```mlir
    // Scalar readlane.
    %0 = rocdl.readlane %src0, %idx : (f32, i32) -> f32

    // Vector readlane.
    %1 = rocdl.readlane %src1, %idx : (vector<2xf32>, i32) -> vector<2xf32>
    ```
  }];

  let assemblyFormat = [{
    $src0 `,` $src1  attr-dict `:` `(` type($src0) `,` type($src1) `)` `->` type($res)
  }];
}
} // let partition = ROCDL_LanePartition

//===----------------------------------------------------------------------===//
// Thread, Block and Cluster index
//===----------------------------------------------------------------------===//

def ROCDL_ThreadIdXOp : ROCDL_SpecialIdRegisterOp<"workitem.id.x">;
def ROCDL_ThreadIdYOp : ROCDL_SpecialIdRegisterOp<"workitem.id.y">;
def ROCDL_ThreadIdZOp : ROCDL_SpecialIdRegisterOp<"workitem.id.z">;

def ROCDL_BlockIdXOp : ROCDL_SpecialIdRegisterOp<"workgroup.id.x">;
def ROCDL_BlockIdYOp : ROCDL_SpecialIdRegisterOp<"workgroup.id.y">;
def ROCDL_BlockIdZOp : ROCDL_SpecialIdRegisterOp<"workgroup.id.z">;

def ROCDL_ClusterIdXOp : ROCDL_SpecialIdRegisterOp<"cluster.id.x">;
def ROCDL_ClusterIdYOp : ROCDL_SpecialIdRegisterOp<"cluster.id.y">;
def ROCDL_ClusterIdZOp : ROCDL_SpecialIdRegisterOp<"cluster.id.z">;

def ROCDL_ClusterWorkgroupIdXOp : ROCDL_SpecialIdRegisterOp<"cluster.workgroup.id.x">;
def ROCDL_ClusterWorkgroupIdYOp : ROCDL_SpecialIdRegisterOp<"cluster.workgroup.id.y">;
def ROCDL_ClusterWorkgroupIdZOp : ROCDL_SpecialIdRegisterOp<"cluster.workgroup.id.z">;

def ROCDL_WaveId : ROCDL_SpecialIdRegisterOp<"wave.id">;
def ROCDL_WavefrontSizeOp : ROCDL_SpecialIdRegisterOp<"wavefrontsize">;

def ROCDL_DispatchIndexOp : ROCDL_IntrPure1Op<"dispatch.index"> {
  let partition = ROCDL_IndexPartition;
  let results = (outs I32:$res);
  let summary = "Read the hardware dispatch index";
  let description = [{
    Get the dispatch index of the current execution, which is a hardware-provided
    value used for certain low-level operations.

    Example:
    ```mlir
    %dispatch.index = rocdl.dispatch.index : i32
    ```

    This operation is only available on GPUs with architected SGPRs (gfx12+).
  }];
  let assemblyFormat = [{
    attr-dict `:` type($res)
  }];
}

//===----------------------------------------------------------------------===//
// Synchronization primitives
//===----------------------------------------------------------------------===//

def ROCDLGlobalBuffer : LLVM_PointerInAddressSpace<1>;
def ROCDLBufferLDS : LLVM_PointerInAddressSpace<3>;
def ROCDLBarrier : LLVM_PointerInAddressSpace<15>;

// Data types of the raw buffer atomics, as the union of the types the AMDGPU
// backend selects across subtargets.
def ROCDL_BufferAtomicIntType : AnyTypeOf<[I32, I64]>;
def ROCDL_BufferAtomicSwapType : AnyTypeOf<[I32, I64, F32]>;
def ROCDL_BufferAtomicFaddType : AnyTypeOf<[F32, F64, ROCDL_V2F16Type,
                                            ROCDL_V2BF16Type]>;
def ROCDL_BufferAtomicFMinMaxType : AnyTypeOf<[F32, F64]>;

// The 16-bit immediate of the s_getreg/s_setreg instructions. This is a
// `defvar` rather than a `def` so that the Python bindings build it from a
// plain integer, like any other `I32Attr`.
defvar ROCDL_HwregAttr = ConfinedAttr<I32Attr, [IntMinValue<0>, IntMaxValue<65535>]>;

let partition = ROCDL_SyncPartition in {
// Emits the waintcnt instruction. The bitfield's semantics depend
// on the target chipset
def ROCDL_SWaitcntOp : ROCDL_ConcreteNonMemIntrOp<"s.waitcnt", [], 0, [0], ["bitfield"]>,
  Arguments<(ins I32Attr:$bitfield)> {
  let assemblyFormat = "attr-dict $bitfield";
  let description = [{
    Wait for outstanding memory operations to complete, as specified by a
    bitfield whose semantics depend on the target chipset.

    Example:
    ```mlir
    // Wait for all counters to reach zero.
    rocdl.s.waitcnt 0
    ```
  }];
}

def ROCDL_SBarrierOp : ROCDL_ConcreteNonMemIntrOp<"s.barrier", [], 0> {
  let assemblyFormat = "attr-dict";
  let description = [{
    Insert a workgroup barrier without memory fences.

    Available on gfx9 and later but deprecated on gfx12+; see
    `rocdl.s.barrier.signal` and `rocdl.s.barrier.wait` instead.

    Example:
    ```mlir
    // Synchronize threads within a workgroup.
    rocdl.s.barrier
    ```
  }];
}

def ROCDL_BarrierOp : ROCDL_Op<"barrier"> {
  string llvmBuilder = [{
    llvm::LLVMContext &llvmContext = builder.getContext();
    builder.CreateFence(llvm::AtomicOrdering::Release,
                        llvmContext.getOrInsertSyncScopeID("workgroup"));
    createIntrinsicCall(builder, llvm::Intrinsic::amdgcn_s_barrier);
    builder.CreateFence(llvm::AtomicOrdering::Acquire,
                        llvmContext.getOrInsertSyncScopeID("workgroup"));
  }];
  let description = [{
    An operation with the same expansion as HIP's __synchthreads();

    **DEPRECATION NOTICE**: Use `gpu.barrier`, which will expand to these
    operations, instead.

    Example:
    ```mlir
    // Workgroup barrier with acquire/release fences.
    rocdl.barrier
    ```
  }];
  let assemblyFormat = "attr-dict";
}

def ROCDL_WaveBarrierOp : ROCDL_ConcreteNonMemIntrOp<"wave.barrier", [], 0> {
  let assemblyFormat = "attr-dict";
  let description = [{
    Insert a wave-level (subgroup) barrier. Synchronizes lanes within a
    single wave/wavefront without any memory ordering guarantees.

    Example:
    ```mlir
    rocdl.wave.barrier
    ```
  }];
}

def ROCDL_BarrierInitOp : ROCDL_IntrOp<"s.barrier.init", [], [], [], 0, 0, 0, 0, [1], ["memberCnt"]>,
  Arguments<(ins Arg<ROCDLBarrier, "", []>:$ptr, I32Attr:$memberCnt)> {
  let description = [{
    Available on gfx1250+.

    Example:
    ```mlir
    // Initialize a named barrier with member count.
    rocdl.s.barrier.init %ptr member_cnt = 1 : !llvm.ptr<15>
    ```
  }];
  let results = (outs);
  let assemblyFormat = "$ptr `member_cnt` `=` $memberCnt attr-dict `:` qualified(type($ptr))";
}

def ROCDL_BarrierSignalOp : ROCDL_ConcreteNonMemIntrOp<"s.barrier.signal", [], 0, [0], ["id"]>,
  Arguments<(ins I32Attr:$id)> {
  let results = (outs);
  let assemblyFormat = "`id` `=` $id attr-dict";
  let description = [{
    Signal a barrier by id. Available on gfx1250+.

    Example:
    ```mlir
    // Signal barrier with id -1 (all barriers).
    rocdl.s.barrier.signal id = -1
    ```
  }];
}

def ROCDL_BarrierSignalVarOp : ROCDL_IntrOp<"s.barrier.signal.var", [], [], [], 0, 0, 0, 0, [1], ["memberCnt"]>,
  Arguments<(ins Arg<ROCDLBarrier, "", []>:$ptr, I32Attr:$memberCnt)> {
  let description = [{
    Available on gfx1250+.

    If `memberCnt` is 0, the member count is retained from a previous initialization.

    Example:
    ```mlir
    // Signal a named barrier with variable ID.
    rocdl.s.barrier.signal.var %ptr member_cnt = 1 : !llvm.ptr<15>
    ```
  }];
  let results = (outs);
  let assemblyFormat = "$ptr `member_cnt` `=` $memberCnt attr-dict `:` qualified(type($ptr))";
}

def ROCDL_BarrierJoinOp : ROCDL_IntrOp<"s.barrier.join", [], [], [], 0>,
  Arguments<(ins Arg<ROCDLBarrier, "", []>:$ptr)> {
  let description = [{
    Available on gfx1250+.

    Example:
    ```mlir
    // Join a named barrier.
    rocdl.s.barrier.join %ptr : !llvm.ptr<15>
    ```
  }];
  let results = (outs);
  let assemblyFormat = "$ptr attr-dict `:` qualified(type($ptr))";
}

def ROCDL_BarrierLeaveOp : ROCDL_ConcreteNonMemIntrOp<"s.barrier.leave", [], 0, [0], ["id"]>,
  Arguments<(ins I16Attr:$id)> {
  let description = [{
    Available on gfx1250+.

    Example:
    ```mlir
    // Leave a named barrier by id.
    rocdl.s.barrier.leave id = 1
    ```
  }];
  let results = (outs);
  let assemblyFormat = "`id` `=` $id attr-dict";
}

def ROCDL_BarrierWaitOp : ROCDL_ConcreteNonMemIntrOp<"s.barrier.wait", [], 0, [0], ["id"]>,
  Arguments<(ins I16Attr:$id)> {
  let results = (outs);
  let assemblyFormat = "`id` `=` $id attr-dict";
  let description = [{
    Wait on a barrier by id. Available on gfx1200+.

    Example:
    ```mlir
    // Wait on barrier with id -1 (all barriers).
    rocdl.s.barrier.wait id = -1
    ```
  }];
}

def ROCDL_BarrierSignalIsfirstOp : ROCDL_ConcreteNonMemIntrOp<"s.barrier.signal.isfirst", [], 1, [0], ["id"]>,
  Arguments<(ins I32Attr:$id)> {
  let description = [{
    Available on gfx1200+.

    Example:
    ```mlir
    // Signal barrier and check if this wave is first to arrive.
    %0 = rocdl.s.barrier.signal.isfirst id = 1 -> i1
    ```
  }];
  let results = (outs I1:$res);
  let assemblyFormat = "`id` `=` $id attr-dict `->` type($res)";
}

def ROCDL_GetBarrierStateOp : ROCDL_ConcreteNonMemIntrOp<"s.get.barrier.state", [], 1, [0], ["id"]>,
  Arguments<(ins I32Attr:$id)> {
  let description = [{
    Available on gfx1200+.

    Example:
    ```mlir
    // Query barrier state by id.
    %0 = rocdl.s.get.barrier.state id = 1 -> i32
    ```
  }];
  let results = (outs I32:$res);
  let assemblyFormat = "`id` `=` $id attr-dict `->` type($res)";
}

def ROCDL_GetNamedBarrierStateOp : ROCDL_ConcreteNonMemIntrOp<"s.get.named.barrier.state", [], 1, [], []>,
  Arguments<(ins Arg<ROCDLBarrier, "", []>:$ptr)> {
  let description = [{
    Available on gfx1250+.

    Example:
    ```mlir
    // Query named barrier state by pointer.
    %0 = rocdl.s.get.named.barrier.state %ptr : !llvm.ptr<15> -> i32
    ```
  }];
  let results = (outs I32:$res);
  let assemblyFormat = "$ptr attr-dict `:` qualified(type($ptr)) `->` type($res)";
}

def ROCDL_WakeupBarrierOp : ROCDL_ConcreteNonMemIntrOp<"s.wakeup.barrier", [], 0, [], []>,
  Arguments<(ins Arg<ROCDLBarrier, "", []>:$ptr)> {
  let description = [{
    Wakes up waves associated with a given named barrier. Note, This op does not release waves waiting
    at the barrier. It just signal other waves in the same work-group waiting on the indicated named barrier
    to wake up.
    Available on gfx1250+.

    Example:
    ```mlir
    // Wake up waves waiting on a named barrier.
    rocdl.s.wakeup.barrier %ptr : !llvm.ptr<15>
    ```
  }];
  let assemblyFormat = "$ptr attr-dict `:` qualified(type($ptr))";
}

def ROCDL_WaitDscntOp: ROCDL_ConcreteNonMemIntrOp<"s.wait.dscnt", [], 0, [0], ["count"]>,
  Arguments<(ins I16Attr:$count)> {
  let summary = "Wait until DSCNT is less than or equal to `count`";
  let description = [{
      Wait for the counter specified to be less-than or equal-to the `count`
      before continuing.

      Available on gfx12+.

      Example:
      ```mlir
      // Wait for data-sharing counter to drain.
      rocdl.s.wait.dscnt 0
      ```
  }];
  let results = (outs);
  let assemblyFormat = "$count attr-dict";
}

def ROCDL_WaitLoadcntOp: ROCDL_ConcreteNonMemIntrOp<"s.wait.loadcnt", [], 0, [0], ["count"]>,
  Arguments<(ins I16Attr:$count)> {
  let summary = "Wait until LOADCNT is less than or equal to `count`";
  let description = [{
      Wait for the counter specified to be less-than or equal-to the `count`
      before continuing.

      Available on gfx12+.

      Example:
      ```mlir
      // Wait for load counter to drain.
      rocdl.s.wait.loadcnt 0
      ```
  }];
  let results = (outs);
  let assemblyFormat = "$count attr-dict";
}

def ROCDL_WaitStorecntOp: ROCDL_ConcreteNonMemIntrOp<"s.wait.storecnt", [], 0, [0], ["count"]>,
  Arguments<(ins I16Attr:$count)> {
  let summary = "Wait until STORECNT is less than or equal to `count`";
  let description = [{
      Wait for the counter specified to be less-than or equal-to the `count`
      before continuing.

      Available on gfx12+.

      Example:
      ```mlir
      // Wait for store counter to drain.
      rocdl.s.wait.storecnt 0
      ```
  }];
  let results = (outs);
  let assemblyFormat = "$count attr-dict";
}

def ROCDL_WaitExpcntOp: ROCDL_ConcreteNonMemIntrOp<"s.wait.expcnt", [], 0, [0], ["count"]>,
  Arguments<(ins I16Attr:$count)> {
  let summary = "Wait until EXPCNT is less than or equal to `count`";
  let description = [{
      Wait for the counter specified to be less-than or equal-to the `count`
      before continuing.

      Available on gfx12+.

      Example:
      ```mlir
      // Wait for export counter to drain.
      rocdl.s.wait.expcnt 0
      ```
  }];
  let results = (outs);
  let assemblyFormat = "$count attr-dict";
}

def ROCDL_WaitAsynccntOp: ROCDL_ConcreteNonMemIntrOp<"s.wait.asynccnt", [], 0, [0], ["count"]>,
  Arguments<(ins I16Attr:$count)> {
  let summary = "Wait until ASYNCCNT is less than or equal to `count`";
  let description = [{
      Wait for the counter specified to be less-than or equal-to the `count`
      before continuing.

      Available on gfx1250+.

      Example:
      ```mlir
      // Wait for async counter to drain.
      rocdl.s.wait.asynccnt 0
      ```
  }];
  let results = (outs);
  let assemblyFormat = "$count attr-dict";
}

def ROCDL_WaitTensorcntOp: ROCDL_ConcreteNonMemIntrOp<"s.wait.tensorcnt", [], 0, [0], ["count"]>,
  Arguments<(ins I16Attr:$count)> {
  let summary = "Wait until TENSORCNT is less than or equal to `count`";
  let description = [{
      Wait for the counter specified to be less-than or equal-to the `count`
      before continuing.

      Available on gfx1250+.

      Example:
      ```mlir
      // Wait for tensor counter to drain.
      rocdl.s.wait.tensorcnt 0
      ```
  }];
  let results = (outs);
  let assemblyFormat = "$count attr-dict";
}

def ROCDL_AsyncmarkOp : ROCDL_ConcreteNonMemIntrOp<"asyncmark", [], 0, [0], ["stages"]>,
    Arguments<(ins DefaultValuedAttr<ROCDL_AsyncStagesAttr,
                     "::mlir::ROCDL::AsyncStages::all">:$stages)> {
  let summary = "Mark the end of a group of asynchronous operations";
  let description = [{
      This operation, in conjunction with `rocdl.wait.asyncmark`, forms the
      compiler-provided framework for tracking explicitly asynchronous
      memory operations, such as copies to LDS that use async intrinsics
      and gfx1250's tensor loads.

      Details of its behavior can be found in
      [the LLVM documentation on async tracking](/llvm/docs/AMDGPUAsyncOperations.md).

      See `rocdl.wait.asyncmark`'s documentation for a usage example.

      `stages` is a mask of the async stages to mark: the mark is appended to
      the sequence of every stage it names. `all` names every stage.

      Example:
      ```mlir
      // Mark the end of an async operation group in every stage.
      rocdl.asyncmark
      // Mark the end of a group of tensor loads and stores alone.
      rocdl.asyncmark stages = tensor
      ```

      Available on gfx9 and later.
  }];
  let results = (outs);
  let assemblyFormat = "(`stages` `=` enum($stages)^)? attr-dict";
}

def ROCDL_WaitAsyncmarkOp: ROCDL_ConcreteNonMemIntrOp<"wait.asyncmark", [], 0, [0, 1], ["count", "stages"]>,
    Arguments<(ins I16Attr:$count,
                   DefaultValuedAttr<ROCDL_AsyncStagesAttr,
                     "::mlir::ROCDL::AsyncStages::all">:$stages)> {
  let summary = "Wait until N or fewer async operation groups are unexecuted";
  let description = [{
      This operation, along with `rocdl.asyncmark`, forms the compiler-provided
      framework for explicitly tracking asynchronous operations.

      At the point where a wait.asyncmark operation is executed, all async operations
      that were parts of any async group (established by asyncmark in program order)
      other than the `count` previously-added ones will have finished executing.

      `stages` is a mask of the async stages to wait on: each stage it names
      is waited on separately, using its own sequence of asyncmarks. `all`
      names every stage.

      For more detail, including on how this mechanism composes with function calls,
      see [the LLVM documentation on async tracking](/llvm/docs/AMDGPUAsyncOperations.md).

      Available on gfx9 and later.

      Example:
      ```mlir
      // Wait until at most N async groups remain outstanding.
      rocdl.wait.asyncmark 1
      // The same, counting the tensor groups alone.
      rocdl.wait.asyncmark 1 stages = tensor
      ```

      Usage example:
      ```mlir
      rocdl.tensor.load.to.lds ...
      rocdl.global.async.load.to.lds ...

      rocdl.asyncmark

      rocdl.tensor.load.to.lds ...
      rocdl.global.async.load.to.lds ...

      rocdl.asyncmark

      rocdl.wait.asyncmark 1 // First group of loads completes after this
      ```
  }];
  let results = (outs);
  let assemblyFormat = "$count (`stages` `=` enum($stages)^)? attr-dict";
}
} // let partition = ROCDL_SyncPartition

let partition = ROCDL_SchedPartition in {
def ROCDL_SSleepOp : ROCDL_ConcreteNonMemIntrOp<"s.sleep", [], 0, [0], ["count"]>,
  Arguments<(ins I32Attr:$count)> {
  let assemblyFormat = "attr-dict $count";
  let description = [{
    Sleep for a number of clock cycles.

    Example:
    ```mlir
    // Sleep for a minimum duration.
    rocdl.s.sleep 0
    ```
  }];
}

def ROCDL_SNopOp : ROCDL_ConcreteNonMemIntrOp<"s.nop", [], 0, [0], ["count"]>,
  Arguments<(ins I16Attr:$count)> {
  let assemblyFormat = "attr-dict $count";
  let description = [{
    Insert a number of NOP cycles.

    Example:
    ```mlir
    // Insert a no-op.
    rocdl.s.nop 0
    ```
  }];
}

def ROCDL_SetPrioOp : ROCDL_ConcreteNonMemIntrOp<"s.setprio", [], 0, [0], ["priority"]>,
  Arguments<(ins I16Attr:$priority)> {
  let assemblyFormat = "$priority attr-dict";
  let description = [{
    Set the wavefront scheduling priority.

    Example:
    ```mlir
    // Set priority to 0.
    rocdl.s.setprio 0
    ```
  }];
}

def ROCDL_SchedBarrier : ROCDL_ConcreteNonMemIntrOp<"sched.barrier", [], 0, [0],["mask"]>,
  Arguments<(ins ROCDL_SchedGroupMaskAttr:$mask)> {
  let assemblyFormat = "enum($mask) attr-dict";
  let description = [{
    Insert a scheduling barrier with the given mask. The mask is a
    bitfield that controls which instruction types may be scheduled
    across the barrier. The mask values mirror the `llvm.amdgcn.sched.barrier`
    intrinsic's documented mask values and the AMDGPU backend's
    `SchedGroupMask` enum.

    `all_vmem` and `all_ds` are supersets that also include LDSDMA
    instructions, while `vmem_read`, `vmem_write`, `ds_read`, and `ds_write`
    do not.

    Example:
    ```mlir
    // Scheduling barrier with no instructions allowed to cross.
    rocdl.sched.barrier none

    // Allow VALU and all VMEM instructions to cross.
    rocdl.sched.barrier valu|all_vmem
    ```
  }];
}

def ROCDL_SchedGroupBarrier
  : ROCDL_ConcreteNonMemIntrOp<"sched.group.barrier", [], 0,
      [0, 1, 2], ["mask", "size", "groupId"]>,
    Arguments<(ins ROCDL_SchedGroupMaskAttr:$mask, I32Attr:$size,
                   I32Attr:$groupId)> {
  let assemblyFormat = "enum($mask) `,` $size `,` $groupId attr-dict";
  let description = [{
    Insert a scheduling group barrier. The first parameter uses the same
    scheduling group mask values as `rocdl.sched.barrier`.

    Example:
    ```mlir
    // Schedule group barrier with mask, size, and group id.
    rocdl.sched.group.barrier mfma_wmma, 1, 0
    ```
  }];
}

def ROCDL_IglpOpt : ROCDL_ConcreteNonMemIntrOp<"iglp.opt", [], 0, [0], ["variant"]>,
  Arguments<(ins I32Attr:$variant)> {
  let assemblyFormat = "$variant attr-dict";
  let description = [{
    Instruction-group-level parallelism optimization hint.

    Example:
    ```mlir
    // IGLP optimization hint variant 0.
    rocdl.iglp.opt 0
    ```
  }];
}

def ROCDL_SGetregOp : ROCDL_ConcreteNonMemIntrOp<"s.getreg", [], 1, [0], ["hwreg"]>,
  Arguments<(ins ROCDL_HwregAttr:$hwreg)> {
  let results = (outs I32:$res);
  let assemblyFormat = "$hwreg attr-dict `:` type($res)";
  let description = [{
    Read a hardware register. `hwreg` encodes the register ID, bit offset and
    bit width as in the `s_getreg_b32` instruction. The available registers
    and their encodings differ per subtarget.

    Example:
    ```mlir
    // Read bits [3:0] of hardware register 4.
    %0 = rocdl.s.getreg 6148 : i32
    ```
  }];
}

def ROCDL_SSetregOp : ROCDL_ConcreteNonMemIntrOp<"s.setreg", [], 0, [0], ["hwreg"]>,
  Arguments<(ins ROCDL_HwregAttr:$hwreg, I32:$value)> {
  let assemblyFormat = "$hwreg `,` $value attr-dict";
  let description = [{
    Write `value` to a hardware register. `hwreg` encodes the register ID, bit
    offset and bit width as in the `s_setreg_b32` instruction. The available
    registers and their encodings differ per subtarget. `value` must be
    uniform across the wave, since `s_setreg_b32` takes a scalar register.

    This can change floating-point environment properties, such as the
    rounding mode, which are unsafe to change in functions that are not
    `strictfp`.

    Example:
    ```mlir
    // Write bits [3:0] of hardware register 1 (the MODE register).
    rocdl.s.setreg 6145, %value
    ```
  }];
}

def ROCDL_SSendmsgRtnOp : ROCDL_IntrOp<"s.sendmsg.rtn", [0], [], [], 1, 0, 0, 0,
                                       [0], ["msg"]>,
  Arguments<(ins ROCDL_SendMsgRtnIdAttr:$msg)> {
  let results = (outs AnyTypeOf<[I32, I64]>:$res);
  let assemblyFormat = "enum($msg) attr-dict `:` type($res)";
  let description = [{
    Send a message that returns a value, such as the real-time clock or a
    hardware ID, using `s_sendmsg_rtn`. The result is `i32` or `i64`,
    depending on the message.

    `s_sendmsg_rtn` was introduced in gfx11. `get_se_aid_id` requires gfx12,
    and `get_cluster_barrier_state` and `save_wave_has_tdm` require gfx1250.

    Example:
    ```mlir
    // Read the real-time clock.
    %0 = rocdl.s.sendmsg.rtn get_realtime : i64
    ```
  }];
}

def ROCDL_SMemrealtimeOp : ROCDL_ConcreteNonMemIntrOp<"s.memrealtime", [], 1> {
  let results = (outs I64:$res);
  let assemblyFormat = "attr-dict `:` type($res)";
  let description = [{
    Read the 64-bit real-time counter using `s_memrealtime`. The counter runs
    at a constant frequency, independent of the shader clock. `s_memrealtime`
    is only available on gfx8 through gfx10; gfx11 and later read the counter
    with `rocdl.s.sendmsg.rtn get_realtime`.

    Example:
    ```mlir
    %0 = rocdl.s.memrealtime : i64
    ```
  }];
}
} // let partition = ROCDL_SchedPartition

//===---------------------------------------------------------------------===//
// Xdlops intrinsics

let partition = ROCDL_MfmaPartition in {
class ROCDL_Mfma_IntrOpBase<string mnemonic, ROCDL_NamedType ABType,
                            ROCDL_NamedType CDType, Attr blgpAttr> :
  ROCDL_IntrOp<mnemonic, [], [], [], 1, 0, 0, 0, [3, 4, 5], ["cbsz", "abid", "blgp"]>,
  Arguments<(ins
             ABType:$a,
             ABType:$b,
             CDType:$c,
             I32Attr:$cbsz,
             I32Attr:$abid,
             blgpAttr:$blgp)> {
  let results = (outs CDType:$res);
  let assemblyFormat = [{
    $a `,` $b `,` $c `,` $cbsz `,` $abid `,` enum($blgp)
    attr-dict `:` functional-type(operands, $res)
  }];
}

class ROCDL_Mfma_IntrOp<string mnemonic, ROCDL_NamedType ABType,
                        ROCDL_NamedType CDType> :
  ROCDL_Mfma_IntrOpBase<mnemonic, ABType, CDType, ROCDL_MFMAPermBAttr> {
  let description = [{
    Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
    with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
    broadcast and block layout modes.

    Example:
    ```mlir
    %r0 = }] # mnemonic # [{ %a0, %b0, %c0, 0, 0, none : (}] # ABType.typeName
    # [{, }] # ABType.typeName # [{, }] # CDType.typeName # [{) -> }]
    # CDType.typeName # [{
    ```}];
}

class ROCDL_Mfma_F64_IntrOp<string mnemonic, ROCDL_NamedType ABType,
                            ROCDL_NamedType CDType> :
  ROCDL_Mfma_IntrOpBase<mnemonic, ABType, CDType, ROCDL_MFMANegModifierAttr> {
  let description = [{
    Double-precision matrix fused multiply-add (MFMA) intrinsic. On gfx94x,
    the `blgp` immarg is a NEG bitfield rather than a B-lane permutation.

    Example:
    ```mlir
    %r0 = }] # mnemonic # [{ %a0, %b0, %c0, 0, 0, neg_a|neg_b : (}]
    # ABType.typeName # [{, }] # ABType.typeName # [{, }] # CDType.typeName
    # [{) -> }] # CDType.typeName # [{
    ```
  }];
}

class ROCDL_Mfma_Scale_IntrOp<string mnemonic, Type AB, Type CD> :
  ROCDL_IntrOp<mnemonic, [], [0, 1], [], 1, 0, 0, 0, [3, 4, 5, 7], ["cbsz", "blgp", "opselA", "opselB"]>,
  Arguments<(ins
             LLVM_VectorOf<AB>:$a,
             LLVM_VectorOf<AB>:$b,
             LLVM_VectorOf<CD>:$c,
             ROCDL_MatrixFormatAttr:$cbsz,
             ROCDL_MatrixFormatAttr:$blgp,
             I32Attr:$opselA,
             I32:$scaleA,
             I32Attr:$opselB,
             I32:$scaleB)> {
  let results = (outs LLVM_ScalarOrVectorOf<CD>:$res);
  let assemblyFormat = [{
    $a `,` $b `,` $c `,` enum($cbsz) `,` enum($blgp) `,` $opselA `,`
    $scaleA `,` $opselB `,` $scaleB attr-dict `:`
    functional-type(operands, $res)
  }];
  let description = [{
    Scaled matrix fused multiply-add (MFMA) intrinsic with per-operand scaling.
    The `opselA`/`opselB` and `scaleA`/`scaleB` arguments control the scaling
    of input operands.

    Example:
    ```mlir
    // Scaled MFMA with fp8 * fp8 inputs.
    %r0 = rocdl.mfma.scale.f32.32x32x64.f8f6f4 %a, %a, %c, fp8_e4m3, fp8_e4m3, 0, %scaleA, 0, %scaleB :
      (vector<8xi32>, vector<8xi32>, vector<16xf32>, i32, i32) -> vector<16xf32>

    // Scaled MFMA with fp8 * bf8 inputs.
    %r1 = rocdl.mfma.scale.f32.32x32x64.f8f6f4 %a, %a, %c, fp8_e4m3, fp8_e5m2, 0, %scaleA, 0, %scaleB :
      (vector<8xi32>, vector<8xi32>, vector<16xf32>, i32, i32) -> vector<16xf32>

    // Scaled MFMA with fp8 * fp6 inputs (6xi32 operand B).
    %r2 = rocdl.mfma.scale.f32.32x32x64.f8f6f4 %a, %b6, %c, fp8_e4m3, fp6_e2m3, 0, %scaleA, 0, %scaleB :
      (vector<8xi32>, vector<6xi32>, vector<16xf32>, i32, i32) -> vector<16xf32>
    ```
  }];
}

class ROCDL_Smfmac_IntrOp<string mnemonic, Type AType, Type BType, Type CDType> :
  ROCDL_IntrOp<mnemonic, [], [], [], 1, 0, 0, 0, [4, 5], ["cbsz", "abid"]>,
  Arguments<(ins
             AType:$a,
             BType:$b,
             CDType:$c,
             I32:$index,
             I32Attr:$cbsz,
             I32Attr:$abid)> {
  let results = (outs CDType:$res);
  let assemblyFormat = [{
    $a `,` $b `,` $c `,` $index `,` $cbsz `,` $abid attr-dict `:` functional-type(operands, $res)
  }];
  let description = [{
    Sparse matrix fused multiply-accumulate (SMFMAC) intrinsic with 2:4
    structured sparsity. The `index` operand provides the sparsity metadata,
    and `cbsz`/`abid` control broadcast modes.

    Example:
    ```mlir
    // SMFMAC with f16 inputs.
    %r0 = rocdl.smfmac.f32.16x16x32.f16 %a0, %b0, %c0, %idx, 0, 0 :
      (vector<4xf16>, vector<8xf16>, vector<4xf32>, i32) -> vector<4xf32>

    // SMFMAC with bf16 inputs.
    %r1 = rocdl.smfmac.f32.16x16x32.bf16 %a1, %b1, %c0, %idx, 0, 0 :
      (vector<4xi16>, vector<8xi16>, vector<4xf32>, i32) -> vector<4xf32>

    // SMFMAC with i8 inputs and i32 accumulator.
    %r2 = rocdl.smfmac.i32.16x16x64.i8 %a2, %b2, %c2, %idx, 0, 0 :
      (vector<2xi32>, vector<4xi32>, vector<4xi32>, i32) -> vector<4xi32>

    // SMFMAC with fp8 inputs.
    %r3 = rocdl.smfmac.f32.16x16x64.fp8.fp8 %a2, %b2, %c0, %idx, 0, 0 :
      (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
    ```
  }];
}

// Available on all CDNA.
def ROCDL_mfma_f32_32x32x1f32 : ROCDL_Mfma_IntrOp<"mfma.f32.32x32x1f32", /*Type AB=*/ROCDL_Scalar<F32>, /*Type CD=*/ROCDL_ConcreteVector<F32, 32>>;
def ROCDL_mfma_f32_16x16x1f32 : ROCDL_Mfma_IntrOp<"mfma.f32.16x16x1f32", ROCDL_Scalar<F32>, ROCDL_ConcreteVector<F32, 16>>;
def ROCDL_mfma_f32_4x4x1f32 : ROCDL_Mfma_IntrOp<"mfma.f32.4x4x1f32", ROCDL_Scalar<F32>, ROCDL_ConcreteVector<F32, 4>>;
def ROCDL_mfma_f32_32x32x2f32 : ROCDL_Mfma_IntrOp<"mfma.f32.32x32x2f32", ROCDL_Scalar<F32>, ROCDL_ConcreteVector<F32, 16>>;
def ROCDL_mfma_f32_16x16x4f32 : ROCDL_Mfma_IntrOp<"mfma.f32.16x16x4f32", ROCDL_Scalar<F32>, ROCDL_ConcreteVector<F32, 4>>;
def ROCDL_mfma_f32_32x32x4f16 : ROCDL_Mfma_IntrOp<"mfma.f32.32x32x4f16", ROCDL_ConcreteVector<F16, 4>, ROCDL_ConcreteVector<F32, 32>>;
def ROCDL_mfma_f32_16x16x4f16 : ROCDL_Mfma_IntrOp<"mfma.f32.16x16x4f16", ROCDL_ConcreteVector<F16, 4>, ROCDL_ConcreteVector<F32, 16>>;
def ROCDL_mfma_f32_4x4x4f16 : ROCDL_Mfma_IntrOp<"mfma.f32.4x4x4f16", ROCDL_ConcreteVector<F16, 4>, ROCDL_ConcreteVector<F32, 4>>;
def ROCDL_mfma_f32_32x32x8f16 : ROCDL_Mfma_IntrOp<"mfma.f32.32x32x8f16", ROCDL_ConcreteVector<F16, 4>, ROCDL_ConcreteVector<F32, 16>>;
def ROCDL_mfma_f32_16x16x16f16 : ROCDL_Mfma_IntrOp<"mfma.f32.16x16x16f16", ROCDL_ConcreteVector<F16, 4>, ROCDL_ConcreteVector<F32, 4>>;
def ROCDL_mfma_i32_32x32x4i8 : ROCDL_Mfma_IntrOp<"mfma.i32.32x32x4i8", ROCDL_Scalar<I32>, ROCDL_ConcreteVector<I32, 32>>;
def ROCDL_mfma_i32_16x16x4i8 : ROCDL_Mfma_IntrOp<"mfma.i32.16x16x4i8", ROCDL_Scalar<I32>, ROCDL_ConcreteVector<I32, 16>>;
def ROCDL_mfma_i32_4x4x4i8 : ROCDL_Mfma_IntrOp<"mfma.i32.4x4x4i8", ROCDL_Scalar<I32>, ROCDL_ConcreteVector<I32, 4>>;
def ROCDL_mfma_i32_32x32x8i8 : ROCDL_Mfma_IntrOp<"mfma.i32.32x32x8i8", ROCDL_Scalar<I32>, ROCDL_ConcreteVector<I32, 16>>;
def ROCDL_mfma_i32_16x16x16i8 : ROCDL_Mfma_IntrOp<"mfma.i32.16x16x16i8", ROCDL_Scalar<I32>, ROCDL_ConcreteVector<I32, 4>>;
def ROCDL_mfma_f32_32x32x2bf16 : ROCDL_Mfma_IntrOp<"mfma.f32.32x32x2bf16", ROCDL_ConcreteVector<I16, 2>, ROCDL_ConcreteVector<F32, 32>>;
def ROCDL_mfma_f32_16x16x2bf16 : ROCDL_Mfma_IntrOp<"mfma.f32.16x16x2bf16", ROCDL_ConcreteVector<I16, 2>, ROCDL_ConcreteVector<F32, 16>>;
def ROCDL_mfma_f32_4x4x2bf16 : ROCDL_Mfma_IntrOp<"mfma.f32.4x4x2bf16", ROCDL_ConcreteVector<I16, 2>, ROCDL_ConcreteVector<F32, 4>>;
def ROCDL_mfma_f32_32x32x4bf16 : ROCDL_Mfma_IntrOp<"mfma.f32.32x32x4bf16", ROCDL_ConcreteVector<I16, 2>, ROCDL_ConcreteVector<F32, 16>>;
def ROCDL_mfma_f32_16x16x8bf16 : ROCDL_Mfma_IntrOp<"mfma.f32.16x16x8bf16", ROCDL_ConcreteVector<I16, 2>, ROCDL_ConcreteVector<F32, 4>>;
// New in gfx90a.
def ROCDL_mfma_f32_32x32x4bf16_1k : ROCDL_Mfma_IntrOp<"mfma.f32.32x32x4bf16.1k", ROCDL_ConcreteVector<I16, 4>, ROCDL_ConcreteVector<F32, 32>>;
def ROCDL_mfma_f32_16x16x4bf16_1k : ROCDL_Mfma_IntrOp<"mfma.f32.16x16x4bf16.1k", ROCDL_ConcreteVector<I16, 4>, ROCDL_ConcreteVector<F32, 16>>;
def ROCDL_mfma_f32_4x4x4bf16_1k : ROCDL_Mfma_IntrOp<"mfma.f32.4x4x4bf16.1k", ROCDL_ConcreteVector<I16, 4>, ROCDL_ConcreteVector<F32, 4>>;
def ROCDL_mfma_f32_32x32x8bf16_1k : ROCDL_Mfma_IntrOp<"mfma.f32.32x32x8bf16.1k", ROCDL_ConcreteVector<I16, 4>, ROCDL_ConcreteVector<F32, 16>>;
def ROCDL_mfma_f32_16x16x16bf16_1k : ROCDL_Mfma_IntrOp<"mfma.f32.16x16x16bf16.1k", ROCDL_ConcreteVector<I16, 4>, ROCDL_ConcreteVector<F32, 4>>;
// Note: in gfx94x, unlike in gfx90a, the f64 xdlops use the "blgp" argument as
// a NEG bitfield. See IntrinsicsAMDGPU.td for more info.
def ROCDL_mfma_f64_16x16x4f64 : ROCDL_Mfma_F64_IntrOp<"mfma.f64.16x16x4f64", ROCDL_Scalar<F64>, ROCDL_ConcreteVector<F64, 4>>;
def ROCDL_mfma_f64_4x4x4f64 : ROCDL_Mfma_F64_IntrOp<"mfma.f64.4x4x4f64", ROCDL_Scalar<F64>, ROCDL_Scalar<F64>>;
// New in gfx94x.
def ROCDL_mfma_i32_16x16x32_i8 : ROCDL_Mfma_IntrOp<"mfma.i32.16x16x32.i8", ROCDL_Scalar<I64>, ROCDL_ConcreteVector<I32, 4>>;
def ROCDL_mfma_i32_32x32x16_i8 : ROCDL_Mfma_IntrOp<"mfma.i32.32x32x16.i8", ROCDL_Scalar<I64>, ROCDL_ConcreteVector<I32, 16>>;
def ROCDL_mfma_f32_16x16x8_xf32 : ROCDL_Mfma_IntrOp<"mfma.f32.16x16x8.xf32", ROCDL_ConcreteVector<F32, 2>, ROCDL_ConcreteVector<F32, 4>>;
def ROCDL_mfma_f32_32x32x4_xf32 : ROCDL_Mfma_IntrOp<"mfma.f32.32x32x4.xf32", ROCDL_ConcreteVector<F32, 2>, ROCDL_ConcreteVector<F32, 16>>;
def ROCDL_mfma_f32_16x16x32_bf8_bf8 : ROCDL_Mfma_IntrOp<"mfma.f32.16x16x32.bf8.bf8", ROCDL_Scalar<I64>, ROCDL_ConcreteVector<F32, 4>>;
def ROCDL_mfma_f32_16x16x32_bf8_fp8 : ROCDL_Mfma_IntrOp<"mfma.f32.16x16x32.bf8.fp8", ROCDL_Scalar<I64>, ROCDL_ConcreteVector<F32, 4>>;
def ROCDL_mfma_f32_16x16x32_fp8_bf8 : ROCDL_Mfma_IntrOp<"mfma.f32.16x16x32.fp8.bf8", ROCDL_Scalar<I64>, ROCDL_ConcreteVector<F32, 4>>;
def ROCDL_mfma_f32_16x16x32_fp8_fp8 : ROCDL_Mfma_IntrOp<"mfma.f32.16x16x32.fp8.fp8", ROCDL_Scalar<I64>, ROCDL_ConcreteVector<F32, 4>>;
def ROCDL_mfma_f32_32x32x16_bf8_bf8 : ROCDL_Mfma_IntrOp<"mfma.f32.32x32x16.bf8.bf8", ROCDL_Scalar<I64>, ROCDL_ConcreteVector<F32, 16>>;
def ROCDL_mfma_f32_32x32x16_bf8_fp8 : ROCDL_Mfma_IntrOp<"mfma.f32.32x32x16.bf8.fp8", ROCDL_Scalar<I64>, ROCDL_ConcreteVector<F32, 16>>;
def ROCDL_mfma_f32_32x32x16_fp8_bf8 : ROCDL_Mfma_IntrOp<"mfma.f32.32x32x16.fp8.bf8", ROCDL_Scalar<I64>, ROCDL_ConcreteVector<F32, 16>>;
def ROCDL_mfma_f32_32x32x16_fp8_fp8 : ROCDL_Mfma_IntrOp<"mfma.f32.32x32x16.fp8.fp8", ROCDL_Scalar<I64>, ROCDL_ConcreteVector<F32, 16>>;
// New in gfx950.
def ROCDL_mfma_f32_16x16x32_bf16 : ROCDL_Mfma_IntrOp<"mfma.f32.16x16x32.bf16", ROCDL_ConcreteVector<BF16, 8>, ROCDL_ConcreteVector<F32, 4>>;
def ROCDL_mfma_i32_16x16x64_i8 : ROCDL_Mfma_IntrOp<"mfma.i32.16x16x64.i8", ROCDL_ConcreteVector<I32, 4>, ROCDL_ConcreteVector<I32, 4>>;
def ROCDL_mfma_f32_16x16x32_f16 : ROCDL_Mfma_IntrOp<"mfma.f32.16x16x32.f16", ROCDL_ConcreteVector<F16, 8>, ROCDL_ConcreteVector<F32, 4>>;
def ROCDL_mfma_f32_32x32x16_bf16 : ROCDL_Mfma_IntrOp<"mfma.f32.32x32x16.bf16", ROCDL_ConcreteVector<BF16, 8>, ROCDL_ConcreteVector<F32, 16>>;
def ROCDL_mfma_i32_32x32x32_i8 : ROCDL_Mfma_IntrOp<"mfma.i32.32x32x32.i8", ROCDL_ConcreteVector<I32, 4>, ROCDL_ConcreteVector<I32, 16>>;
def ROCDL_mfma_f32_32x32x16_f16 : ROCDL_Mfma_IntrOp<"mfma.f32.32x32x16.f16", ROCDL_ConcreteVector<F16, 8>, ROCDL_ConcreteVector<F32, 16>>;

def ROCDL_mfma_scale_f32_16x16x128_f8f6f4 : ROCDL_Mfma_Scale_IntrOp<"mfma.scale.f32.16x16x128.f8f6f4", I32, F32>;
def ROCDL_mfma_scale_f32_32x32x64_f8f6f4 : ROCDL_Mfma_Scale_IntrOp<"mfma.scale.f32.32x32x64.f8f6f4", I32, F32>;

// 2:4 Sparsity ops (GFX94x)
def ROCDL_smfmac_f32_16x16x32_f16 : ROCDL_Smfmac_IntrOp<"smfmac.f32.16x16x32.f16", ROCDL_ConcreteVector<F16, 4>, ROCDL_ConcreteVector<F16, 8>, ROCDL_ConcreteVector<F32, 4>>;
def ROCDL_smfmac_f32_32x32x16_f16 : ROCDL_Smfmac_IntrOp<"smfmac.f32.32x32x16.f16", ROCDL_ConcreteVector<F16, 4>, ROCDL_ConcreteVector<F16, 8>, ROCDL_ConcreteVector<F32, 16>>;
def ROCDL_smfmac_f32_16x16x32_bf16 : ROCDL_Smfmac_IntrOp<"smfmac.f32.16x16x32.bf16", ROCDL_ConcreteVector<I16, 4>, ROCDL_ConcreteVector<I16, 8>, ROCDL_ConcreteVector<F32, 4>>;
def ROCDL_smfmac_f32_32x32x16_bf16 : ROCDL_Smfmac_IntrOp<"smfmac.f32.32x32x16.bf16", ROCDL_ConcreteVector<I16, 4>, ROCDL_ConcreteVector<I16, 8>, ROCDL_ConcreteVector<F32, 16>>;
def ROCDL_smfmac_i32_16x16x64_i8 : ROCDL_Smfmac_IntrOp<"smfmac.i32.16x16x64.i8", ROCDL_ConcreteVector<I32, 2>, ROCDL_ConcreteVector<I32, 4>, ROCDL_ConcreteVector<I32, 4>>;
def ROCDL_smfmac_i32_32x32x32_i8 : ROCDL_Smfmac_IntrOp<"smfmac.i32.32x32x32.i8", ROCDL_ConcreteVector<I32, 2>, ROCDL_ConcreteVector<I32, 4>, ROCDL_ConcreteVector<I32, 16>>;
def ROCDL_smfmac_f32_16x16x64_bf8_bf8 : ROCDL_Smfmac_IntrOp<"smfmac.f32.16x16x64.bf8.bf8", ROCDL_ConcreteVector<I32, 2>, ROCDL_ConcreteVector<I32, 4>, ROCDL_ConcreteVector<F32, 4>>;
def ROCDL_smfmac_f32_16x16x64_bf8_fp8 : ROCDL_Smfmac_IntrOp<"smfmac.f32.16x16x64.bf8.fp8", ROCDL_ConcreteVector<I32, 2>, ROCDL_ConcreteVector<I32, 4>, ROCDL_ConcreteVector<F32, 4>>;
def ROCDL_smfmac_f32_16x16x64_fp8_bf8 : ROCDL_Smfmac_IntrOp<"smfmac.f32.16x16x64.fp8.bf8", ROCDL_ConcreteVector<I32, 2>, ROCDL_ConcreteVector<I32, 4>, ROCDL_ConcreteVector<F32, 4>>;
def ROCDL_smfmac_f32_16x16x64_fp8_fp8 : ROCDL_Smfmac_IntrOp<"smfmac.f32.16x16x64.fp8.fp8", ROCDL_ConcreteVector<I32, 2>, ROCDL_ConcreteVector<I32, 4>, ROCDL_ConcreteVector<F32, 4>>;
def ROCDL_smfmac_f32_32x32x32_bf8_bf8 : ROCDL_Smfmac_IntrOp<"smfmac.f32.32x32x32.bf8.bf8", ROCDL_ConcreteVector<I32, 2>, ROCDL_ConcreteVector<I32, 4>, ROCDL_ConcreteVector<F32, 16>>;
def ROCDL_smfmac_f32_32x32x32_bf8_fp8 : ROCDL_Smfmac_IntrOp<"smfmac.f32.32x32x32.bf8.fp8", ROCDL_ConcreteVector<I32, 2>, ROCDL_ConcreteVector<I32, 4>, ROCDL_ConcreteVector<F32, 16>>;
def ROCDL_smfmac_f32_32x32x32_fp8_bf8 : ROCDL_Smfmac_IntrOp<"smfmac.f32.32x32x32.fp8.bf8", ROCDL_ConcreteVector<I32, 2>, ROCDL_ConcreteVector<I32, 4>, ROCDL_ConcreteVector<F32, 16>>;
def ROCDL_smfmac_f32_32x32x32_fp8_fp8 : ROCDL_Smfmac_IntrOp<"smfmac.f32.32x32x32.fp8.fp8", ROCDL_ConcreteVector<I32, 2>, ROCDL_ConcreteVector<I32, 4>, ROCDL_ConcreteVector<F32, 16>>;
// New in gfx950.
def ROCDL_smfmac_f32_16x16x64_bf16 : ROCDL_Smfmac_IntrOp<"smfmac.f32.16x16x64.bf16", ROCDL_ConcreteVector<BF16, 8>, ROCDL_ConcreteVector<BF16, 16>, ROCDL_ConcreteVector<F32, 4>>;
def ROCDL_smfmac_f32_16x16x64_f16 : ROCDL_Smfmac_IntrOp<"smfmac.f32.16x16x64.f16", ROCDL_ConcreteVector<F16, 8>, ROCDL_ConcreteVector<F16, 16>, ROCDL_ConcreteVector<F32, 4>>;
def ROCDL_smfmac_i32_16x16x128_i8 : ROCDL_Smfmac_IntrOp<"smfmac.i32.16x16x128.i8", ROCDL_ConcreteVector<I32, 4>, ROCDL_ConcreteVector<I32, 8>, ROCDL_ConcreteVector<I32, 4>>;
def ROCDL_smfmac_f32_16x16x128_bf8_bf8 : ROCDL_Smfmac_IntrOp<"smfmac.f32.16x16x128.bf8.bf8", ROCDL_ConcreteVector<I32, 4>, ROCDL_ConcreteVector<I32, 8>, ROCDL_ConcreteVector<F32, 4>>;
def ROCDL_smfmac_f32_16x16x128_bf8_fp8 : ROCDL_Smfmac_IntrOp<"smfmac.f32.16x16x128.bf8.fp8", ROCDL_ConcreteVector<I32, 4>, ROCDL_ConcreteVector<I32, 8>, ROCDL_ConcreteVector<F32, 4>>;
def ROCDL_smfmac_f32_16x16x128_fp8_bf8 : ROCDL_Smfmac_IntrOp<"smfmac.f32.16x16x128.fp8.bf8", ROCDL_ConcreteVector<I32, 4>, ROCDL_ConcreteVector<I32, 8>, ROCDL_ConcreteVector<F32, 4>>;
def ROCDL_smfmac_f32_16x16x128_fp8_fp8 : ROCDL_Smfmac_IntrOp<"smfmac.f32.16x16x128.fp8.fp8", ROCDL_ConcreteVector<I32, 4>, ROCDL_ConcreteVector<I32, 8>, ROCDL_ConcreteVector<F32, 4>>;
def ROCDL_smfmac_f32_32x32x32_bf16 : ROCDL_Smfmac_IntrOp<"smfmac.f32.32x32x32.bf16", ROCDL_ConcreteVector<BF16, 8>, ROCDL_ConcreteVector<BF16, 16>, ROCDL_ConcreteVector<F32, 16>>;
def ROCDL_smfmac_f32_32x32x32_f16 : ROCDL_Smfmac_IntrOp<"smfmac.f32.32x32x32.f16", ROCDL_ConcreteVector<F16, 8>, ROCDL_ConcreteVector<F16, 16>, ROCDL_ConcreteVector<F32, 16>>;
def ROCDL_smfmac_i32_32x32x64_i8 : ROCDL_Smfmac_IntrOp<"smfmac.i32.32x32x64.i8", ROCDL_ConcreteVector<I32, 4>, ROCDL_ConcreteVector<I32, 8>, ROCDL_ConcreteVector<I32, 16>>;
def ROCDL_smfmac_f32_32x32x64_bf8_bf8 : ROCDL_Smfmac_IntrOp<"smfmac.f32.32x32x64.bf8.bf8", ROCDL_ConcreteVector<I32, 4>, ROCDL_ConcreteVector<I32, 8>, ROCDL_ConcreteVector<F32, 16>>;
def ROCDL_smfmac_f32_32x32x64_bf8_fp8 : ROCDL_Smfmac_IntrOp<"smfmac.f32.32x32x64.bf8.fp8", ROCDL_ConcreteVector<I32, 4>, ROCDL_ConcreteVector<I32, 8>, ROCDL_ConcreteVector<F32, 16>>;
def ROCDL_smfmac_f32_32x32x64_fp8_bf8 : ROCDL_Smfmac_IntrOp<"smfmac.f32.32x32x64.fp8.bf8", ROCDL_ConcreteVector<I32, 4>, ROCDL_ConcreteVector<I32, 8>, ROCDL_ConcreteVector<F32, 16>>;
def ROCDL_smfmac_f32_32x32x64_fp8_fp8 : ROCDL_Smfmac_IntrOp<"smfmac.f32.32x32x64.fp8.fp8", ROCDL_ConcreteVector<I32, 4>, ROCDL_ConcreteVector<I32, 8>, ROCDL_ConcreteVector<F32, 16>>;
} // let partition = ROCDL_MfmaPartition

//===---------------------------------------------------------------------===//
// WMMA intrinsics

// Most (S)WMMA intrinsics declare `b` with the type of `a`, `c` with the type
// of the result, or both, instead of overloading them. Mismatched types would
// produce an ill-typed intrinsic call.
defvar ROCDL_WMMA_ABMatch = [AllTypesMatch<["a", "b"]>];
defvar ROCDL_WMMA_CDMatch = [AllTypesMatch<["c", "res"]>];
defvar ROCDL_WMMA_ABCDMatch = !listconcat(ROCDL_WMMA_ABMatch, ROCDL_WMMA_CDMatch);

let partition = ROCDL_WmmaPartition in {
class ROCDL_WMMA_IntrOp<string mnemonic, Type AB, Type CD> : ROCDL_IntrOp<mnemonic,
    [0], [0], ROCDL_WMMA_ABCDMatch, 1, 0, 0, 0, [], []>,
  Arguments<(ins
             LLVM_ScalarOrVectorOf<AB>:$a,
             LLVM_ScalarOrVectorOf<AB>:$b,
             LLVM_ScalarOrVectorOf<CD>:$c)> {
  let results = (outs LLVM_ScalarOrVectorOf<CD>:$res);
  let assemblyFormat = [{
    $a `,` $b `,` $c attr-dict `:` functional-type(operands, $res)
  }];
  let description = [{
    Wave Matrix Multiply-Accumulate (WMMA) intrinsic.

    Example:
    ```mlir
    // WMMA with f16 inputs and f32 accumulator.
    %r = rocdl.wmma.f32.16x16x16.f16 %a, %b, %c :
      (vector<16xf16>, vector<16xf16>, vector<8xf32>) -> vector<8xf32>
    ```
  }];
}

class ROCDL_WMMA_Opsel_IntrOp<string mnemonic, Type AB, Type CD> : ROCDL_IntrOp<mnemonic,
    [0], [1], ROCDL_WMMA_ABCDMatch, 1, 0, 0, 0, [3], ["opsel"]>,
  Arguments<(ins
             LLVM_ScalarOrVectorOf<AB>:$a,
             LLVM_ScalarOrVectorOf<AB>:$b,
             LLVM_ScalarOrVectorOf<CD>:$c,
             DefaultValuedAttr<I1Attr, "0">:$opsel)> {
  let results = (outs LLVM_ScalarOrVectorOf<CD>:$res);
  let assemblyFormat = [{
    $a `,` $b `,` $c prop-dict attr-dict `:` functional-type(operands, $res)
  }];
  let description = [{
    Wave Matrix Multiply-Accumulate (WMMA) with output operand selection.

    Example:
    ```mlir
    // WMMA f16 with opsel control.
    %r = rocdl.wmma.f16.16x16x16.f16 %a, %b, %c :
      (vector<16xf16>, vector<16xf16>, vector<16xf16>) -> vector<16xf16>
    ```
  }];
}

// The tied variants (gfx11 only) of the opsel WMMAs. `exampleType` is the
// element type used in the documentation example.
class ROCDL_WMMA_Opsel_Tied_IntrOp<string mnemonic, Type ABCD, string exampleType> :
    ROCDL_WMMA_Opsel_IntrOp<mnemonic, ABCD, ABCD> {
  defvar vecType = "vector<16x" # exampleType # ">";
  let description = [{
    Wave Matrix Multiply-Accumulate (WMMA) with output operand selection, with
    the result tied to the accumulator `c`. The product is written to the
    16-bit halves of the result registers selected by `opsel`, and the other
    halves are preserved from `c`. In the untied op, they are undefined.

    Example:
    ```mlir
    %r = rocdl.}] # mnemonic # [{ %a, %b, %c <{opsel = true}> :
      (}] # vecType # [{, }] # vecType # [{, }] # vecType # [{) -> }] # vecType # [{
    ```
  }];
}

class ROCDL_WMMA_IU_IntrOp<string mnemonic, Type AB, Type CD> : ROCDL_IntrOp<mnemonic,
    [0], [1], ROCDL_WMMA_ABCDMatch, 1, 0, 0, 0, [0, 2, 5], ["signA", "signB", "clamp"]>,
  Arguments<(ins
             DefaultValuedAttr<I1Attr, "0">:$signA,
             LLVM_ScalarOrVectorOf<AB>:$a,
             DefaultValuedAttr<I1Attr, "0">:$signB,
             LLVM_ScalarOrVectorOf<AB>:$b,
             LLVM_ScalarOrVectorOf<CD>:$c,
             DefaultValuedAttr<I1Attr, "0">:$clamp)> {
  let results = (outs LLVM_ScalarOrVectorOf<CD>:$res);
  let assemblyFormat = [{
    $a `,` $b `,` $c prop-dict attr-dict `:` functional-type(operands, $res)
  }];
  let description = [{
    Wave Matrix Multiply-Accumulate (WMMA) for integer types with
    sign and clamp control.

    Example:
    ```mlir
    // WMMA i32 with unsigned i8 inputs.
    %r = rocdl.wmma.i32.16x16x16.iu8 %a, %b, %c
      {signA = false, signB = false, clamp = false} :
      (vector<4xi32>, vector<4xi32>, vector<8xi32>) -> vector<8xi32>
    ```
  }];
}

class ROCDL_WMMA_ModsAll_Reuse_IntrOp<string mnemonic, Type AB, Type CD> : ROCDL_IntrOp<mnemonic,
    [0], [1], ROCDL_WMMA_ABCDMatch, 1, 0, 0, 0, [0, 2, 4, 6, 7], ["signA", "signB","modC","reuseA","reuseB"]>,
  Arguments<(ins
             DefaultValuedAttr<I1Attr, "0">:$signA,
             LLVM_ScalarOrVectorOf<AB>:$a,
             DefaultValuedAttr<I1Attr, "0">:$signB,
             LLVM_ScalarOrVectorOf<AB>:$b,
             DefaultValuedAttr<ROCDL_WMMACModifierAttr,
                 "::mlir::ROCDL::WMMACModifier::none">:$modC,
             LLVM_ScalarOrVectorOf<CD>:$c,
             DefaultValuedAttr<I1Attr, "0">:$reuseA,
             DefaultValuedAttr<I1Attr, "0">:$reuseB)> {
  let results = (outs LLVM_ScalarOrVectorOf<CD>:$res);
  let assemblyFormat = [{
    $a `,` $b `,` $c `,` `modC` `=` enum($modC) prop-dict attr-dict `:`
    functional-type(operands, $res)
  }];
  let description = [{
    Wave Matrix Multiply-Accumulate (WMMA) with sign, modC, and reuse controls.

    Example:
    ```mlir
    // WMMA f32 with f16 inputs and reuse controls.
    %r = rocdl.wmma.f32.16x16x32.f16 %a, %b, %c, modC = none :
      (vector<16xf16>, vector<16xf16>, vector<8xf32>) -> vector<8xf32>
    ```
  }];
}

class ROCDL_WMMA_ModsC_IntrOp<string mnemonic, Type AB, Type CD> : ROCDL_IntrOp<mnemonic,
    [0], [0], ROCDL_WMMA_ABCDMatch, 1, 0, 0, 0, [2, 4, 5], ["modC","reuseA","reuseB"]>,
  Arguments<(ins
             LLVM_ScalarOrVectorOf<AB>:$a,
             LLVM_ScalarOrVectorOf<AB>:$b,
             DefaultValuedAttr<ROCDL_WMMACModifierAttr,
                 "::mlir::ROCDL::WMMACModifier::none">:$modC,
             LLVM_ScalarOrVectorOf<CD>:$c,
             DefaultValuedAttr<I1Attr, "0">:$reuseA,
             DefaultValuedAttr<I1Attr, "0">:$reuseB)> {
  let results = (outs LLVM_ScalarOrVectorOf<CD>:$res);
  let assemblyFormat = [{
    $a `,` $b `,` $c `,` `modC` `=` enum($modC) prop-dict attr-dict `:`
    functional-type(operands, $res)
  }];
  let description = [{
    Wave Matrix Multiply-Accumulate (WMMA) with modC and reuse controls.

    Example:
    ```mlir
    // WMMA f32 with fp8 inputs and modC/reuse controls.
    %r = rocdl.wmma.f32.16x16x64.fp8_fp8 %a, %b, %c, modC = none :
      (vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
    ```
  }];
}

class ROCDL_WMMA_ModsC_Diff_IntrOp<string mnemonic, Type AB, Type C, Type D> : ROCDL_IntrOp<mnemonic,
    [0], [0, 3], ROCDL_WMMA_ABMatch, 1, 0, 0, 0, [2, 4, 5], ["modC","reuseA","reuseB"]>,
  Arguments<(ins
             LLVM_ScalarOrVectorOf<AB>:$a,
             LLVM_ScalarOrVectorOf<AB>:$b,
             DefaultValuedAttr<ROCDL_WMMACModifierAttr,
                 "::mlir::ROCDL::WMMACModifier::none">:$modC,
             LLVM_ScalarOrVectorOf<C>:$c,
             DefaultValuedAttr<I1Attr, "0">:$reuseA,
             DefaultValuedAttr<I1Attr, "0">:$reuseB)> {
  let results = (outs LLVM_ScalarOrVectorOf<D>:$res);
  let assemblyFormat = [{
    $a `,` $b `,` $c `,` `modC` `=` enum($modC) prop-dict attr-dict `:`
    functional-type(operands, $res)
  }];
  let description = [{
    Wave Matrix Multiply-Accumulate (WMMA) with different C and D types.

    Example:
    ```mlir
    // WMMA bf16 output from f32 accumulator with bf16 inputs.
    %r = rocdl.wmma.bf16f32.16x16x32.bf16 %a, %b, %c, modC = none :
      (vector<16xbf16>, vector<16xbf16>, vector<8xf32>) -> vector<16xbf16>
    ```
  }];
}

class ROCDL_WMMA_ModsABClamp_IntrOp<string mnemonic, Type AB, Type CD> : ROCDL_IntrOp<mnemonic,
    [0], [1], ROCDL_WMMA_ABCDMatch, 1, 0, 0, 0, [0, 2, 5, 6, 7], ["signA", "signB", "reuseA","reuseB", "clamp"]>,
  Arguments<(ins
             DefaultValuedAttr<I1Attr, "0">:$signA,
             LLVM_ScalarOrVectorOf<AB>:$a,
             DefaultValuedAttr<I1Attr, "0">:$signB,
             LLVM_ScalarOrVectorOf<AB>:$b,
             LLVM_ScalarOrVectorOf<CD>:$c,
             DefaultValuedAttr<I1Attr, "0">:$reuseA,
             DefaultValuedAttr<I1Attr, "0">:$reuseB,
             DefaultValuedAttr<I1Attr, "0">:$clamp)> {
  let results = (outs LLVM_ScalarOrVectorOf<CD>:$res);
  let assemblyFormat = [{
    $a `,` $b `,` $c prop-dict attr-dict `:` functional-type(operands, $res)
  }];
  let description = [{
    Wave Matrix Multiply-Accumulate (WMMA) for integer types with
    sign, reuse, and clamp controls.

    Example:
    ```mlir
    // WMMA i32 with unsigned i8 inputs and reuse controls.
    %r = rocdl.wmma.i32.16x16x64.iu8 %a, %b, %c
      {signA = false, signB = false, reuseA = false, reuseB = false, clamp = false} :
      (vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi32>
    ```
  }];
}

// Overloaded operands: [1, 3] refers to LLVM intrinsic parameter positions where
// A is at position 1 and B is at position 3 (after format parameters).
class ROCDL_WMMA_Scale_IntrOp<string mnemonic, Type AB, Type CD, Type ScaleExpTy> : ROCDL_IntrOp<mnemonic,
    [0], [1, 3], ROCDL_WMMA_CDMatch, 1, 0, 0, 0, [0, 2, 4, 6, 7, 9, 10, 12, 13],
    ["fmtA", "fmtB", "modC", "scaleAType", "fmtScaleA",
     "scaleBType", "fmtScaleB", "reuseA", "reuseB"]>,
  Arguments<(ins
             DefaultValuedAttr<ROCDL_MatrixFormatAttr,
                 "::mlir::ROCDL::MatrixFormat::fp8_e4m3">:$fmtA,
             LLVM_ScalarOrVectorOf<AB>:$a,
             DefaultValuedAttr<ROCDL_MatrixFormatAttr,
                 "::mlir::ROCDL::MatrixFormat::fp8_e4m3">:$fmtB,
             LLVM_ScalarOrVectorOf<AB>:$b,
             DefaultValuedAttr<ROCDL_WMMACModifierAttr,
                 "::mlir::ROCDL::WMMACModifier::none">:$modC,
             LLVM_ScalarOrVectorOf<CD>:$c,
             DefaultValuedAttr<ROCDL_WMMAMatrixScaleAttr,
                 "::mlir::ROCDL::WMMAMatrixScale::row0">:$scaleAType,
             DefaultValuedAttr<ROCDL_WMMAMatrixScaleFormatAttr,
                 "::mlir::ROCDL::WMMAMatrixScaleFormat::e8">:$fmtScaleA,
             ScaleExpTy:$scaleA,
             DefaultValuedAttr<ROCDL_WMMAMatrixScaleAttr,
                 "::mlir::ROCDL::WMMAMatrixScale::row0">:$scaleBType,
             DefaultValuedAttr<ROCDL_WMMAMatrixScaleFormatAttr,
                 "::mlir::ROCDL::WMMAMatrixScaleFormat::e8">:$fmtScaleB,
             ScaleExpTy:$scaleB,
             DefaultValuedAttr<I1Attr, "0">:$reuseA,
             DefaultValuedAttr<I1Attr, "0">:$reuseB)> {
  let results = (outs LLVM_ScalarOrVectorOf<CD>:$res);
  let assemblyFormat = [{
    $a `,` $b `,` $c `,` $scaleA `,` $scaleB `,`
    `fmtA` `=` enum($fmtA) `,` `fmtB` `=` enum($fmtB) `,`
    `modC` `=` enum($modC) `,`
    `scaleAType` `=` enum($scaleAType) `,`
    `fmtScaleA` `=` enum($fmtScaleA) `,`
    `scaleBType` `=` enum($scaleBType) `,`
    `fmtScaleB` `=` enum($fmtScaleB)
    prop-dict attr-dict `:` functional-type(operands, $res)
  }];
  let description = [{
    Scaled Wave Matrix Multiply-Accumulate (WMMA) with per-operand scaling.

    Example:
    ```mlir
    // Scaled WMMA with f8f6f4 format inputs.
    %r = rocdl.wmma.scale.f32.16x16x128.f8f6f4 %a, %b, %c, %scaleA, %scaleB
      fmtA = fp8_e4m3, fmtB = fp8_e4m3, modC = none,
      scaleAType = row0, fmtScaleA = e8, scaleBType = row0, fmtScaleB = e8 :
      (vector<16xi32>, vector<16xi32>, vector<8xf32>, i32, i32) -> vector<8xf32>
    ```
  }];
}

class ROCDL_WMMA_Scale_F4_IntrOp<string mnemonic, Type AB, Type CD, Type ScaleExpTy> : ROCDL_IntrOp<mnemonic,
    [0], [0, 1], ROCDL_WMMA_CDMatch, 1, 0, 0, 0, [2, 4, 5, 7, 8, 10, 11],
    ["modC", "scaleAType", "fmtScaleA",
     "scaleBType", "fmtScaleB", "reuseA", "reuseB"]>,
  Arguments<(ins
             LLVM_ScalarOrVectorOf<AB>:$a,
             LLVM_ScalarOrVectorOf<AB>:$b,
             DefaultValuedAttr<ROCDL_WMMACModifierAttr,
                 "::mlir::ROCDL::WMMACModifier::none">:$modC,
             LLVM_ScalarOrVectorOf<CD>:$c,
             DefaultValuedAttr<ROCDL_WMMAMatrixScaleAttr,
                 "::mlir::ROCDL::WMMAMatrixScale::row0">:$scaleAType,
             DefaultValuedAttr<ROCDL_WMMAMatrixScaleFormatAttr,
                 "::mlir::ROCDL::WMMAMatrixScaleFormat::e8">:$fmtScaleA,
             ScaleExpTy:$scaleA,
             DefaultValuedAttr<ROCDL_WMMAMatrixScaleAttr,
                 "::mlir::ROCDL::WMMAMatrixScale::row0">:$scaleBType,
             DefaultValuedAttr<ROCDL_WMMAMatrixScaleFormatAttr,
                 "::mlir::ROCDL::WMMAMatrixScaleFormat::e8">:$fmtScaleB,
             ScaleExpTy:$scaleB,
             DefaultValuedAttr<I1Attr, "0">:$reuseA,
             DefaultValuedAttr<I1Attr, "0">:$reuseB)> {
  let results = (outs LLVM_ScalarOrVectorOf<CD>:$res);
  let assemblyFormat = [{
    $a `,` $b `,` $c `,` $scaleA `,` $scaleB `,`
    `modC` `=` enum($modC) `,`
    `scaleAType` `=` enum($scaleAType) `,`
    `fmtScaleA` `=` enum($fmtScaleA) `,`
    `scaleBType` `=` enum($scaleBType) `,`
    `fmtScaleB` `=` enum($fmtScaleB)
    prop-dict attr-dict `:` functional-type(operands, $res)
  }];
  let description = [{
    Scaled Wave Matrix Multiply-Accumulate (WMMA) for F4 format inputs.

    Example:
    ```mlir
    // Scaled WMMA with f4 format inputs.
    %r = rocdl.wmma.scale.f32.16x16x128.f4 %a, %b, %c, %scaleA, %scaleB
      modC = none, scaleAType = row0, fmtScaleA = e8,
      scaleBType = row0, fmtScaleB = e8 :
      (vector<8xi32>, vector<8xi32>, vector<8xf32>, i32, i32) -> vector<8xf32>
    ```
  }];
}

// Available from gfx11
def ROCDL_wmma_f32_16x16x16_f16 : ROCDL_WMMA_IntrOp<"wmma.f32.16x16x16.f16", /*Type AB=*/F16, /*Type CD=*/F32>;
def ROCDL_wmma_f32_16x16x16_bf16 : ROCDL_WMMA_IntrOp<"wmma.f32.16x16x16.bf16", AnyInteger, F32>;
def ROCDL_wmma_f16_16x16x16_f16 : ROCDL_WMMA_Opsel_IntrOp<"wmma.f16.16x16x16.f16", F16, F16>;
def ROCDL_wmma_bf16_16x16x16_bf16 : ROCDL_WMMA_Opsel_IntrOp<"wmma.bf16.16x16x16.bf16", AnyInteger, AnyInteger>;
def ROCDL_wmma_f16_16x16x16_f16_tied : ROCDL_WMMA_Opsel_Tied_IntrOp<"wmma.f16.16x16x16.f16.tied", F16, "f16">;
def ROCDL_wmma_bf16_16x16x16_bf16_tied : ROCDL_WMMA_Opsel_Tied_IntrOp<"wmma.bf16.16x16x16.bf16.tied", AnyInteger, "i16">;
def ROCDL_wmma_i32_16x16x16_iu8 : ROCDL_WMMA_IU_IntrOp<"wmma.i32.16x16x16.iu8", AnyInteger, AnyInteger>;
def ROCDL_wmma_i32_16x16x16_iu4 : ROCDL_WMMA_IU_IntrOp<"wmma.i32.16x16x16.iu4", AnyInteger, AnyInteger>;
// Available from gfx12
def ROCDL_wmma_f32_16x16x16_fp8_fp8 : ROCDL_WMMA_IntrOp<"wmma.f32.16x16x16.fp8_fp8", AnyInteger, F32>;
def ROCDL_wmma_f32_16x16x16_fp8_bf8 : ROCDL_WMMA_IntrOp<"wmma.f32.16x16x16.fp8_bf8", AnyInteger, F32>;
def ROCDL_wmma_f32_16x16x16_bf8_bf8 : ROCDL_WMMA_IntrOp<"wmma.f32.16x16x16.bf8_bf8", AnyInteger, F32>;
def ROCDL_wmma_f32_16x16x16_bf8_fp8 : ROCDL_WMMA_IntrOp<"wmma.f32.16x16x16.bf8_fp8", AnyInteger, F32>;
def ROCDL_wmma_i32_16x16x32_iu4 : ROCDL_WMMA_IU_IntrOp<"wmma.i32.16x16x32.iu4", AnyInteger, AnyInteger>;
// Available from gfx1250
def ROCDL_wmma_f32_16x16x4_f32 : ROCDL_WMMA_ModsC_IntrOp<"wmma.f32.16x16x4.f32", F32, F32>;
def ROCDL_wmma_f32_16x16x32_bf16 : ROCDL_WMMA_ModsC_IntrOp<"wmma.f32.16x16x32.bf16", BF16, F32>;
def ROCDL_wmma_f32_16x16x32_f16 : ROCDL_WMMA_ModsC_IntrOp<"wmma.f32.16x16x32.f16", F16, F32>;
def ROCDL_wmma_f16_16x16x32_f16 : ROCDL_WMMA_ModsC_IntrOp<"wmma.f16.16x16x32.f16", F16, F16>;
def ROCDL_wmma_bf16_16x16x32_bf16 : ROCDL_WMMA_ModsC_IntrOp<"wmma.bf16.16x16x32.bf16", BF16, BF16>;
def ROCDL_wmma_bf16f32_16x16x32_bf16 : ROCDL_WMMA_ModsC_Diff_IntrOp<"wmma.bf16f32.16x16x32.bf16", BF16, /*Type C=*/F32, /*Type D=*/BF16>;
def ROCDL_wmma_f32_16x16x64_fp8_fp8 : ROCDL_WMMA_ModsC_IntrOp<"wmma.f32.16x16x64.fp8_fp8", AnyInteger, F32>;
def ROCDL_wmma_f32_16x16x64_fp8_bf8 : ROCDL_WMMA_ModsC_IntrOp<"wmma.f32.16x16x64.fp8_bf8", AnyInteger, F32>;
def ROCDL_wmma_f32_16x16x64_bf8_fp8 : ROCDL_WMMA_ModsC_IntrOp<"wmma.f32.16x16x64.bf8_fp8", AnyInteger, F32>;
def ROCDL_wmma_f32_16x16x64_bf8_bf8 : ROCDL_WMMA_ModsC_IntrOp<"wmma.f32.16x16x64.bf8_bf8", AnyInteger, F32>;
def ROCDL_wmma_f16_16x16x64_fp8_fp8 : ROCDL_WMMA_ModsC_IntrOp<"wmma.f16.16x16x64.fp8_fp8", AnyInteger, F16>;
def ROCDL_wmma_f16_16x16x64_fp8_bf8 : ROCDL_WMMA_ModsC_IntrOp<"wmma.f16.16x16x64.fp8_bf8", AnyInteger, F16>;
def ROCDL_wmma_f16_16x16x64_bf8_fp8 : ROCDL_WMMA_ModsC_IntrOp<"wmma.f16.16x16x64.bf8_fp8", AnyInteger, F16>;
def ROCDL_wmma_f16_16x16x64_bf8_bf8 : ROCDL_WMMA_ModsC_IntrOp<"wmma.f16.16x16x64.bf8_bf8", AnyInteger, F16>;
def ROCDL_wmma_f32_16x16x128_fp8_fp8 : ROCDL_WMMA_ModsC_IntrOp<"wmma.f32.16x16x128.fp8_fp8", AnyInteger, F32>;
def ROCDL_wmma_f32_16x16x128_fp8_bf8 : ROCDL_WMMA_ModsC_IntrOp<"wmma.f32.16x16x128.fp8_bf8", AnyInteger, F32>;
def ROCDL_wmma_f32_16x16x128_bf8_fp8 : ROCDL_WMMA_ModsC_IntrOp<"wmma.f32.16x16x128.bf8_fp8", AnyInteger, F32>;
def ROCDL_wmma_f32_16x16x128_bf8_bf8 : ROCDL_WMMA_ModsC_IntrOp<"wmma.f32.16x16x128.bf8_bf8", AnyInteger, F32>;
def ROCDL_wmma_f16_16x16x128_fp8_fp8 : ROCDL_WMMA_ModsC_IntrOp<"wmma.f16.16x16x128.fp8_fp8", AnyInteger, F16>;
def ROCDL_wmma_f16_16x16x128_fp8_bf8 : ROCDL_WMMA_ModsC_IntrOp<"wmma.f16.16x16x128.fp8_bf8", AnyInteger, F16>;
def ROCDL_wmma_f16_16x16x128_bf8_fp8 : ROCDL_WMMA_ModsC_IntrOp<"wmma.f16.16x16x128.bf8_fp8", AnyInteger, F16>;
def ROCDL_wmma_f16_16x16x128_bf8_bf8 : ROCDL_WMMA_ModsC_IntrOp<"wmma.f16.16x16x128.bf8_bf8", AnyInteger, F16>;
def ROCDL_wmma_i32_16x16x64_iu8 : ROCDL_WMMA_ModsABClamp_IntrOp<"wmma.i32.16x16x64.iu8", AnyInteger, AnyInteger>;

// Scaled wmma intrinsics (available from gfx1250)
def ROCDL_wmma_scale_f32_16x16x128_f8f6f4   : ROCDL_WMMA_Scale_IntrOp<"wmma.scale.f32.16x16x128.f8f6f4", AnyInteger, F32, I32>;
def ROCDL_wmma_scale16_f32_16x16x128_f8f6f4 : ROCDL_WMMA_Scale_IntrOp<"wmma.scale16.f32.16x16x128.f8f6f4", AnyInteger, F32, I64>;
def ROCDL_wmma_scale_f32_32x16x128_f4       : ROCDL_WMMA_Scale_F4_IntrOp<"wmma.scale.f32.32x16x128.f4", AnyInteger, F32, I32>;
def ROCDL_wmma_scale16_f32_32x16x128_f4     : ROCDL_WMMA_Scale_F4_IntrOp<"wmma.scale16.f32.32x16x128.f4", AnyInteger, F32, I64>;
} // let partition = ROCDL_WmmaPartition

//===---------------------------------------------------------------------===//
// Dot product intrinsics (v_dot*)

let partition = ROCDL_DotPartition in {
class ROCDL_Dot_IntrOp<string mnemonic, ROCDL_NamedType A, ROCDL_NamedType B,
                       ROCDL_NamedType C> :
    ROCDL_ConcreteNonMemIntrOp<mnemonic, [Pure], 1, [3], ["clamp"]>,
  Arguments<(ins A:$a, B:$b, C:$c,
                 DefaultValuedAttr<I1Attr, "0">:$clamp)> {
  let results = (outs C:$res);
  let assemblyFormat = [{
    $a `,` $b `,` $c prop-dict attr-dict `:` functional-type(operands, $res)
  }];
  let description = [{
    Packed intra-lane dot-product with optional result clamping (`clamp`).
    Computes `res = sum_i a[i]*b[i] + c`, where `a` and `b` hold packed
    4/8/16-bit data (for `dot2`,`dot4`,`dot8`).

    Example:
    ```mlir
    %r = rocdl.}] # mnemonic # [{ %a, %b, %c {clamp = true} :
         (}] # A.typeName # [{, }] # B.typeName # [{, }] # C.typeName # [{) -> }]
         # C.typeName # [{
    ```
  }];
}

class ROCDL_Dot_NoClamp_IntrOp<string mnemonic, ROCDL_NamedType A,
                               ROCDL_NamedType B, ROCDL_NamedType C> :
    ROCDL_ConcreteNonMemIntrOp<mnemonic, [Pure], 1, [], []>,
  Arguments<(ins A:$a, B:$b, C:$c)> {
  let results = (outs C:$res);
  let assemblyFormat = [{
    $a `,` $b `,` $c attr-dict `:` functional-type(operands, $res)
  }];
  let description = [{
    Packed intra-lane dot-product with no clamp control.
    Computes `res = sum_i a[i]*b[i] + c`. Covers the full-f16/bf16
    accumulator forms (`fdot2.f16.f16`, `fdot2.bf16.bf16`) and the
    FP8/BF8 `dot4.f32.*` variants, whose hardware instructions have no
    CLAMP bit in their modifier word.

    Example:
    ```mlir
    %r = rocdl.}] # mnemonic # [{ %a, %b, %c : (}] # A.typeName # [{, }]
         # B.typeName # [{, }] # C.typeName # [{) -> }] # C.typeName # [{
    ```
  }];
}

class ROCDL_Sudot_IntrOp<string mnemonic> :
    ROCDL_ConcreteNonMemIntrOp<mnemonic, [Pure], 1, [0, 2, 5],
                               ["signA", "signB", "clamp"]>,
  Arguments<(ins DefaultValuedAttr<I1Attr, "0">:$signA,
                 I32:$a,
                 DefaultValuedAttr<I1Attr, "0">:$signB,
                 I32:$b,
                 I32:$c,
                 DefaultValuedAttr<I1Attr, "0">:$clamp)> {
  let results = (outs I32:$res);
  let assemblyFormat = [{
    $a `,` $b `,` $c prop-dict attr-dict `:` functional-type(operands, $res)
  }];
  let description = [{
    Mixed-signedness packed dot-product with per-operand sign controls.
    Computes `res = sum_i a[i]*b[i] + c`. Each lane of `a` is treated as
    signed when `signA = true`; when `signA = false`, the unsigned lane
    value is zero-extended into a wider signed integer. `signB` controls
    the same for `b`. `clamp` controls result clamping.

    These ops correspond to RDNA's unified mixed-sign `v_dot4_i32_iu8`
    and `v_dot8_i32_iu4` instructions (gfx11+).

    Example:
    ```mlir
    %r = rocdl.}] # mnemonic # [{ %a, %b, %c
           {signA = true, signB = false, clamp = true} :
         (i32, i32, i32) -> i32
    ```
  }];
}

// Available from gfx906.
def ROCDL_fdot2 : ROCDL_Dot_IntrOp<"fdot2",
    ROCDL_V2F16Type, ROCDL_V2F16Type, ROCDL_Scalar<F32>>;
def ROCDL_sdot2 : ROCDL_Dot_IntrOp<"sdot2",
    ROCDL_V2I16Type, ROCDL_V2I16Type, ROCDL_Scalar<I32>>;
def ROCDL_udot2 : ROCDL_Dot_IntrOp<"udot2",
    ROCDL_V2I16Type, ROCDL_V2I16Type, ROCDL_Scalar<I32>>;
def ROCDL_sdot4 : ROCDL_Dot_IntrOp<"sdot4",
    ROCDL_Scalar<I32>, ROCDL_Scalar<I32>, ROCDL_Scalar<I32>>;
def ROCDL_udot4 : ROCDL_Dot_IntrOp<"udot4",
    ROCDL_Scalar<I32>, ROCDL_Scalar<I32>, ROCDL_Scalar<I32>>;
def ROCDL_sdot8 : ROCDL_Dot_IntrOp<"sdot8",
    ROCDL_Scalar<I32>, ROCDL_Scalar<I32>, ROCDL_Scalar<I32>>;
def ROCDL_udot8 : ROCDL_Dot_IntrOp<"udot8",
    ROCDL_Scalar<I32>, ROCDL_Scalar<I32>, ROCDL_Scalar<I32>>;

// Available from gfx11.
def ROCDL_fdot2_f16_f16   : ROCDL_Dot_NoClamp_IntrOp<"fdot2.f16.f16",
    ROCDL_V2F16Type,  ROCDL_V2F16Type,  ROCDL_Scalar<F16>>;
def ROCDL_fdot2_bf16_bf16 : ROCDL_Dot_NoClamp_IntrOp<"fdot2.bf16.bf16",
    ROCDL_V2BF16Type, ROCDL_V2BF16Type, ROCDL_Scalar<BF16>>;
def ROCDL_sudot4 : ROCDL_Sudot_IntrOp<"sudot4">;
def ROCDL_sudot8 : ROCDL_Sudot_IntrOp<"sudot8">;

// Available from gfx11 and gfx950.
def ROCDL_fdot2_f32_bf16 : ROCDL_Dot_IntrOp<"fdot2.f32.bf16",
    ROCDL_V2BF16Type, ROCDL_V2BF16Type, ROCDL_Scalar<F32>>;

// Available from gfx12.
def ROCDL_dot4_f32_fp8_fp8 : ROCDL_Dot_NoClamp_IntrOp<"dot4.f32.fp8.fp8",
    ROCDL_Scalar<I32>, ROCDL_Scalar<I32>, ROCDL_Scalar<F32>>;
def ROCDL_dot4_f32_fp8_bf8 : ROCDL_Dot_NoClamp_IntrOp<"dot4.f32.fp8.bf8",
    ROCDL_Scalar<I32>, ROCDL_Scalar<I32>, ROCDL_Scalar<F32>>;
def ROCDL_dot4_f32_bf8_fp8 : ROCDL_Dot_NoClamp_IntrOp<"dot4.f32.bf8.fp8",
    ROCDL_Scalar<I32>, ROCDL_Scalar<I32>, ROCDL_Scalar<F32>>;
def ROCDL_dot4_f32_bf8_bf8 : ROCDL_Dot_NoClamp_IntrOp<"dot4.f32.bf8.bf8",
    ROCDL_Scalar<I32>, ROCDL_Scalar<I32>, ROCDL_Scalar<F32>>;
} // let partition = ROCDL_DotPartition

//===---------------------------------------------------------------------===//
// SWMMAC intrinsics

let partition = ROCDL_WmmaPartition in {
class ROCDL_SWMMAC_V0_IntrOp<string mnemonic, Type AB, Type CD> : ROCDL_IntrOp<mnemonic,
    [0], [0, 1, 3], ROCDL_WMMA_CDMatch, 1, 0, 0, 0, [], []>,
  Arguments<(ins
             LLVM_VectorOf<AB>:$a,
             LLVM_VectorOf<AB>:$b,
             LLVM_VectorOf<CD>:$c,
             I32:$index)> {
  let results = (outs LLVM_VectorOf<CD>:$res);
  let assemblyFormat = [{
    $a `,` $b `,` $c `,` $index attr-dict `:` functional-type(operands, $res)
  }];
}

class ROCDL_SWMMAC_V1_IntrOp<string mnemonic, Type A, Type B, Type CD> : ROCDL_IntrOp<mnemonic,
    [0], [0, 1, 3], ROCDL_WMMA_CDMatch, 1, 0, 0, 0, [], []>,
  Arguments<(ins
             LLVM_ScalarOrVectorOf<A>:$a,
             LLVM_ScalarOrVectorOf<B>:$b,
             LLVM_ScalarOrVectorOf<CD>:$c,
             I32:$index)> {
  let results = (outs LLVM_ScalarOrVectorOf<CD>:$res);
  let assemblyFormat = [{
    $a `,` $b `,` $c `,` $index attr-dict `:` functional-type(operands, $res)
  }];
}

class ROCDL_SWMMAC_V1_Reuse_IntrOp<string mnemonic, Type A, Type B, Type CD> : ROCDL_IntrOp<mnemonic,
    [0], [0, 1, 3], ROCDL_WMMA_CDMatch, 1, 0, 0, 0, [4, 5], ["reuseA", "reuseB"]>,
  Arguments<(ins
             LLVM_ScalarOrVectorOf<A>:$a,
             LLVM_ScalarOrVectorOf<B>:$b,
             LLVM_ScalarOrVectorOf<CD>:$c,
             I32:$index,
             DefaultValuedAttr<I1Attr, "0">:$reuseA,
             DefaultValuedAttr<I1Attr, "0">:$reuseB
             )> {
  let results = (outs LLVM_ScalarOrVectorOf<CD>:$res);
  let assemblyFormat = [{
    $a `,` $b `,` $c `,` $index prop-dict attr-dict `:` functional-type(operands, $res)
  }];
}

class ROCDL_SWMMAC_IU_IntrOp<string mnemonic, Type AB, Type CD> : ROCDL_IntrOp<mnemonic,
    [0], [1, 3, 5], ROCDL_WMMA_CDMatch, 1, 0, 0, 0, [0, 2, 6], ["signA", "signB", "clamp"]>,
  Arguments<(ins
             DefaultValuedAttr<I1Attr, "0">:$signA,
             LLVM_ScalarOrVectorOf<AB>:$a,
             DefaultValuedAttr<I1Attr, "0">:$signB,
             LLVM_ScalarOrVectorOf<AB>:$b,
             LLVM_ScalarOrVectorOf<CD>:$c,
             I32:$index,
             DefaultValuedAttr<I1Attr, "0">:$clamp)> {
  let results = (outs LLVM_ScalarOrVectorOf<CD>:$res);
  let assemblyFormat = [{
    $a `,` $b `,` $c `,` $index prop-dict attr-dict `:` functional-type(operands, $res)
  }];
}

class ROCDL_SWMMAC_ModsAB_IntrOp<string mnemonic, Type AB, Type CD> : ROCDL_IntrOp<mnemonic,
    [0], [1, 3, 5], ROCDL_WMMA_CDMatch, 1, 0, 0, 0, [0, 2, 6, 7], ["signA", "signB", "reuseA", "reuseB"]>,
  Arguments<(ins
             DefaultValuedAttr<I1Attr, "0">:$signA,
             LLVM_ScalarOrVectorOf<AB>:$a,
             DefaultValuedAttr<I1Attr, "0">:$signB,
             LLVM_ScalarOrVectorOf<AB>:$b,
             LLVM_ScalarOrVectorOf<CD>:$c,
             I32:$index,
             DefaultValuedAttr<I1Attr, "0">:$reuseA,
             DefaultValuedAttr<I1Attr, "0">:$reuseB)> {
  let results = (outs LLVM_ScalarOrVectorOf<CD>:$res);
  let assemblyFormat = [{
    $a `,` $b `,` $c `,` $index prop-dict attr-dict `:` functional-type(operands, $res)
  }];
}

class ROCDL_SWMMAC_ModsABClamp_IntrOp<string mnemonic, Type AB, Type CD> : ROCDL_IntrOp<mnemonic,
    [0], [1, 3, 5], ROCDL_WMMA_CDMatch, 1, 0, 0, 0, [0, 2, 6, 7, 8], ["signA", "signB", "reuseA", "reuseB", "clamp"]>,
  Arguments<(ins
             DefaultValuedAttr<I1Attr, "0">:$signA,
             LLVM_ScalarOrVectorOf<AB>:$a,
             DefaultValuedAttr<I1Attr, "0">:$signB,
             LLVM_ScalarOrVectorOf<AB>:$b,
             LLVM_ScalarOrVectorOf<CD>:$c,
             I32:$index,
             DefaultValuedAttr<I1Attr, "0">:$reuseA,
             DefaultValuedAttr<I1Attr, "0">:$reuseB,
             DefaultValuedAttr<I1Attr, "0">:$clamp)> {
  let results = (outs LLVM_ScalarOrVectorOf<CD>:$res);
  let assemblyFormat = [{
    $a `,` $b `,` $c `,` $index prop-dict attr-dict `:` functional-type(operands, $res)
  }];
}

// Available from gfx12
def ROCDL_swmmac_f32_16x16x32_f16 : ROCDL_SWMMAC_V0_IntrOp<"swmmac.f32.16x16x32.f16", F16, F32>;
def ROCDL_swmmac_f32_16x16x32_bf16 : ROCDL_SWMMAC_V0_IntrOp<"swmmac.f32.16x16x32.bf16", AnyInteger, F32>;
def ROCDL_swmmac_f16_16x16x32_f16 : ROCDL_SWMMAC_V0_IntrOp<"swmmac.f16.16x16x32.f16", F16, F16>;
def ROCDL_swmmac_bf16_16x16x32_bf16 : ROCDL_SWMMAC_V0_IntrOp<"swmmac.bf16.16x16x32.bf16", AnyInteger, AnyInteger>;
def ROCDL_swmmac_i32_16x16x32_iu8 : ROCDL_SWMMAC_IU_IntrOp<"swmmac.i32.16x16x32.iu8", AnyInteger, AnyInteger>;
def ROCDL_swmmac_i32_16x16x32_iu4 : ROCDL_SWMMAC_IU_IntrOp<"swmmac.i32.16x16x32.iu4", AnyInteger, AnyInteger>;
def ROCDL_swmmac_i32_16x16x64_iu4 : ROCDL_SWMMAC_IU_IntrOp<"swmmac.i32.16x16x64.iu4", AnyInteger, AnyInteger>;
def ROCDL_swmmac_f32_16x16x32_fp8_fp8 : ROCDL_SWMMAC_V1_IntrOp<"swmmac.f32.16x16x32.fp8.fp8", AnyInteger, AnyInteger, F32>;
def ROCDL_swmmac_f32_16x16x32_fp8_bf8 : ROCDL_SWMMAC_V1_IntrOp<"swmmac.f32.16x16x32.fp8.bf8", AnyInteger, AnyInteger, F32>;
def ROCDL_swmmac_f32_16x16x32_bf8_fp8 : ROCDL_SWMMAC_V1_IntrOp<"swmmac.f32.16x16x32.bf8.fp8", AnyInteger, AnyInteger, F32>;
def ROCDL_swmmac_f32_16x16x32_bf8_bf8 : ROCDL_SWMMAC_V1_IntrOp<"swmmac.f32.16x16x32.bf8.bf8", AnyInteger, AnyInteger, F32>;

// Available from gfx1250
def ROCDL_swmmac_f32_16x16x64_f16 : ROCDL_SWMMAC_ModsAB_IntrOp<"swmmac.f32.16x16x64.f16", F16, F32>;
def ROCDL_swmmac_f32_16x16x64_bf16 : ROCDL_SWMMAC_ModsAB_IntrOp<"swmmac.f32.16x16x64.bf16", BF16, F32>;
def ROCDL_swmmac_f16_16x16x64_f16 : ROCDL_SWMMAC_ModsAB_IntrOp<"swmmac.f16.16x16x64.f16", F16, F16>;
def ROCDL_swmmac_bf16_16x16x64_bf16 : ROCDL_SWMMAC_ModsAB_IntrOp<"swmmac.bf16.16x16x64.bf16", BF16, BF16>;
def ROCDL_swmmac_bf16f32_16x16x64_bf16 : ROCDL_SWMMAC_ModsAB_IntrOp<"swmmac.bf16f32.16x16x64.bf16", BF16, F32>;
def ROCDL_swmmac_f32_16x16x128_fp8_fp8 : ROCDL_SWMMAC_V1_Reuse_IntrOp<"swmmac.f32.16x16x128.fp8.fp8", AnyInteger, AnyInteger, F32>;
def ROCDL_swmmac_f32_16x16x128_fp8_bf8 : ROCDL_SWMMAC_V1_Reuse_IntrOp<"swmmac.f32.16x16x128.fp8.bf8", AnyInteger, AnyInteger, F32>;
def ROCDL_swmmac_f32_16x16x128_bf8_fp8 : ROCDL_SWMMAC_V1_Reuse_IntrOp<"swmmac.f32.16x16x128.bf8.fp8", AnyInteger, AnyInteger, F32>;
def ROCDL_swmmac_f32_16x16x128_bf8_bf8 : ROCDL_SWMMAC_V1_Reuse_IntrOp<"swmmac.f32.16x16x128.bf8.bf8", AnyInteger, AnyInteger, F32>;
def ROCDL_swmmac_f16_16x16x128_fp8_fp8 : ROCDL_SWMMAC_V1_Reuse_IntrOp<"swmmac.f16.16x16x128.fp8.fp8", AnyInteger, AnyInteger, F16>;
def ROCDL_swmmac_f16_16x16x128_fp8_bf8 : ROCDL_SWMMAC_V1_Reuse_IntrOp<"swmmac.f16.16x16x128.fp8.bf8", AnyInteger, AnyInteger, F16>;
def ROCDL_swmmac_f16_16x16x128_bf8_fp8 : ROCDL_SWMMAC_V1_Reuse_IntrOp<"swmmac.f16.16x16x128.bf8.fp8", AnyInteger, AnyInteger, F16>;
def ROCDL_swmmac_f16_16x16x128_bf8_bf8 : ROCDL_SWMMAC_V1_Reuse_IntrOp<"swmmac.f16.16x16x128.bf8.bf8", AnyInteger, AnyInteger, F16>;
def ROCDL_swmmac_i32_16x16x128_iu8 : ROCDL_SWMMAC_ModsABClamp_IntrOp<"swmmac.i32.16x16x128.iu8", AnyInteger, AnyInteger>;
} // let partition = ROCDL_WmmaPartition

//===---------------------------------------------------------------------===//
// LDS transpose intrinsics (available in GFX950)

let partition = ROCDL_MemoryPartition in {
class ROCDL_LDS_Read_Tr_IntrOp<string mnemonic> :
  ROCDL_IntrOp<mnemonic, [1], [], [], 1, 0, 1> {
  dag args = (ins Arg<ROCDLBufferLDS, "", [MemRead]>:$ptr);
  let arguments = !con(args, baseArgs);
  let assemblyFormat = "$ptr prop-dict attr-dict `:` type($ptr) `->` type($res)";
  let extraClassDefinition = [{
    ::llvm::SmallVector<::mlir::Value> $cppClass::getAccessedOperands() {
      return {getPtr()};
    }
  }];
}

def ROCDL_ds_read_tr4_b64 : ROCDL_LDS_Read_Tr_IntrOp<"ds.read.tr4.b64">;
def ROCDL_ds_read_tr8_b64 : ROCDL_LDS_Read_Tr_IntrOp<"ds.read.tr8.b64">;
def ROCDL_ds_read_tr6_b96 : ROCDL_LDS_Read_Tr_IntrOp<"ds.read.tr6.b96">;
def ROCDL_ds_read_tr16_b64 : ROCDL_LDS_Read_Tr_IntrOp<"ds.read.tr16.b64">;
} // let partition = ROCDL_MemoryPartition

//===---------------------------------------------------------------------===//
// Glb/DS load-transpose intrinsics (available in GFX1250+)

class AddrKind<string n, int s> {
  string name = n;
  int space = s;
}
def GlobalAddrKind : AddrKind<"global", 1>;
def DSAddrKind : AddrKind<"ds", 3>;

class ROCDL_TrLoadOpMeta<AddrKind kind, int inElemBits, int outElemBits> {
  AddrKind addrKind = kind;
  string inBits = !cast<string>(inElemBits);
  string outBits = !cast<string>(outElemBits);
  string inBitsEnc = !if(!eq(addrKind.space, 1),
                     !if(!or(!eq(inElemBits, 8), !eq(inElemBits, 16)), "", inBits), inBits);
  string mnemonic = addrKind.name # ".load.tr" # inBitsEnc # ".b" # outBits;
}

let partition = ROCDL_MemoryPartition in {
class ROCDL_TrLoadOp<ROCDL_TrLoadOpMeta meta> :
  ROCDL_IntrOp<meta.mnemonic, [1], [], [], 1, 0, 1> {

  dag args = (ins Arg<LLVM_PointerInAddressSpace<meta.addrKind.space>, "", [MemRead]>:$ptr);
  let arguments = !con(args, baseArgs);
  let summary = "Loads and transposes a matrix from " # meta.addrKind.name # " memory to registers (available in gfx1250+).";
  let description = [{
    Load a matrix of }] # meta.inBits # [{-bit data from the }] # meta.addrKind.name # [{ memory,
    transpose data between row-major and column-major order,
    and store the result into a }] # meta.outBits # [{-bit vector register.

    Available in gfx1250+.

    Example (concrete mnemonics depend on address space and element size):
    ```mlir
    // 64-bit transpose load from global memory.
    %0 = rocdl.global.load.tr4.b64 %ptr : !llvm.ptr<1> -> vector<2xi32>

    // 128-bit transpose load from global memory with f16 result.
    %1 = rocdl.global.load.tr.b128 %ptr : !llvm.ptr<1> -> vector<8xf16>

    // 64-bit transpose load from LDS.
    %2 = rocdl.ds.load.tr4.b64 %ptr : !llvm.ptr<3> -> vector<2xi32>

    // 128-bit transpose load from LDS with bf16 result.
    %3 = rocdl.ds.load.tr16.b128 %ptr : !llvm.ptr<3> -> vector<8xbf16>
    ```
  }];
  let assemblyFormat = "$ptr prop-dict attr-dict `:` qualified(type($ptr)) `->` type($res)";
  let extraClassDefinition = [{
    ::llvm::SmallVector<::mlir::Value> $cppClass::getAccessedOperands() {
      return {getPtr()};
    }
  }];
}

def ROCDL_GlobalLoadTr4_B64 : ROCDL_TrLoadOp<ROCDL_TrLoadOpMeta<GlobalAddrKind, 4, 64>>;
def ROCDL_GlobalLoadTr8_B64 : ROCDL_TrLoadOp<ROCDL_TrLoadOpMeta<GlobalAddrKind, 8, 64>>;
def ROCDL_GlobalLoadTr6_B96 : ROCDL_TrLoadOp<ROCDL_TrLoadOpMeta<GlobalAddrKind, 6, 96>>;
def ROCDL_GlobalLoadTr8_B128 : ROCDL_TrLoadOp<ROCDL_TrLoadOpMeta<GlobalAddrKind, 16, 128>>;

def ROCDL_DsLoadTr4_B64 : ROCDL_TrLoadOp<ROCDL_TrLoadOpMeta<DSAddrKind, 4, 64>>;
def ROCDL_DsLoadTr8_B64 : ROCDL_TrLoadOp<ROCDL_TrLoadOpMeta<DSAddrKind, 8, 64>>;
def ROCDL_DsLoadTr6_B96 : ROCDL_TrLoadOp<ROCDL_TrLoadOpMeta<DSAddrKind, 6, 96>>;
def ROCDL_DsLoadTr16_B128 : ROCDL_TrLoadOp<ROCDL_TrLoadOpMeta<DSAddrKind, 16, 128>>;
} // let partition = ROCDL_MemoryPartition

//===---------------------------------------------------------------------===//
// Load to LDS intrinsic (available in GFX9 and GFX10)
//===---------------------------------------------------------------------===//

let partition = ROCDL_LDSDMAPartition in {
def ROCDL_LoadToLDSOp :
  ROCDL_IntrOp<"load.to.lds", [], [0], [], 0, 0, 1, 0, [2, 3, 4], ["size", "offset", "aux"]> {
  dag args = (ins Arg<LLVM_AnyPointer, "", [MemRead]>:$globalPtr,
                 Arg<ROCDLBufferLDS, "", [MemWrite]>:$ldsPtr,
                 I32Attr:$size,
                 I32Attr:$offset,
                 ROCDL_DefaultCachePolicyAttr<ROCDL_PreGfx12CachePolicyCompatAttr>:$aux);
  let arguments = !con(args, baseArgs);
  let assemblyFormat = [{
    $globalPtr `,`  $ldsPtr `,` $size `,` $offset `,`
    custom<CachePolicy>($aux)
    prop-dict attr-dict `:` type($globalPtr)
  }];
  let extraClassDefinition = [{
    ::llvm::SmallVector<::mlir::Value> $cppClass::getAccessedOperands() {
      return {getGlobalPtr(), getLdsPtr()};
    }
  }];
}

def ROCDL_LoadAsyncToLDSOp :
  ROCDL_IntrOp<"load.async.to.lds", [], [0], [], 0, 0, 1, 0, [2, 3, 4], ["size", "offset", "aux"]> {
  dag args = (ins Arg<LLVM_AnyPointer, "", [MemRead]>:$globalPtr,
                 Arg<ROCDLBufferLDS, "", [MemWrite]>:$ldsPtr,
                 I32Attr:$size,
                 I32Attr:$offset,
                 ROCDL_DefaultCachePolicyAttr<ROCDL_PreGfx12CachePolicyCompatAttr>:$aux);
  let arguments = !con(args, baseArgs);
  let assemblyFormat = [{
    $globalPtr `,`  $ldsPtr `,` $size `,` $offset `,`
    custom<CachePolicy>($aux)
    prop-dict attr-dict `:` qualified(type($globalPtr)) `,` qualified(type($ldsPtr))
  }];
  let extraClassDefinition = [{
    ::llvm::SmallVector<::mlir::Value> $cppClass::getAccessedOperands() {
      return {getGlobalPtr(), getLdsPtr()};
    }
  }];

  let summary = "Gathering load to LDS that requires explicit async memory tracking";
  let description = [{
    Load `size` bytes (the valid sizes vary by architecture) from the global memory
    pointed to by `globalPtr` and put them at `ldsPtr`, concantenating (and applying
    padding for sizes less than 4 bytes, along with padding out 12-byte reads
    to 16-byte writes). The value of `globalPtr` can vary between lanes, while
    `sharedPtr` must be subgroup-uniform (the values from each lane are concatentated
    before being written to LDS with appropriate padding applied.)

    `offset` is a constant offset applied to **both** pointers, and `aux` sets the cache
    policy. Unlike `rocdl.load.to.lds`, the compiler will not automatically inserts waits
    for this load to complete at the point it thinks you're using a region of LDS you've
    stored values to - you need to use the `rocdl.asyncmark` and `rocdl.wait.asyncmark`
    operations to explicitly group these operations and wait for their completion.

    Available on gfx10 and earlier with varying supported values of `size`.

    Example:
    ```mlir
    // Async load 4 bytes from global pointer to LDS.
    rocdl.load.async.to.lds %global, %shared, 4, 0, 0 : !llvm.ptr<1>, !llvm.ptr<3>

    // Async load 4 bytes from fat buffer pointer to LDS.
    rocdl.load.async.to.lds %fatBuffer, %shared, 4, 0, 0 : !llvm.ptr<7>, !llvm.ptr<3>
    ```
  }];
}

def ROCDL_GlobalLoadLDSOp :
  ROCDL_IntrOp<"global.load.lds", [], [], [], 0, 0, 1, 0, [2, 3, 4], ["size", "offset", "aux"]> {
  dag args = (ins Arg<ROCDLGlobalBuffer, "", [MemRead]>:$globalPtr,
                 Arg<ROCDLBufferLDS, "", [MemWrite]>:$ldsPtr,
                 I32Attr:$size,
                 I32Attr:$offset,
                 ROCDL_DefaultCachePolicyAttr<ROCDL_PreGfx12CachePolicyCompatAttr>:$aux);
  let arguments = !con(args, baseArgs);
  let assemblyFormat = [{
    $globalPtr `,`  $ldsPtr `,` $size `,` $offset `,`
    custom<CachePolicy>($aux)
    prop-dict attr-dict
  }];
  let extraClassDefinition = [{
    ::llvm::SmallVector<::mlir::Value> $cppClass::getAccessedOperands() {
      return {getGlobalPtr(), getLdsPtr()};
    }
  }];
}

def ROCDL_GlobalLoadAsyncLDSOp :
  ROCDL_IntrOp<"global.load.async.lds", [], [], [], 0, 0, 1, 0, [2, 3, 4], ["size", "offset", "aux"]> {
  dag args = (ins Arg<ROCDLGlobalBuffer, "", [MemRead]>:$globalPtr,
                 Arg<ROCDLBufferLDS, "", [MemWrite]>:$ldsPtr,
                 I32Attr:$size,
                 I32Attr:$offset,
                 ROCDL_DefaultCachePolicyAttr<ROCDL_PreGfx12CachePolicyCompatAttr>:$aux);
  let arguments = !con(args, baseArgs);
  let assemblyFormat = [{
    $globalPtr `,`  $ldsPtr `,` $size `,` $offset `,`
    custom<CachePolicy>($aux)
    prop-dict attr-dict `:` qualified(type($globalPtr)) `,` qualified(type($ldsPtr))
  }];
  let extraClassDefinition = [{
    ::llvm::SmallVector<::mlir::Value> $cppClass::getAccessedOperands() {
      return {getGlobalPtr(), getLdsPtr()};
    }
  }];

  let summary = "Version of rocdl.load.async.to.lds specialized to global pointers";
  let description = [{
    This operation works identically to `rocdl.load.async.to.lds` except that the
    global pointer argument is limited to pointers in address space 1 (pure global
    pointers) instead of also allowing fat buffer pointers.

    Available on gfx9 and gfx10.

    For the operation introduced in gfx1250, see `rocdl.global.load.async.to.lds.bN`.

    Example:
    ```mlir
    // Async load from global pointer to LDS (address space 1 only).
    rocdl.load.async.to.lds %global, %shared, 4, 0, 0 : !llvm.ptr<1>, !llvm.ptr<3>
    ```
  }];
}

//===---------------------------------------------------------------------===//
// Async load to LDS intrinsic (available in GFX1250)
//===---------------------------------------------------------------------===//

foreach bitsVal = [8, 32, 64, 128] in {
  defvar bitsStr = "b" # !cast<string>(bitsVal);
  def ROCDL_GlobalLoadAsyncToLDS # !toupper(bitsStr) # Op :
    ROCDL_IntrOp<"global.load.async.to.lds." # bitsStr, [], [], [], 0, 0, 1, 0, [2, 3], ["offset", "aux"]> {
    dag args = (ins Arg<ROCDLGlobalBuffer, "", [MemRead]>:$globalPtr,
                   Arg<ROCDLBufferLDS, "", [MemWrite]>:$ldsPtr,
                   I32Attr:$offset,
                   ROCDL_DefaultCachePolicyAttr<ROCDL_Gfx12NonAtomicCachePolicyCompatAttr>:$aux);
    let arguments = !con(args, baseArgs);
    let assemblyFormat = [{
      $globalPtr `,`  $ldsPtr `,` $offset `,`
      custom<CachePolicy>($aux)
      prop-dict attr-dict `:` qualified(type($globalPtr)) `,` qualified(type($ldsPtr))
    }];
    let description = [{
      Asynchronously loads }] # !cast<string>(bitsVal) # [{ bits of data from a global memory pointer
      to a Local Data Share (LDS) pointer.

      Available on gfx1250+.

      Example:
      ```mlir
      // Async }] # !cast<string>(bitsVal) # [{-bit load from global to LDS.
      rocdl.global.load.async.to.lds.}] # bitsStr # [{ %src, %dst, 0, 0 : !llvm.ptr<1>, !llvm.ptr<3>
      ```
    }];

    let extraClassDefinition = [{
      ::llvm::SmallVector<::mlir::Value> $cppClass::getAccessedOperands() {
        return {getGlobalPtr(), getLdsPtr()};
      }
    }];
  }
}

//===---------------------------------------------------------------------===//
// Async store from LDS intrinsic (available in GFX1250)
//===---------------------------------------------------------------------===//

foreach bitsVal = [8, 32, 64, 128] in {
  defvar bitsStr = "b" # !cast<string>(bitsVal);
  def ROCDL_GlobalStoreAsyncFromLDS # !toupper(bitsStr) # Op :
    ROCDL_IntrOp<"global.store.async.from.lds." # bitsStr, [], [], [], 0, 0, 1, 0, [2, 3], ["offset", "aux"]> {
    dag args = (ins Arg<ROCDLGlobalBuffer, "", [MemWrite]>:$globalPtr,
                   Arg<ROCDLBufferLDS, "", [MemRead]>:$ldsPtr,
                   I32Attr:$offset,
                   ROCDL_DefaultCachePolicyAttr<ROCDL_Gfx12NonAtomicCachePolicyCompatAttr>:$aux);
    let arguments = !con(args, baseArgs);
    let assemblyFormat = [{
      $globalPtr `,`  $ldsPtr `,` $offset `,`
      custom<CachePolicy>($aux)
      prop-dict attr-dict `:` qualified(type($globalPtr)) `,` qualified(type($ldsPtr))
    }];
    let description = [{
      Asynchronously stores }] # !cast<string>(bitsVal) # [{ bits of data from a Local Data Share (LDS)
      pointer to a global memory pointer.

      Available on gfx1250+.

      Example:
      ```mlir
      // Async }] # !cast<string>(bitsVal) # [{-bit store from LDS to global.
      rocdl.global.store.async.from.lds.}] # bitsStr # [{ %dst, %src, 0, 0 : !llvm.ptr<1>, !llvm.ptr<3>
      ```
    }];

    let extraClassDefinition = [{
      ::llvm::SmallVector<::mlir::Value> $cppClass::getAccessedOperands() {
        return {getGlobalPtr(), getLdsPtr()};
      }
    }];
  }
}

foreach bitsVal = [8, 32, 64, 128] in {
  defvar bitsStr = "b" # !cast<string>(bitsVal);
  def ROCDL_ClusterLoadAsyncToLDS # !toupper(bitsStr) # Op :
    ROCDL_IntrOp<"cluster.load.async.to.lds." # bitsStr, [], [], [], 0, 0, 1, 0, [2, 3], ["offset", "cpol"]> {
    dag args = (ins Arg<ROCDLGlobalBuffer, "", [MemRead]>:$globalPtr,
                   Arg<ROCDLBufferLDS, "", [MemWrite]>:$ldsPtr,
                   I32Attr:$offset,
                   ROCDL_DefaultCachePolicyAttr<ROCDL_Gfx12NonAtomicCachePolicyCompatAttr>:$cpol,
                   I32:$mask);
    let arguments = !con(args, baseArgs);
    let assemblyFormat = [{
      $globalPtr `,`  $ldsPtr `,` $offset `,`
      custom<CachePolicy>($cpol) `,` $mask
      prop-dict attr-dict `:` qualified(type($globalPtr)) `,` qualified(type($ldsPtr))
    }];
    let description = [{
      Broadcasts memory load of }] # !cast<string>(bitsVal) # [{ bits of data for a cluster of workgroups.

      Available on gfx1250+.

      Example:
      ```mlir
      // Cluster broadcast }] # !cast<string>(bitsVal) # [{-bit load to LDS.
      rocdl.cluster.load.async.to.lds.}] # bitsStr # [{ %src, %dst, 0, 0, %mask : !llvm.ptr<1>, !llvm.ptr<3>
      ```
    }];

    let extraClassDefinition = [{
      ::llvm::SmallVector<::mlir::Value> $cppClass::getAccessedOperands() {
        return {getGlobalPtr(), getLdsPtr()};
      }
    }];
  }
}

//===---------------------------------------------------------------------===//
// Tensor load/store intrinsics (available in GFX1250)
//===---------------------------------------------------------------------===//

// Base class for tensor load/store operations with 4 descriptor groups.
class ROCDL_TensorLDSIntrOp<string mnemonic> :
  ROCDL_IntrOp<mnemonic, [], [], [], 0, 0, 1, 0, [5], ["cachePolicy"]> {
  dag args = (ins ROCDL_V4I32Type:$dgroup0, ROCDL_V8I32Type:$dgroup1,
                  ROCDL_V4I32Type:$dgroup2, ROCDL_V4I32Type:$dgroup3,
                  ROCDL_V8I32Type:$dgroup4,
                  ROCDL_DefaultCachePolicyAttr<ROCDL_Gfx12NonAtomicCachePolicyCompatAttr>:$cachePolicy);
  let arguments = !con(args, baseArgs);
  let summary = "Base class for ROCDL tensor load/store to/from LDS.";
  let description = [{
    Moves tiles of tensor data between global memory and LDS. The tile is
    described by the $dgroup descriptors. 5 $dgroup descriptors allows for
    movement of up to 5D tensors. $cachePolicy describes the memory scope and an
    indicator of expected data re-use.

    This op is for gfx1250+ architectures.

    Example:
    ```mlir
    // Tensor load from global memory to LDS using 4 descriptor groups.
    rocdl.tensor.load.to.lds %dg0, %dg1, %dg2, %dg3, %dg4, 0 : vector<4xi32>, vector<8xi32>

    // Tensor store from LDS to global memory using 4 descriptor groups.
    rocdl.tensor.store.from.lds %dg0, %dg1, %dg2, %dg3, %dg4, 0 : vector<4xi32>, vector<8xi32>
    ```
  }];
  let assemblyFormat = [{
    $dgroup0 `,` $dgroup1 `,` $dgroup2 `,` $dgroup3 `,` $dgroup4 `,`
    custom<CachePolicy>($cachePolicy) prop-dict attr-dict
    `:` type($dgroup0) `,` type($dgroup1)
  }];
  let extraClassDefinition = [{
    SmallVector<Value> $cppClass::getAccessedOperands() {
      return {getDgroup0(), getDgroup1(), getDgroup2(), getDgroup3()};
    }
  }];
}

// Tensor load and store operations
def ROCDL_TensorLoadToLDSOp : ROCDL_TensorLDSIntrOp<"tensor.load.to.lds">;
def ROCDL_TensorStoreFromLDSOp : ROCDL_TensorLDSIntrOp<"tensor.store.from.lds">;
} // let partition = ROCDL_LDSDMAPartition

//===---------------------------------------------------------------------===//
// Operations on raw buffer resources (stride of 0, bounds checks either off or in
// raw buffer mode).
//===---------------------------------------------------------------------===//

def ROCDLBufferRsrc : LLVM_PointerInAddressSpace<8>;

let partition = ROCDL_BufferPartition in {
def ROCDL_MakeBufferRsrcOp :
  ROCDL_IntrOp<"make.buffer.rsrc", [0], [0, 2], [Pure], 1>,
  Arguments<(ins LLVM_AnyPointer:$base,
                 I16:$stride,
                 AnySignlessInteger:$numRecords,
                 I32:$flags)> {
  let results = (outs LLVM_AnyPointer:$res);
  let assemblyFormat = "operands attr-dict `:` type($base) `,` type($numRecords) `to` type($res)";
}

// Base class for loads from a raw buffer resource. `rsrcEffects` are the
// memory effects on the resource.
class ROCDL_RawPtrBufferLoadBase<string mnemonic, list<OpVariableDecorator> rsrcEffects> :
  ROCDL_IntrOp<mnemonic, [0], [], [], 1, 0, 1, 0, [3], ["aux"]> {
  dag args = (ins Arg<ROCDLBufferRsrc, "", rsrcEffects>:$rsrc,
                  I32:$offset,
                  I32:$soffset,
                  ROCDL_DefaultCachePolicyAttr<ROCDL_NonAtomicBufferCachePolicyCompatAttr>:$aux);
  let arguments = !con(args, baseArgs);
  let assemblyFormat = "$rsrc `,` $offset `,` $soffset `,` custom<CachePolicy>($aux) prop-dict attr-dict `:` type($res)";
  let extraClassDefinition = [{
    ::llvm::SmallVector<::mlir::Value> $cppClass::getAccessedOperands() {
      return {getRsrc()};
    }
  }];
}

def ROCDL_RawPtrBufferLoadOp :
  ROCDL_RawPtrBufferLoadBase<"raw.ptr.buffer.load", [MemRead]>;

def ROCDL_RawPtrAtomicBufferLoadOp :
  ROCDL_RawPtrBufferLoadBase<"raw.ptr.atomic.buffer.load", [MemRead, MemWrite]> {
  let description = [{
    Atomically loads a value from byte offset `offset + soffset` in the buffer
    described by `rsrc`. Unlike `rocdl.raw.ptr.buffer.load`, the load is
    atomic and may synchronize with other threads, so `rsrc` is modeled as both
    read and written, matching the LLVM intrinsic. `aux` is the cache policy,
    with the same encoding as `rocdl.raw.ptr.buffer.load`.

    Example:
    ```mlir
    %0 = rocdl.raw.ptr.atomic.buffer.load %rsrc, %offset, %soffset, 0 : i32
    ```
  }];
}

def ROCDL_PtrSBufferLoadOp :
  ROCDL_IntrOp<"ptr.s.buffer.load", [0], [], [], 1, 0, 1, 0, [2], ["aux"]> {
  dag args = (ins Arg<ROCDLBufferRsrc, "", [MemRead]>:$rsrc,
                  I32:$offset,
                  ROCDL_DefaultCachePolicyAttr<ROCDL_NonAtomicBufferCachePolicyCompatAttr>:$aux);
  let arguments = !con(args, baseArgs);
  let assemblyFormat = "$rsrc `,` $offset `,` custom<CachePolicy>($aux) prop-dict attr-dict `:` type($res)";
  string llvmBuilder = baseLlvmBuilder # [{
    llvm::MDNode *metadata = llvm::MDNode::get(inst->getContext(), {});
    inst->setMetadata(llvm::LLVMContext::MD_invariant_load, metadata);
  }] # setAliasAnalysisMetadataCode # baseLlvmBuilderCoda;
  let extraClassDefinition = [{
    ::llvm::SmallVector<::mlir::Value> $cppClass::getAccessedOperands() {
      return {getRsrc()};
    }
  }];
}

def ROCDL_RawPtrBufferLoadLdsOp :
  ROCDL_IntrOp<"raw.ptr.buffer.load.lds", [], [], [], 0, 0, 1, 0, [6], ["aux"]> {
  dag args = (ins Arg<ROCDLBufferRsrc, "", [MemRead]>:$rsrc,
                  Arg<ROCDLBufferLDS, "", [MemWrite]>:$ldsPtr,
                  I32:$size,
                  I32:$voffset,
                  I32:$soffset,
                  I32:$offset,
                  ROCDL_DefaultCachePolicyAttr<ROCDL_NonAtomicBufferCachePolicyCompatAttr>:$aux);
  let arguments = !con(args, baseArgs);
  let assemblyFormat = "$rsrc `,` $ldsPtr `,` $size `,` $voffset `,` $soffset `,` $offset `,` custom<CachePolicy>($aux) prop-dict attr-dict";
  let extraClassDefinition = [{
    ::llvm::SmallVector<::mlir::Value> $cppClass::getAccessedOperands() {
      return {getRsrc(), getLdsPtr()};
    }
  }];
}

def ROCDL_RawPtrBufferLoadAsyncLdsOp :
  ROCDL_IntrOp<"raw.ptr.buffer.load.async.lds", [], [], [], 0, 0, 1, 0, [6], ["aux"]> {
  dag args = (ins Arg<ROCDLBufferRsrc, "", [MemRead]>:$rsrc,
                  Arg<ROCDLBufferLDS, "", [MemWrite]>:$ldsPtr,
                  I32:$size,
                  I32:$voffset,
                  I32:$soffset,
                  I32:$offset,
                  ROCDL_DefaultCachePolicyAttr<ROCDL_PreGfx12CachePolicyCompatAttr>:$aux);
  let arguments = !con(args, baseArgs);
  let assemblyFormat = "$rsrc `,` $ldsPtr `,` $size `,` $voffset `,` $soffset `,` $offset `,` custom<CachePolicy>($aux) prop-dict attr-dict";
  let extraClassDefinition = [{
    ::llvm::SmallVector<::mlir::Value> $cppClass::getAccessedOperands() {
      return {getRsrc(), getLdsPtr()};
    }
  }];
  let summary = "Async variant of raw.ptr.buffer.load.lds";
  let description = [{
    Load from a buffer resource `rsrc` to `ldsPtr`, which must be uniform.

    See `rocdl.load.async.to.lds` for overall semantics of such loads, noting that
    here `voffset` can be lane-varying and that `rsrc` (which holds the base addres)
    must, as always, be uniform.

    Available on gfx9 and gfx10.

    Example:
    ```mlir
    // Async buffer load to LDS via buffer resource pointer.
    rocdl.raw.ptr.buffer.load.async.lds %rsrc, %ldsPtr, %size, %voffset, %soffset, %offset, 0
    ```
  }];
}

def ROCDL_RawPtrBufferStoreOp :
  ROCDL_IntrOp<"raw.ptr.buffer.store", [], [0], [], 0, 0, 1, 0, [4], ["aux"]> {
  dag args = (ins LLVM_Type:$vdata,
                  Arg<ROCDLBufferRsrc, "", [MemWrite]>:$rsrc,
                  I32:$offset,
                  I32:$soffset,
                  ROCDL_DefaultCachePolicyAttr<ROCDL_NonAtomicBufferCachePolicyCompatAttr>:$aux);
  let arguments = !con(args, baseArgs);
  let assemblyFormat = "$vdata `,` $rsrc `,` $offset `,` $soffset `,` custom<CachePolicy>($aux) prop-dict attr-dict `:` type($vdata)";
  let extraClassDefinition = [{
    ::llvm::SmallVector<::mlir::Value> $cppClass::getAccessedOperands() {
      return {getRsrc()};
    }
  }];

}

def ROCDL_RawPtrBufferAtomicCmpSwap :
  ROCDL_IntrOp<"raw.ptr.buffer.atomic.cmpswap",
    [0], [], [AllTypesMatch<["res", "src", "cmp"]>], 1, 0, 1, 0, [5], ["aux"]> {
  dag args = (ins ROCDL_BufferAtomicIntType:$src,
                  ROCDL_BufferAtomicIntType:$cmp,
                  Arg<ROCDLBufferRsrc, "", [MemRead, MemWrite]>:$rsrc,
                  I32:$offset,
                  I32:$soffset,
                  ROCDL_DefaultCachePolicyAttr<ROCDL_AtomicBufferCachePolicyCompatAttr>:$aux);
  let arguments = !con(args, baseArgs);
  let results = (outs ROCDL_BufferAtomicIntType:$res);
  let assemblyFormat = "$src `,` $cmp `,` $rsrc `,` $offset `,` $soffset `,` custom<CachePolicy>($aux) prop-dict attr-dict `:` type($res)";
  let extraClassDefinition = [{
    ::llvm::SmallVector<::mlir::Value> $cppClass::getAccessedOperands() {
      return {getRsrc()};
    }
  }];
}

// `dataType` constrains `vdata` and the result, following the type of the
// LLVM intrinsic. `exampleType` is the type used in the documentation example.
class ROCDL_RawPtrBufferAtomicRet<string op, Type dataType,
                                  string exampleType = "i32"> :
  ROCDL_IntrOp<"raw.ptr.buffer.atomic." # op, [0], [],
               [AllTypesMatch<["res", "vdata"]>], 1, 0, 1, 0, [4], ["aux"]> {
  dag args = (ins dataType:$vdata,
                  Arg<ROCDLBufferRsrc, "", [MemRead, MemWrite]>:$rsrc,
                  I32:$offset,
                  I32:$soffset,
                  ROCDL_DefaultCachePolicyAttr<ROCDL_AtomicBufferCachePolicyCompatAttr>:$aux);
  let arguments = !con(args, baseArgs);
  let results = (outs dataType:$res);
  let assemblyFormat = "$vdata `,` $rsrc `,` $offset `,` $soffset `,` custom<CachePolicy>($aux) prop-dict attr-dict `:` type($vdata)";
  let description = [{
    Atomically applies `}] # op # [{` with `vdata` to the value at byte offset
    `offset + soffset` in the buffer described by `rsrc`, and returns the
    value that was in memory before the operation. `aux` is the atomic cache
    policy.

    Example:
    ```mlir
    %old = rocdl.raw.ptr.buffer.atomic.}] # op # [{ %vdata, %rsrc, %offset, %soffset, 0 : }] # exampleType # [{
    ```
  }];
  let extraClassDefinition = [{
    ::llvm::SmallVector<::mlir::Value> $cppClass::getAccessedOperands() {
      return {getRsrc()};
    }
  }];
}

def ROCDL_RawPtrBufferAtomicSwapOp : ROCDL_RawPtrBufferAtomicRet<"swap", ROCDL_BufferAtomicSwapType>;
def ROCDL_RawPtrBufferAtomicAddOp : ROCDL_RawPtrBufferAtomicRet<"add", ROCDL_BufferAtomicIntType>;
def ROCDL_RawPtrBufferAtomicSubOp : ROCDL_RawPtrBufferAtomicRet<"sub", ROCDL_BufferAtomicIntType>;
def ROCDL_RawPtrBufferAtomicSminOp : ROCDL_RawPtrBufferAtomicRet<"smin", ROCDL_BufferAtomicIntType>;
def ROCDL_RawPtrBufferAtomicUminOp : ROCDL_RawPtrBufferAtomicRet<"umin", ROCDL_BufferAtomicIntType>;
def ROCDL_RawPtrBufferAtomicSmaxOp : ROCDL_RawPtrBufferAtomicRet<"smax", ROCDL_BufferAtomicIntType>;
def ROCDL_RawPtrBufferAtomicUmaxOp : ROCDL_RawPtrBufferAtomicRet<"umax", ROCDL_BufferAtomicIntType>;
def ROCDL_RawPtrBufferAtomicAndOp : ROCDL_RawPtrBufferAtomicRet<"and", ROCDL_BufferAtomicIntType>;
def ROCDL_RawPtrBufferAtomicOrOp : ROCDL_RawPtrBufferAtomicRet<"or", ROCDL_BufferAtomicIntType>;
def ROCDL_RawPtrBufferAtomicXorOp : ROCDL_RawPtrBufferAtomicRet<"xor", ROCDL_BufferAtomicIntType>;
def ROCDL_RawPtrBufferAtomicIncOp : ROCDL_RawPtrBufferAtomicRet<"inc", ROCDL_BufferAtomicIntType>;
def ROCDL_RawPtrBufferAtomicDecOp : ROCDL_RawPtrBufferAtomicRet<"dec", ROCDL_BufferAtomicIntType>;
// Note: the following are not supported on all architectures
def ROCDL_RawPtrBufferAtomicCondSubU32Op : ROCDL_RawPtrBufferAtomicRet<"cond.sub.u32", I32>;
def ROCDL_RawPtrBufferAtomicSubClampU32Op : ROCDL_RawPtrBufferAtomicRet<"sub.clamp.u32", I32>;
def ROCDL_RawPtrBufferAtomicFaddOp :
  ROCDL_RawPtrBufferAtomicRet<"fadd", ROCDL_BufferAtomicFaddType, "f32">;
def ROCDL_RawPtrBufferAtomicFminOp :
  ROCDL_RawPtrBufferAtomicRet<"fmin", ROCDL_BufferAtomicFMinMaxType, "f32">;
def ROCDL_RawPtrBufferAtomicFmaxOp :
  ROCDL_RawPtrBufferAtomicRet<"fmax", ROCDL_BufferAtomicFMinMaxType, "f32">;
} // let partition = ROCDL_BufferPartition

//===---------------------------------------------------------------------===//
// Deprecated raw buffer ops taking a vector<4xi32> resource

// Shared documentation for the ops that take their buffer resource as a
// vector<4xi32> and map to the deprecated llvm.amdgcn.raw.buffer.* intrinsics.
// `suffix` is the part of the intrinsic name after "raw.buffer.", and also
// selects the rocdl.raw.ptr.buffer.* replacement.
class ROCDL_DeprecatedV4I32BufferDoc<string suffix> {
  string description = [{
    Deprecated. This op takes its buffer resource as a `vector<4xi32>` and maps
    to `llvm.amdgcn.raw.buffer.}] # suffix # [{`, which is deprecated and will
    be removed in a future LLVM release. Use `rocdl.raw.ptr.buffer.}]
    # suffix # [{`, which takes a `!llvm.ptr<8>` resource produced by
    `rocdl.make.buffer.rsrc`, instead.
  }];
}

//===---------------------------------------------------------------------===//
// Raw buffer load/store intrinsics

let partition = ROCDL_DeprecatedPartition in {
def ROCDL_RawBufferLoadOp :
  ROCDL_IntrOp<"raw.buffer.load", [0], [], [], 1, 0, 0, 0, [3], ["aux"]>,
  Arguments<(ins ROCDL_V4I32Type:$rsrc,
                 I32:$offset,
                 I32:$soffset,
                 ROCDL_DefaultCachePolicyAttr<ROCDL_NonAtomicBufferCachePolicyCompatAttr>:$aux)> {
  let description = ROCDL_DeprecatedV4I32BufferDoc<"load">.description;
  let assemblyFormat = "$rsrc `,` $offset `,` $soffset `,` custom<CachePolicy>($aux) attr-dict `:` type($res)";
}

def ROCDL_RawBufferStoreOp :
  ROCDL_IntrOp<"raw.buffer.store", [], [0], [], 0, 0, 0, 0, [4], ["aux"]>,
  Arguments<(ins LLVM_Type:$vdata,
                 ROCDL_V4I32Type:$rsrc,
                 I32:$offset,
                 I32:$soffset,
                 ROCDL_DefaultCachePolicyAttr<ROCDL_NonAtomicBufferCachePolicyCompatAttr>:$aux)>{
  let description = ROCDL_DeprecatedV4I32BufferDoc<"store">.description;
  let assemblyFormat = "$vdata `,` $rsrc `,` $offset `,` $soffset `,` custom<CachePolicy>($aux) attr-dict `:` type($vdata)";
}

def ROCDL_RawBufferAtomicCmpSwap :
  ROCDL_IntrOp<"raw.buffer.atomic.cmpswap", [], [0], [AllTypesMatch<["res", "src", "cmp"]>],
      1, 0, 0, 0, [5], ["aux"]>,
  Arguments<(ins LLVM_Type:$src,
                 LLVM_Type:$cmp,
                 ROCDL_V4I32Type:$rsrc,
                 I32:$offset,
                 I32:$soffset,
                 ROCDL_DefaultCachePolicyAttr<ROCDL_AtomicBufferCachePolicyCompatAttr>:$aux)>{
  let description = ROCDL_DeprecatedV4I32BufferDoc<"atomic.cmpswap">.description;
  let assemblyFormat = [{
    attr-dict `(` $src `,` $cmp `,` $rsrc `,` $offset `,` $soffset `,`
    custom<CachePolicy>($aux) `)` `:` type($res) `,` type($rsrc)
  }];
}

//===---------------------------------------------------------------------===//
// MI-100 and MI-200 buffer atomic floating point add intrinsic

def ROCDL_RawBufferAtomicFAddOp :
  ROCDL_IntrOp<"raw.buffer.atomic.fadd", [0], [],
               [AllTypesMatch<["res", "vdata"]>], 1, 0, 0, 0, [4], ["aux"]>,
  Arguments<(ins LLVM_Type:$vdata,
                 ROCDL_V4I32Type:$rsrc,
                 I32:$offset,
                 I32:$soffset,
                 ROCDL_DefaultCachePolicyAttr<ROCDL_AtomicBufferCachePolicyCompatAttr>:$aux)>{
  let description = ROCDL_DeprecatedV4I32BufferDoc<"atomic.fadd">.description;
  let assemblyFormat = "$vdata `,` $rsrc `,` $offset `,` $soffset `,` custom<CachePolicy>($aux) attr-dict `:` type($vdata)";
}

//===---------------------------------------------------------------------===//
// Buffer atomic floating point max intrinsic. GFX9 does not support fp32.

def ROCDL_RawBufferAtomicFMaxOp :
  ROCDL_IntrOp<"raw.buffer.atomic.fmax", [0], [],
               [AllTypesMatch<["res", "vdata"]>], 1, 0, 0, 0, [4], ["aux"]>,
  Arguments<(ins LLVM_Type:$vdata,
                 ROCDL_V4I32Type:$rsrc,
                 I32:$offset,
                 I32:$soffset,
                 ROCDL_DefaultCachePolicyAttr<ROCDL_AtomicBufferCachePolicyCompatAttr>:$aux)>{
  let description = ROCDL_DeprecatedV4I32BufferDoc<"atomic.fmax">.description;
  let assemblyFormat = "$vdata `,` $rsrc `,` $offset `,` $soffset `,` custom<CachePolicy>($aux) attr-dict `:` type($vdata)";
}

//===---------------------------------------------------------------------===//
// Buffer atomic signed integer max intrinsic.

def ROCDL_RawBufferAtomicSMaxOp :
  ROCDL_IntrOp<"raw.buffer.atomic.smax", [0], [],
               [AllTypesMatch<["res", "vdata"]>], 1, 0, 0, 0, [4], ["aux"]>,
  Arguments<(ins LLVM_Type:$vdata,
                 ROCDL_V4I32Type:$rsrc,
                 I32:$offset,
                 I32:$soffset,
                 ROCDL_DefaultCachePolicyAttr<ROCDL_AtomicBufferCachePolicyCompatAttr>:$aux)>{
  let description = ROCDL_DeprecatedV4I32BufferDoc<"atomic.smax">.description;
  let assemblyFormat = "$vdata `,` $rsrc `,` $offset `,` $soffset `,` custom<CachePolicy>($aux) attr-dict `:` type($vdata)";
}

//===---------------------------------------------------------------------===//
// Buffer atomic unsigned integer min intrinsic.

def ROCDL_RawBufferAtomicUMinOp :
  ROCDL_IntrOp<"raw.buffer.atomic.umin", [0], [],
               [AllTypesMatch<["res", "vdata"]>], 1, 0, 0, 0, [4], ["aux"]>,
  Arguments<(ins LLVM_Type:$vdata,
                 ROCDL_V4I32Type:$rsrc,
                 I32:$offset,
                 I32:$soffset,
                 ROCDL_DefaultCachePolicyAttr<ROCDL_AtomicBufferCachePolicyCompatAttr>:$aux)>{
  let description = ROCDL_DeprecatedV4I32BufferDoc<"atomic.umin">.description;
  let assemblyFormat = "$vdata `,` $rsrc `,` $offset `,` $soffset `,` custom<CachePolicy>($aux) attr-dict `:` type($vdata)";
}
} // let partition = ROCDL_DeprecatedPartition

//===---------------------------------------------------------------------===//
// Memory prefetch intrinsics

let partition = ROCDL_MemoryPartition in {
def ROCDL_GlobalPrefetchOp :
  ROCDL_IntrOp<"global.prefetch", [], [], [], 0, 0, 1, 0, [1], ["cachePolicy"]> {
  dag args = (ins Arg<LLVM_PointerInAddressSpace<1>, "", [MemWrite, MemRead]>:$ptr,
                  ROCDL_DefaultCachePolicyAttr<ROCDL_Gfx12NonAtomicCachePolicyCompatAttr>:$cachePolicy);
  let arguments = !con(args, baseArgs);
  let description = [{
    Prefetches 1 byte of data per lane from global memory into the WGP-cache or L2-cache.
    Available on gfx1250+.

    Example:
    ```mlir
    // Prefetch from global memory into cache.
    rocdl.global.prefetch %ptr, 0 : !llvm.ptr<1>
    ```
  }];
  let results = (outs);
  let assemblyFormat = "$ptr `,` custom<CachePolicy>($cachePolicy) prop-dict attr-dict `:` qualified(type($ptr))";
  let extraClassDefinition = [{
    SmallVector<Value> $cppClass::getAccessedOperands() {
      return {getPtr()};
    }
  }];
}

def ROCDL_FlatPrefetchOp :
  ROCDL_IntrOp<"flat.prefetch", [], [], [], 0, 0, 1, 0, [1], ["cachePolicy"]> {
  dag args = (ins Arg<LLVM_PointerInAddressSpace<0>, "", [MemWrite, MemRead]>:$ptr,
                  ROCDL_DefaultCachePolicyAttr<ROCDL_Gfx12NonAtomicCachePolicyCompatAttr>:$cachePolicy);
  let arguments = !con(args, baseArgs);
  let description = [{
    Prefetches 1 byte of data per lane using flat-memory addresses into the WGP-cache or L2-cache.
    Available on gfx1250+.

    Example:
    ```mlir
    // Prefetch from flat memory into cache.
    rocdl.flat.prefetch %ptr, 0 : !llvm.ptr
    ```
  }];
  let results = (outs);
  let assemblyFormat = "$ptr `,` custom<CachePolicy>($cachePolicy) prop-dict attr-dict `:` qualified(type($ptr))";
  let extraClassDefinition = [{
    SmallVector<Value> $cppClass::getAccessedOperands() {
      return {getPtr()};
    }
  }];
}

//===---------------------------------------------------------------------===//
// Cluster load intrinsics

foreach bitsVal = [32, 64, 128] in {
  defvar bitsStr = "b" # !cast<string>(bitsVal);
  def ROCDL_ClusterLoad # !toupper(bitsStr) # Op :
    ROCDL_IntrOp<"cluster.load." # bitsStr, [0], [], [], 1, 0, 1, 0, [1], ["cpol"]> {
    dag args = (ins Arg<ROCDLGlobalBuffer, "", [MemRead]>:$globalPtr,
                   ROCDL_DefaultCachePolicyAttr<ROCDL_Gfx12NonAtomicCachePolicyCompatAttr>:$cpol,
                   I32:$mask);
    let arguments = !con(args, baseArgs);
    // The backend only selects i32 and vectors of i32.
    defvar numI32 = !div(bitsVal, 32);
    defvar vecType = ROCDL_ConcreteVector<I32, numI32>;
    let results = (outs !if(!eq(numI32, 1), I32, vecType):$res);
    defvar exampleType = !if(!eq(numI32, 1), "i32", vecType.typeName);
    let assemblyFormat = [{
      $globalPtr `,` custom<CachePolicy>($cpol) `,` $mask
      prop-dict attr-dict `:` qualified(type($globalPtr)) `->` type($res)
    }];
    let description = [{
      Loads }] # !cast<string>(bitsVal) # [{ bits of data per lane from global
      memory and broadcasts them to the workgroups of a cluster selected by
      `mask`.

      Example:
      ```mlir
      // Cluster broadcast }] # !cast<string>(bitsVal) # [{-bit load.
      %0 = rocdl.cluster.load.}] # bitsStr # [{ %ptr, 0, %mask : !llvm.ptr<1> -> }] # exampleType # [{
      ```
    }];
    let extraClassDefinition = [{
      ::llvm::SmallVector<::mlir::Value> $cppClass::getAccessedOperands() {
        return {getGlobalPtr()};
      }
    }];
  }
}
} // let partition = ROCDL_MemoryPartition

//===---------------------------------------------------------------------===//
// Atomic barrier intrinsic (LDS memory barriers).

let partition = ROCDL_SyncPartition in {
def ROCDL_DsAtomicBarrierArriveRtnOp :
  ROCDL_IntrOp<"ds.atomic.barrier.arrive.rtn.b64", [], [], [], 1, 0, 1, 0, [], []> {
  dag args = (ins Arg<ROCDLBufferLDS, "", [MemRead, MemWrite]>:$barrierPtr,
                  I64:$val);
  let arguments = !con(args, baseArgs);
  let description = [{
    Waits on a given DS barrier and decrements its pending count by a given value. Note, the barrier state
    is given as a 64-bit structure containing pending count, phase and init count. The op returns the old
    barrier state. The op is executed as an ordinary LDS operations and it is ordered with other LDS operations.
    Thus, check DSCNT to determine when this instruction has executed.
    Available on gfx1250+.

    Example:
    ```mlir
    // Atomic barrier arrive with return of old barrier state.
    %res = rocdl.ds.atomic.barrier.arrive.rtn.b64 %ptr, %val : !llvm.ptr<3>, i64 -> i64
    ```
  }];
  let results = (outs I64:$res);
  let assemblyFormat = "$barrierPtr `,` $val prop-dict attr-dict `:` qualified(type($barrierPtr)) `,` type($val) `->` type($res)";
  let extraClassDefinition = [{
    SmallVector<Value> $cppClass::getAccessedOperands() {
      return {getBarrierPtr()};
    }
  }];
}

def ROCDL_DsAtomicAsyncBarrierArriveOp :
  ROCDL_IntrOp<"ds.atomic.async.barrier.arrive.b64", [], [], [], 0, 0, 1, 0, [], []> {
  dag args = (ins Arg<ROCDLBufferLDS, "", [MemWrite]>:$barrierPtr);
  let arguments = !con(args, baseArgs);
  let description = [{
    Waits on a given DS barrier and decrements pending count by -1.
    Stays in order with ASYNC loads to LDS, and uses ASYNCcnt to track its completion.
    Available on gfx1250+.

    Example:
    ```mlir
    // Async atomic barrier arrive (fire-and-forget).
    rocdl.ds.atomic.async.barrier.arrive.b64 %ptr : !llvm.ptr<3>
    ```
  }];
  let results = (outs);
  let assemblyFormat = "$barrierPtr prop-dict attr-dict `:` qualified(type($barrierPtr))";
  let extraClassDefinition = [{
    SmallVector<Value> $cppClass::getAccessedOperands() {
      return {getBarrierPtr()};
    }
  }];
}
} // let partition = ROCDL_SyncPartition

class ROCDL_ConcretePair<Type elem0, Type elem1> :
  Type<And<[
    LLVM_AnyStruct.predicate,
    SubstLeaves<
         "$_self",
         "::llvm::cast<::mlir::LLVM::LLVMStructType>($_self).getBody()[0]",
         elem0.predicate>,
      SubstLeaves<
         "$_self",
         "::llvm::cast<::mlir::LLVM::LLVMStructType>($_self).getBody()[1]",
         elem1.predicate>
  ]>,
  "LLVM dialect-compatible struct of " # elem0.summary # "and" # elem1.summary,
  "::mlir::LLVM::LLVMStructType">,
  BuildableType<"::mlir::LLVM::LLVMStructType::getLiteral($_builder.getContext(), "
  "{" # elem0.builderCall # ", " # elem1.builderCall # "})">;

let partition = ROCDL_LanePartition in {
// DPP Update intrinsic
def ROCDL_DPPUpdateOp : ROCDL_IntrOp<"update.dpp", [], [0],
    [AllTypesMatch<["res", "src", "old"]>], 1, 0, 0, 0,
      [2, 3, 4, 5], ["dppCtrl", "rowMask", "bankMask", "boundCtrl"]>,
  Arguments<(ins LLVM_Type:$old, LLVM_Type:$src, I32Attr:$dppCtrl, I32Attr:$rowMask,
      I32Attr:$bankMask, I1Attr:$boundCtrl)> {
  let results = (outs LLVM_Type:$res);
  let assemblyFormat = [{
    attr-dict $old `,` $src `with` $dppCtrl `,` $rowMask `,` $bankMask `,` $boundCtrl `:` type($src)
  }];
}

// PermLaneX16 intrinsic operation
def ROCDL_PermlaneX16Op : ROCDL_IntrOp<"permlanex16", [], [0],
    [AllTypesMatch<["res", "old", "src0"]>, AllTypesMatch<["src1", "src2"]>], 1, 0, 0, 0,
    [4, 5], ["fi", "boundControl"]>,
  Arguments<(ins LLVM_Type:$old, LLVM_Type:$src0, LLVM_Type:$src1, LLVM_Type:$src2,
             I1Attr:$fi, I1Attr:$boundControl)> {
  let results = (outs LLVM_Type:$res);
  let assemblyFormat = [{
    attr-dict $old `,` $src0 `,` $src1 `,` $src2 `,` $fi `,` $boundControl `:` type($src0) `,` type($src1)
  }];
  let description = [{
    Performs a `permlanex16` operation with the given operands, applying the
    permutation specified by $fi to the provided inputs.

    Example:
    ```mlir
    // Scalar permlanex16.
    %ret0 = rocdl.permlanex16 %src0, %src0, %sel, %sel, 0, -1 : f32, i32

    // Vector permlanex16.
    %ret1 = rocdl.permlanex16 %src1, %src1, %sel, %sel, 0, -1 : vector<2xf32>, i32
    ```
  }];
}

// Permlane16 swap intrinsic operation
def ROCDL_Permlane16SwapOp : ROCDL_IntrOp<"permlane16.swap", [], [],
    [], 1, 0, 0, 0,
    [2, 3], ["fi", "boundControl"]>,
  Arguments<(ins I32:$old, I32:$src, I1Attr:$fi, I1Attr:$boundControl)> {
  let results = (outs ROCDL_ConcretePair<I32, I32>:$res);
  let assemblyFormat = [{
    attr-dict $old `,` $src `,` $fi `,` $boundControl `:` `(` type($old) `,` type($src) `)` `->` type($res)
  }];
  let description = [{
    Performs a `permlane16.swap` operation with the given operands, applying the
    permutation specified by $fi to the provided inputs.

    Example:
    ```mlir
    // Swap lanes between groups of 16 threads.
    %res = rocdl.permlane16.swap %src, %src, 0, -1 : (i32, i32) -> !llvm.struct<(i32, i32)>
    ```
  }];
}

// Permlane32 swap intrinsic operation
def ROCDL_Permlane32SwapOp : ROCDL_IntrOp<"permlane32.swap", [], [],
    [], 1, 0, 0, 0,
    [2, 3], ["fi", "boundControl"]>,
  Arguments<(ins I32:$old, I32:$src, I1Attr:$fi, I1Attr:$boundControl)> {
  let results = (outs ROCDL_ConcretePair<I32, I32>:$res);
  let assemblyFormat = [{
    attr-dict $old `,` $src `,` $fi `,` $boundControl `:` `(` type($old) `,` type($src) `)` `->` type($res)
  }];
  let description = [{
    Performs a `permlane32.swap` operation with the given operands, applying the
    permutation specified by $fi to the provided inputs.

    Example:
    ```mlir
    // Swap lanes between groups of 32 threads.
    %res = rocdl.permlane32.swap %src, %src, 0, -1 : (i32, i32) -> !llvm.struct<(i32, i32)>
    ```
  }];
}

// Permlane16 variable intrinsic operation (GFX12+)
//
// Per-lane variable-selector intra-row (within each 16-lane row) permutation.
// Unlike `permlane16`, the source-lane indices come from a per-lane VGPR
// (`$src1`) rather than from immediate SGPR fields, allowing arbitrary
// per-lane intra-row permutations.
def ROCDL_Permlane16VarOp : ROCDL_IntrOp<"permlane16.var", [], [],
    [], 1, 0, 0, 0,
    [3, 4], ["fi", "boundControl"]>,
  Arguments<(ins I32:$old, I32:$src0, I32:$src1,
             I1Attr:$fi, I1Attr:$boundControl)> {
  let results = (outs I32:$res);
  let assemblyFormat = [{
    attr-dict $old `,` $src0 `,` $src1 `,` $fi `,` $boundControl `:` functional-type(operands, $res)
  }];
  let description = [{
    Performs a `permlane16.var` operation: a per-lane variable-selector
    intra-row permutation (within each 16-lane row). Maps to
    `llvm.amdgcn.permlane16.var`.

    Each destination lane within a 16-lane row reads its value from the
    source lane whose index is given by the corresponding per-lane entry
    in `$src1` (a VGPR). `$fi` and `$boundControl` are immediate i1 attrs
    matching the underlying intrinsic's modifiers.

    Example:
    ```mlir
    %res = rocdl.permlane16.var %old, %src, %selector, false, true : (i32, i32, i32) -> i32
    ```
  }];
}

// PermlaneX16 variable intrinsic operation (GFX12+)
//
// Per-lane variable-selector cross-row permutation (each lane in row R reads
// from a per-lane-chosen source lane in the opposite 16-lane row).
def ROCDL_PermlaneX16VarOp : ROCDL_IntrOp<"permlanex16.var", [], [],
    [], 1, 0, 0, 0,
    [3, 4], ["fi", "boundControl"]>,
  Arguments<(ins I32:$old, I32:$src0, I32:$src1,
             I1Attr:$fi, I1Attr:$boundControl)> {
  let results = (outs I32:$res);
  let assemblyFormat = [{
    attr-dict $old `,` $src0 `,` $src1 `,` $fi `,` $boundControl `:` functional-type(operands, $res)
  }];
  let description = [{
    Performs a `permlanex16.var` operation: a per-lane variable-selector
    cross-row permutation (each lane in one 16-lane row reads from a
    per-lane-chosen source lane in the opposite row). Maps to
    `llvm.amdgcn.permlanex16.var`.

    With per-lane "identity" selectors this realises an XOR-16 swap pattern
    in pure VALU; with arbitrary selectors it enables general per-lane
    cross-half-wave permutations. `$fi` and `$boundControl` are immediate
    i1 attrs matching the underlying intrinsic's modifiers.

    Example:
    ```mlir
    %res = rocdl.permlanex16.var %old, %src, %selector, false, true : (i32, i32, i32) -> i32
    ```
  }];
}
} // let partition = ROCDL_LanePartition

//===---------------------------------------------------------------------===//
// 16-bit float intrinsics
//===---------------------------------------------------------------------===//

let partition = ROCDL_ConvertPartition in {
def ROCDL_CvtPkRtz:
    ROCDL_IntrOp<"cvt.pkrtz", [], [], [Pure], 1>,
    Arguments<(ins F32:$srcA, F32:$srcB)> {
  let summary = "Convert two f32 input into a vector<2xf16>";
  let description = [{
    Convert two f32 values into a packed vector<2xf16>.

    Example:
    ```mlir
    // Pack two f32 values into a vector<2xf16> with round-to-zero.
    %0 = rocdl.cvt.pkrtz %a, %b : vector<2xf16>
    ```
  }];
  let assemblyFormat = [{
    attr-dict $srcA `,` $srcB `:` type($res)
  }];
}

def ROCDL_PermOp : ROCDL_IntrPure1Op<"perm">,
  Arguments<(ins I32:$src0, I32:$src1, I32:$selector)> {
  let results = (outs I32:$res);
  let assemblyFormat = "$src0 `,` $src1 `,` $selector attr-dict `:` type($res)";
  let description = [{
    Select bytes from `src0` and `src1` using `v_perm_b32`. Each byte of
    `selector` picks one byte of the result: values 0-3 select a byte of
    `src1`, values 4-7 select a byte of `src0`, and larger values produce
    constants or sign bits.

    Example:
    ```mlir
    // Select 4 of the 8 bytes of %a and %b according to %sel.
    %0 = rocdl.perm %a, %b, %sel : i32
    ```
  }];
}

//===---------------------------------------------------------------------===//
// 8-bit float intrinsics
//===---------------------------------------------------------------------===//
def ROCDL_CvtF32Bf8Op :
    ROCDL_ConcreteNonMemIntrOp<"cvt.f32.bf8", [Pure], 1, [1], ["byteSel"]>,
    Arguments<(ins I32:$srcA, I32Attr:$byteSel)> {
  let summary = "Convert bf8 to f32";
  let description = [{
    Convert 8-bit bf8 value from the `byteSel`th bit of `srcA` to fp32.

    Example:
    ```mlir
    // Convert bf8 byte 0 to f32.
    %0 = rocdl.cvt.f32.bf8 %src[0] : f32
    ```
  }];
  let assemblyFormat = [{
    attr-dict $srcA `[` $byteSel `]` `:` type($res)
  }];
}

def ROCDL_CvtF32Fp8Op :
    ROCDL_ConcreteNonMemIntrOp<"cvt.f32.fp8", [Pure], 1, [1], ["byteSel"]>,
    Arguments<(ins I32:$srcA, I32Attr:$byteSel)> {
  let summary = "Convert fp8 to f32";
  let description = [{
    Convert 8-bit fp8 value from the `byteSel`th bit of `srcA` to fp32.

    Example:
    ```mlir
    // Convert fp8 byte 0 to f32.
    %0 = rocdl.cvt.f32.fp8 %src[0] : f32
    ```
  }];
  let assemblyFormat = [{
    attr-dict $srcA `[` $byteSel `]` `:` type($res)
  }];
}

def ROCDL_CvtPkF32Fp8Op :
    ROCDL_ConcreteNonMemIntrOp<"cvt.pk.f32.fp8", [Pure], 1, [1], ["wordSel"]>,
    Arguments<(ins I32:$src, I1Attr:$wordSel)> {
  let summary = "Convert packed fp8 to packed f32";
  let description = [{
    Convert `src` based on $wordSel to packed fp32.

    Example:
    ```mlir
    // Unpack fp8 word to packed f32.
    %0 = rocdl.cvt.pk.f32.fp8 %src[false] : vector<2xf32>
    ```
  }];
  let assemblyFormat = [{
    attr-dict $src `[` $wordSel `]` `:` type($res)
  }];
}

def ROCDL_CvtPkF32Bf8Op :
    ROCDL_ConcreteNonMemIntrOp<"cvt.pk.f32.bf8", [Pure], 1, [1], ["wordSel"]>,
    Arguments<(ins I32:$src, I1Attr:$wordSel)> {
  let summary = "Convert packed bf8 to packed f32";
  let description = [{
    Convert `src` based on $wordSel to packed fp32.

    Example:
    ```mlir
    // Unpack bf8 word to packed f32.
    %0 = rocdl.cvt.pk.f32.bf8 %src[false] : vector<2xf32>
    ```
  }];
  let assemblyFormat = [{
    attr-dict $src `[` $wordSel `]` `:` type($res)
  }];
}

def ROCDL_CvtPkBf8F32Op :
    ROCDL_ConcreteNonMemIntrOp<"cvt.pk.bf8.f32", [Pure], 1, [3], ["wordSel"]>,
    Arguments<(ins F32:$srcA, F32:$srcB, I32:$old, I1Attr:$wordSel)> {
  let summary = "Convert two f32's to bf8";
  let description = [{
    Convert `srcA` and `srcB` to bf8 and store into the low/high word of
    `old`, preserving the other word.

    Example:
    ```mlir
    // Pack two f32 values into bf8 in the low word of old.
    %0 = rocdl.cvt.pk.bf8.f32 %a, %b -> %old[false] : i32
    ```
  }];
  let assemblyFormat = [{
    attr-dict $srcA `,` $srcB `->` $old `[` $wordSel `]` `:` type($res)
  }];
}

def ROCDL_CvtPkFp8F32Op :
    ROCDL_ConcreteNonMemIntrOp<"cvt.pk.fp8.f32", [Pure], 1, [3], ["wordSel"]>,
    Arguments<(ins F32:$srcA, F32:$srcB, I32:$old, I1Attr:$wordSel)> {
  let summary = "Convert two f32's to fp8";
  let description = [{
    Convert `srcA` and `srcB` to fp8 and store into the low/high word of
    `old`, preserving the other word.

    Example:
    ```mlir
    // Pack two f32 values into fp8 in the low word of old.
    %0 = rocdl.cvt.pk.fp8.f32 %a, %b -> %old[false] : i32
    ```
  }];
  let assemblyFormat = [{
    attr-dict $srcA `,` $srcB `->` $old `[` $wordSel `]` `:` type($res)
  }];
}

def ROCDL_CvtSrBf8F32Op :
    ROCDL_ConcreteNonMemIntrOp<"cvt.sr.bf8.f32", [Pure], 1, [3], ["byteSel"]>,
    Arguments<(ins F32:$srcA, I32:$srcB, I32:$old, I32Attr:$byteSel)> {
  let summary = "Convert f32 to bf8, stochiastic rounding";
  let description = [{
    Convert `srcA` to bf8, adding the rounding factor from `srcB`,
    and store into the `byteSel`th byte of `old`, preserving the others.

    Example:
    ```mlir
    // Stochastic rounding convert f32 to bf8 in byte 2 of old.
    %0 = rocdl.cvt.sr.bf8.f32 %val, %stoch -> %old[2] : i32
    ```
  }];
  let assemblyFormat = [{
    attr-dict $srcA `,` $srcB `->` $old `[` $byteSel `]` `:` type($res)
  }];
}

def ROCDL_CvtSrFp8F32Op :
    ROCDL_ConcreteNonMemIntrOp<"cvt.sr.fp8.f32", [Pure], 1, [3], ["byteSel"]>,
    Arguments<(ins F32:$srcA, I32:$srcB, I32:$old, I32Attr:$byteSel)> {
  let summary = "Convert f32 to fp8, stochiastic rounding";
  let description = [{
    Convert `srcA` to fp8, adding the rounding factor from `srcB`,
    and store into the `byteSel`th byte of `old`, preserving the others.

    Example:
    ```mlir
    // Stochastic rounding convert f32 to fp8 in byte 3 of old.
    %0 = rocdl.cvt.sr.fp8.f32 %val, %stoch -> %old[3] : i32
    ```
  }];
  let assemblyFormat = [{
    attr-dict $srcA `,` $srcB `->` $old `[` $byteSel `]` `:` type($res)
  }];
}
} // let partition = ROCDL_ConvertPartition

//===---------------------------------------------------------------------===//
// Scaled float conversion intrinsics
//
// These are using some tablegen trickery to avoid repetitive documentation
//===---------------------------------------------------------------------===//

// Pair used so we can iterate over types..
class ScaleArgInfo<TypeConstraint argTyVal, string typeName> {
  TypeConstraint type = argTyVal;
  string name = !tolower(typeName);
  string nameForOp = typeName;
}

let partition = ROCDL_ConvertPartition in {
//===---------------------------------------------------------------------===//
// Scaled {fp4,bf8,fp8} to {bf16,f16,f32} conversion intrinsics
//===---------------------------------------------------------------------===//
foreach smallT = [
  ScaleArgInfo<I32, "Fp4">,
  ScaleArgInfo<ROCDL_V2I32Type, "Fp8">,
  ScaleArgInfo<ROCDL_V2I32Type, "Bf8">
] in {
  foreach largeT = [
    ScaleArgInfo<ROCDL_V8F16Type, "F16">,
    ScaleArgInfo<ROCDL_V8BF16Type, "Bf16">,
    ScaleArgInfo<ROCDL_V8F32Type, "F32">,
  ] in {

    // Up-scaling
    def ROCDL_CvtPkScalePk8 # largeT.nameForOp # smallT.nameForOp # Op :
          ROCDL_ConcreteNonMemIntrOp<"cvt.scale.pk8." # largeT.name # "." # smallT.name,
          [Pure], 1, [2], ["scaleSel"]>,
        Arguments<(ins smallT.type:$src, I32:$scale, I32Attr:$scaleSel)> {

      let summary = "Scales 8 " # smallT.name # " and converts them to 8 " # largeT.name # ".";
      let description = [{
        Available on gfx1250+.
      }];
      let results = (outs largeT.type:$res);
      let assemblyFormat = [{
        attr-dict $src `,` $scale `[` $scaleSel `]` `:` type($res)
      }];
    }

    // Down-scaling
    def ROCDL_CvtScaleF32Pk8 # smallT.nameForOp # largeT.nameForOp # Op :
        ROCDL_ConcreteNonMemIntrOp<"cvt.scalef32.pk8." # smallT.name # "." # largeT.name,
          [Pure], 1>,
        Arguments<(ins largeT.type:$src, F32:$scale)> {
      let results = (outs smallT.type:$res);
      let summary = "Scale and convert packed "
        # largeT.name # " to packed " # smallT.name ;
     let description = [{
        Convert 8 packed }] # largeT.name # [{ values to packed }]
        # smallT.name # [{, multiplying by the exponent part of `scale`
        before doing so. This op is for gfx1250+ arch.
      }];
      let assemblyFormat = [{
        attr-dict $src `,` $scale `:` type($res)
      }];
    }


    def ROCDL_CvtScaleF32SrPk8 # smallT.nameForOp # largeT.nameForOp # Op :
        ROCDL_ConcreteNonMemIntrOp<"cvt.scalef32.sr.pk8." # smallT.name # "." # largeT.name,
          [Pure], 1>,
        Arguments<(ins largeT.type:$src, I32:$seed, F32:$scale)> {
      let results = (outs smallT.type:$res);
      let summary = "Scale and convert packed "
        # largeT.name # " to packed " # smallT.name # " with stochastic rounding";
     let description = [{
        Convert 8 packed }] # largeT.name # [{ values to packed }]
        # smallT.name # [{, multiplying by the exponent part of `scale`
        before doing so and apply stochastic rounding. This op is for gfx1250+ arch.
      }];
      let assemblyFormat = [{
        attr-dict $src `,` $seed `,` $scale `:` type($res)
      }];
    }
  } // foreach largeT
} // foreach smallTOp

//===---------------------------------------------------------------------===//
// Scaled {bf6,fp6} to {bf16,f16,f32} conversion intrinsics
//===---------------------------------------------------------------------===//
foreach smallT = [
  ScaleArgInfo<ROCDL_V3I32Type, "Fp6">,
  ScaleArgInfo<ROCDL_V3I32Type, "Bf6">
] in {
  foreach largeT = [
    ScaleArgInfo<ROCDL_V16F16Type, "F16">,
    ScaleArgInfo<ROCDL_V16BF16Type, "Bf16">,
    ScaleArgInfo<ROCDL_V16F32Type, "F32">,
  ] in {
    // Up-scaling
    def ROCDL_CvtPkScalePk16 # largeT.nameForOp # smallT.nameForOp # Op :
          ROCDL_ConcreteNonMemIntrOp<"cvt.scale.pk16." # largeT.name # "." # smallT.name,
          [Pure], 1, [2], ["scaleSel"]>,
        Arguments<(ins smallT.type:$src, I32:$scale, I32Attr:$scaleSel)> {

      let summary = "Scales 16 " # smallT.name # " and converts them to 16 " # largeT.name # ".";
      let description = [{
        Available on gfx1250+.
      }];
      let results = (outs largeT.type:$res);
      let assemblyFormat = [{
        attr-dict $src `,` $scale `[` $scaleSel `]` `:` type($res)
      }];

    }

    // Down-scaling
    def ROCDL_CvtScaleF32Pk16 # smallT.nameForOp # largeT.nameForOp # Op :
        ROCDL_ConcreteNonMemIntrOp<"cvt.scalef32.pk16." # smallT.name # "." # largeT.name,
          [Pure], 1>,
        Arguments<(ins largeT.type:$src, F32:$scale)> {
      let results = (outs smallT.type:$res);
      let summary = "Scale and convert packed "
        # largeT.name # " to packed " # smallT.name ;
     let description = [{
        Convert 8 packed }] # largeT.name # [{ values to packed }]
        # smallT.name # [{, multiplying by the exponent part of `scale`
        before doing so. This op is for gfx1250+ arch.
      }];
      let assemblyFormat = [{
        attr-dict $src `,` $scale `:` type($res)
      }];
    }

    def ROCDL_CvtScaleF32SrPk16 # smallT.nameForOp # largeT.nameForOp # Op :
        ROCDL_ConcreteNonMemIntrOp<"cvt.scalef32.sr.pk16." # smallT.name # "." # largeT.name,
          [Pure], 1>,
        Arguments<(ins largeT.type:$src, I32:$seed, F32:$scale)> {
      let results = (outs smallT.type:$res);
      let summary = "Scale and convert packed "
        # largeT.name # " to packed " # smallT.name # " with stochastic rounding";
     let description = [{
        Convert 8 packed }] # largeT.name # [{ values to packed }]
        # smallT.name # [{, multiplying by the exponent part of `scale`
        before doing so and apply stochastic rounding. This op is for gfx1250+ arch.
      }];
      let assemblyFormat = [{
        attr-dict $src `,` $seed `,` $scale `:` type($res)
      }];
    }

  } // foreach largeT
} // foreach smallTOp

//===---------------------------------------------------------------------===//
// Scaled 32x6-bit float float conversion intrinsics
//===---------------------------------------------------------------------===//
foreach smallT = [
   // MLIR f6E2M3FN
  ScaleArgInfo<ROCDL_V6I32Type, "Fp6">,
   // MLIR f8E3M2FN
  ScaleArgInfo<ROCDL_V6I32Type, "Bf6">
] in {
  foreach largeT = [
    ScaleArgInfo<ROCDL_V32F16Type, "F16">,
    ScaleArgInfo<ROCDL_V32BF16Type, "Bf16">,
    ScaleArgInfo<ROCDL_V32F32Type, "F32">,
  ] in {
    // Note: rouding down f32 values has a special case where
    // we have to use 2 16xf32 arguments.
    if !ne(largeT.name, "f32") then {
      def ROCDL_CvtScaleF32Pk32 # smallT.nameForOp # largeT.nameForOp # Op :
          ROCDL_ConcreteNonMemIntrOp<"cvt.scalef32.pk32." # smallT.name # "." # largeT.name,
            [Pure], 1>,
          Arguments<(ins largeT.type:$src, F32:$scale)> {
        let results = (outs smallT.type:$res);
        let summary = "Scale and convert packed "
          # largeT.name # " to packed " # smallT.name;
        let description = [{
          Convert 32 packed }] # largeT.name # [{ values to packed }]
          # smallT.name # [{, dividing by the exponent part of `scale`
          before doing so.
        }];
        let assemblyFormat = [{
          attr-dict $src `,` $scale `:` type($res)
        }];
      }
    } // if

    def ROCDL_CvtScaleF32SrPk32 # smallT.nameForOp # largeT.nameForOp # Op :
        ROCDL_ConcreteNonMemIntrOp<"cvt.scalef32.sr.pk32." # smallT.name # "." # largeT.name,
          [Pure], 1>,
        Arguments<(ins largeT.type:$src, I32:$seed, F32:$scale)> {
      let results = (outs smallT.type:$res);
      let summary = "Scale and convert packed "
        # largeT.name # " to packed " # smallT.name
        # " with stochiastic rounding";
      let description = [{
        Convert 32 packed }] # largeT.name # [{ values to packed }]
        # smallT.name # [{, dividing by the exponent part of `scale`
        before doing so and applying random rounding derived from
        `seed`.
      }];
      let assemblyFormat = [{
        attr-dict $src `,` $seed `,` $scale `:` type($res)
      }];
    }

    def ROCDL_CvtScaleF32Pk32 # largeT.nameForOp # smallT.nameForOp # Op :
        ROCDL_ConcreteNonMemIntrOp<"cvt.scalef32.pk32." # largeT.name # "." # smallT.name,
          [Pure], 1>,
        Arguments<(ins smallT.type:$src, F32:$scale)> {
      let results = (outs largeT.type:$res);
      let summary = "Scale and convert packed "
        # smallT.name # " to packed " # largeT.name;
      let description = [{
        Convert 32 packed }] # smallT.name # [{ values to packed }]
        # largeT.name # [{, multiplying by the exponent part of `scale`
        before doing so.
      }];
      let assemblyFormat = [{
        attr-dict $src `,` $scale `:` type($res)
      }];
    }
  } // foreach largeT

  def ROCDL_CvtScaleF322xPk16 # smallT.nameForOp # F32Op :
      ROCDL_ConcreteNonMemIntrOp<"cvt.scalef32.2xpk16." # smallT.name # ".f32",
        [Pure], 1>,
      Arguments<(ins ROCDL_V16F32Type:$src0, ROCDL_V16F32Type:$src1, F32:$scale)> {
    let results = (outs smallT.type:$res);
    let summary = "Scale and convert two vector<16xf32> to 32 packed " # smallT.name;
    let description = [{
      Convert 32 single-precision float values, packed into two length-16
      vectors that will be logically concanenated, to packed }]
      # smallT.name # [{, dividing by the exponent part of `scale`
      before doing so.
    }];
   let assemblyFormat = [{
      attr-dict $src0 `,` $src1 `,` $scale `:` type($res)
    }];
  }
} // forach smallT

//===---------------------------------------------------------------------===//
// Scaled conversions to/from fp8/bf8 (f8E4M3FN / f8E5M2)
//===---------------------------------------------------------------------===//
foreach smallTOp = ["Fp8", "Bf8"] in {
  defvar smallT = !tolower(smallTOp);

  def ROCDL_CvtScaleF32F16 # smallTOp # Op :
      ROCDL_ConcreteNonMemIntrOp<"cvt.scalef32.f16." # smallT,
      [Pure], 1, [3, 4], ["srcSelIndex", "dstLoHiSel"]>,
    Arguments<(ins ROCDL_V2F16Type:$oldVdst, I32:$src, F32:$scale, I32Attr:$srcSelIndex, I1Attr:$dstLoHiSel)> {
    let results = (outs ROCDL_V2F16Type:$res);
    let summary = "Scaled convert " # smallT # " from packed vector to f16, updating tied result";
    let description = [{
      Convert a }] # smallT # [{ byte from `src`, selected by
      `srcSelIndex`, to f16 while multiplying it by the expontent of `scale`,
      and place it into the `dstLoHiSel`th bit
      of `oldVdst` preserving the other element of that vector in
      the return value.

      The bytes are stored as an `i32` and not a `<4 x i8>`.
    }];
    let assemblyFormat = [{
      attr-dict $src `[` $srcSelIndex `]` `,` $scale `->` $oldVdst `[` $dstLoHiSel `]` `:` type($res)
    }];
  }

  def ROCDL_CvtScaleF32F32 # smallTOp # Op :
      ROCDL_ConcreteNonMemIntrOp<"cvt.scalef32.f32." # smallT,
      [Pure], 1, [2], ["srcSelIndex"]>,
    Arguments<(ins I32:$src, F32:$scale, I32Attr:$srcSelIndex)> {
    let results = (outs F32:$res);
    let summary = "Scaled convert " # smallT # " from packed vector to f32";
    let description = [{
      Convert a }] # smallT # [{ byte from `src`, selected by
      `srcSelIndex`, to f32, multiplying it by the exponent of `scale`.

      The bytes are stored in an `i32`, not a `<4 x i8>`.
    }];
    let assemblyFormat = [{
      attr-dict $src `[` $srcSelIndex `]` `,` $scale `:` type($res)
    }];
  }

  def ROCDL_CvtScaleF32Pk # smallTOp # F32Op :
      ROCDL_ConcreteNonMemIntrOp<"cvt.scalef32.pk." # smallT # ".f32",
      [Pure], 1, [4], ["dstLoHiSel"]>,
    Arguments<(ins ROCDL_V2I16Type:$oldVdst, F32:$src0, F32:$src1, F32:$scale, I1Attr:$dstLoHiSel)> {
    let results = (outs ROCDL_V2I16Type:$res);
    let summary = "Scaled convert two f32 to two " # smallT # ", updating packed vector";
    let description = [{
      Convert two f32 values in `src0` and `src1` to two }] # smallT # [{ bytes,
      dividing by the exponent in `scale`. The bytes are packed into
      a 16-bit value which is inserted into `oldVdst` at the `dstLoHiSel`
      position, with the entire updated vector being returned.
    }];
    let assemblyFormat = [{
      attr-dict  $src0 `,` $src1 `,` $scale `->` $oldVdst `[` $dstLoHiSel `]` `:` type($res)
    }];
  }

  foreach largeT = [
    ScaleArgInfo<ROCDL_V2F16Type, "F16">,
    ScaleArgInfo<ROCDL_V2BF16Type, "Bf16">,
  ] in {
    def ROCDL_CvtScaleF32Pk # smallTOp # largeT.nameForOp # Op :
          ROCDL_ConcreteNonMemIntrOp<"cvt.scalef32.pk." # smallT # "." # largeT.name,
          [Pure], 1, [3], ["dstLoHiSel"]>,
        Arguments<(ins ROCDL_V2I16Type:$oldVdst, largeT.type:$src0, F32:$scale, I1Attr:$dstLoHiSel)> {
      let results = (outs ROCDL_V2I16Type:$res);
      let summary = "Scaled convert two " # largeT.name # "to two " # smallT # ", updating packed vector";
      let description = [{
        Convert two }] # largeT.name # [{ values in `src0` to two }]
        # smallT # [{ bytes, dividing by the exponent in `scale`. The bytes are
        packed into a 16-bit value which is inserted into `oldVdst` at the
        `dstLoHiSel` position, with the entire updated vector being returned.
      }];
      let assemblyFormat = [{
        attr-dict $src0 `,` $scale `->` $oldVdst `[` $dstLoHiSel `]` `:` type($res)
      }];
    }
  } // foreach largeT

  foreach largeT = [
    ScaleArgInfo<ROCDL_V2F16Type, "F16">,
    ScaleArgInfo<ROCDL_V2BF16Type, "Bf16">,
    ScaleArgInfo<ROCDL_V2F32Type, "F32">
  ] in {
    def ROCDL_CvtScaleF32Pk # largeT.nameForOp # smallTOp # Op :
          ROCDL_ConcreteNonMemIntrOp<"cvt.scalef32.pk." # largeT.name # "." # smallT,
          [Pure], 1, [2], ["srcLoHiSel"]>,
        Arguments<(ins I32:$src, F32:$scale, I1Attr:$srcLoHiSel)> {
      let results = (outs largeT.type:$res);
      let summary = "Scaled convert two " # smallT # "to two " # largeT.name #;
      let description = [{
        Convert two packed }] # smallT # [{ values in `src0` to two }]
        # largeT.name # [{ values, multiplying by the exponent in `scale`.
        The two values to be converted are selected from the low or high half
        of `src` (a packed vector represented as an `i32`)
        on the basis of `srcLoHiSel`.
      }];
      let assemblyFormat = [{
        attr-dict $src `[` $srcLoHiSel `]` `,` $scale `:` type($res)
      }];
    }
  } // foreach largeT

  foreach largeT = [
    ScaleArgInfo<F32, "F32">,
    ScaleArgInfo<F16, "F16">,
    ScaleArgInfo<BF16, "BF16">
  ] in {
    def ROCDL_CvtScaleF32Sr # smallTOp # largeT.nameForOp # Op :
          ROCDL_ConcreteNonMemIntrOp<"cvt.scalef32.sr." # smallT # "." # largeT.name,
          [Pure], 1, [4], ["dstSelIndex"]>,
        Arguments<(ins I32:$oldVdst, largeT.type:$src0, I32:$seed, F32:$scale, I32Attr:$dstSelIndex)> {
      let results = (outs I32:$res);
      let summary = "Scaled convert " # largeT.name # "to " # smallT # " with stochiastic rounding, updating packed vector";
      let description = [{
        Convert a }] # largeT.name # [{ value in `src0` to a }]
        # smallT # [{ bytes, dividing by the exponent in `scale` and using `seed`
        for stochiastic rounding. Place the resulting byte in the
        `dstSelIndex`th bit of `oldVdst` and return the entire packed vector,
        which is stored as an `i32`.
      }];
      let assemblyFormat = [{
        attr-dict $src0 `,` $seed `,` $scale `->` $oldVdst `[` $dstSelIndex `]` `:` type($res)
      }];
    }
  } // foreach largeT
} // foreach smallTOp

//===---------------------------------------------------------------------===//
// Scaled conversions to/from fp4 (f4E2M1FN)
//===---------------------------------------------------------------------===//

foreach largeT = [
  ScaleArgInfo<ROCDL_V2F16Type, "F16">,
  ScaleArgInfo<ROCDL_V2BF16Type, "Bf16">,
  ScaleArgInfo<ROCDL_V2F32Type, "F32">,
] in {
  // Note: rouding down f32 values has a special case where
  // we have to use 2 float arguments.
  if !ne(largeT.name, "f32") then {
    def ROCDL_CvtScaleF32PkFp4 # largeT.nameForOp # Op :
        ROCDL_ConcreteNonMemIntrOp<"cvt.scalef32.pk.fp4." # largeT.name,
          [Pure], 1, [3], ["dstSelIndex"]>,
        Arguments<(ins I32:$oldVdst, largeT.type:$src, F32:$scale, I32Attr:$dstSelIndex)> {
      let results = (outs I32:$res);
      let summary = "Scale and convert two "
        # largeT.name # " to packed fp4, updating tied vector";
      let description = [{
        Convert two packed }] # largeT.name # [{ values to packed
        fp4, dividing by the exponent part of `scale`
        before doing so.

        The two scaled values are packed  into a byte.
        That byte is used to update the `dstSelIndex`th
        byte of `oldVdst`, which is returned in its entirity.
      }];
      let assemblyFormat = [{
        attr-dict $src `,` $scale `->` $oldVdst `[` $dstSelIndex `]` `:` type($res)
      }];
    }
  } // if

  def ROCDL_CvtScaleF32SrPkFp4 # largeT.nameForOp # Op :
      ROCDL_ConcreteNonMemIntrOp<"cvt.scalef32.sr.pk.fp4." # largeT.name,
        [Pure], 1, [4], ["dstSelIndex"]>,
      Arguments<(ins I32:$oldVdst, largeT.type:$src, I32:$seed, F32:$scale, I32Attr:$dstSelIndex)> {
    let results = (outs I32:$res);
    let summary = "Scale and convert two "
      # largeT.name # " to packed fp4 with stochiastic rounding, updating tied vector";
    let description = [{
      Convert two packed }] # largeT.name # [{ values to packed
      fp4, dividing by the exponent part of `scale`
      before doing so and using `seed` as the random seed for
      stochiastic rounding.

      The two scaled values are packed (little-endian)
      into a byte. That byte is used to update the `dstSelIndex`th
      byte of `oldVdst`, which is returned in its entirity.
    }];
    let assemblyFormat = [{
      attr-dict $src `,` $seed `,` $scale `->` $oldVdst `[` $dstSelIndex `]` `:` type($res)
    }];
  }

  def ROCDL_CvtScaleF32Pk # largeT.nameForOp # Fp4Op :
      ROCDL_ConcreteNonMemIntrOp<"cvt.scalef32.pk." # largeT.name # ".fp4",
        [Pure], 1, [2], ["srcSelIndex"]>,
      Arguments<(ins I32:$src, F32:$scale, I32Attr:$srcSelIndex)> {
    let results = (outs largeT.type:$res);
    let summary = "Scale and convert two packed fp4 to packed " # largeT.name;
    let description = [{
      Convert two packed fp4 (f4E2M1) values  stored as one byte of a 32-bit integer
      to packed }] # largeT.name # [{, multiplying by the exponent part of `scale`
      before doing so.

      The byte to convert is chosen by `srcSelIndex`.
    }];
    let assemblyFormat = [{
      attr-dict $src `[` $srcSelIndex `]` `,` $scale `:` type($res)
    }];
  }
} // foreach largeT

def ROCDL_CvtScaleF32PkFp4F32Op :
    ROCDL_ConcreteNonMemIntrOp<"cvt.scalef32.pk.fp4.f32",
      [Pure], 1, [4], ["dstSelIndex"]>,
    Arguments<(ins I32:$oldVdst, F32:$src0, F32:$src1, F32:$scale, I32Attr:$dstSelIndex)> {
  let results = (outs I32:$res);
  let summary = "Scale and convert two f32 values to two packed fp4, updating tied vector";
  let description = [{
    Convert two single-precision float values, passed in `src0` and `src1`
    into two fp4 values, dividing them by the expontent part of `scale`
    before doing so.

    The two scaled values are packed  into a byte.
    That byte is used to update the `dstSelIndex`th
    byte of `oldVdst`, which is returned in its entirity.

    Example:
    ```mlir
    // Scaled convert two f32 values to packed fp4 in byte 0 of old.
    %0 = rocdl.cvt.scalef32.pk.fp4.f32 %a, %b, %scale -> %old[0] : i32
    ```
  }];
 let assemblyFormat = [{
    attr-dict $src0 `,` $src1 `,` $scale `->` $oldVdst `[` $dstSelIndex `]` `:` type($res)
  }];
}
} // let partition = ROCDL_ConvertPartition

//===----------------------------------------------------------------------===//
// FMED3 operations
//===----------------------------------------------------------------------===//

let partition = ROCDL_MathPartition in {
def ROCDL_FMed3Op : ROCDL_IntrOp<"fmed3", [0], [], [Pure, AllTypesMatch<["res", "src0", "src1", "src2"]>], 1>,
  Arguments<(ins LLVM_ScalarOrVectorOf<LLVM_AnyFloat>:$src0,
                 LLVM_ScalarOrVectorOf<LLVM_AnyFloat>:$src1,
                 LLVM_ScalarOrVectorOf<LLVM_AnyFloat>:$src2)> {
  let results = (outs LLVM_ScalarOrVectorOf<LLVM_AnyFloat>:$res);
  let summary = "Median of three float/half values";
  let description = [{
    Computes the median of three floating-point values using the AMDGPU fmed3 intrinsic.
    This operation is equivalent to `max(min(a, b), min(max(a, b), c))` but uses the
    hardware-accelerated V_MED3_F16/V_MED3_F32 instruction for better performance.

    The operation supports both scalar and vector floating-point types (f16, f32).

    Example:
    ```mlir
    // Scalar f32 median
    %result = rocdl.fmed3 %a, %b, %c : f32

    // Vector f16 median
    %result = rocdl.fmed3 %va, %vb, %vc : vector<4xf16>
    ```
  }];
  let assemblyFormat = [{
    $src0 `,` $src1 `,` $src2 attr-dict `:` type($res)
  }];
}

//===----------------------------------------------------------------------===//
// Math operations
//===----------------------------------------------------------------------===//

class ROCDL_Math_IntrOp<string mnemonic, list<Trait> traits = [Pure]> :
  ROCDL_IntrOp<mnemonic, [0], [], !listconcat(traits, [AllTypesMatch<["arg", "res"]>]), 1>,
  Arguments<(ins LLVM_AnyFloat:$arg)> {
  let results = (outs LLVM_AnyFloat:$res);
  let description = [{
    Note: In the general case, prefer the conventional `arith`, `math`, or `llvm` ops over this.
    Use this ROCDL-specific operation only when you fully understand its implication and
    when it is strictly necessary. This op is usually chosen when a small loss in precision is
    acceptable in exchange for higher execution speed.

    Example:
    ```mlir
    %0 = rocdl.}] # mnemonic # [{ %a f32 -> f32
    ```
  }];
  let assemblyFormat =
    "$arg qualified(type($arg)) attr-dict `->` qualified(type($res))";
}

def ROCDLTanh : ROCDL_Math_IntrOp<"tanh">;
def ROCDLSin : ROCDL_Math_IntrOp<"sin">;
def ROCDLCos : ROCDL_Math_IntrOp<"cos">;
def ROCDLRcp : ROCDL_Math_IntrOp<"rcp">;
def ROCDLExp : ROCDL_Math_IntrOp<"exp">;
def ROCDLExp2 : ROCDL_Math_IntrOp<"exp2"> {
  let arguments = (ins AnyTypeOf<[F16, BF16, F32]>:$arg);
  let results = (outs AnyTypeOf<[F16, BF16, F32]>:$res);
  let llvmBuilder = [{
    llvm::Type *ty = $_resultType;
    llvm::Intrinsic::ID id = ty->isFloatTy()  ? llvm::Intrinsic::amdgcn_exp2_f32
                             : ty->isHalfTy() ? llvm::Intrinsic::amdgcn_exp2_f16
                                              : llvm::Intrinsic::amdgcn_exp2_bf16;
    $res = createIntrinsicCall(builder, id, {$arg});
  }];
}
def ROCDLLog : ROCDL_Math_IntrOp<"log">;
def ROCDLSqrt : ROCDL_Math_IntrOp<"sqrt">;
def ROCDLRsq : ROCDL_Math_IntrOp<"rsq">;
} // let partition = ROCDL_MathPartition

//===----------------------------------------------------------------------===//
// ROCDL target attribute.
//===----------------------------------------------------------------------===//

def ROCDL_TargetAttr :
    ROCDL_Attr<"ROCDLTarget", "target"> {
  let description = [{
    ROCDL target attribute for controlling compilation of AMDGPU targets. All
    parameters decay into default values if not present.

    Examples:

    1. Target with default values.
    ```
      gpu.module @mymodule [#rocdl.target] attributes {...} {
        ...
      }
    ```

    2. Target with `gfx90a` chip and fast math.
    ```
      gpu.module @mymodule [#rocdl.target<chip = "gfx90a", flags = {fast, no_wave64}>] {
        ...
      }
    ```
  }];
  let parameters = (ins
    DefaultValuedParameter<"int", "2", "Optimization level to apply.">:$O,
    StringRefParameter<"Target triple.", "\"amdgcn-amd-amdhsa\"">:$triple,
    StringRefParameter<"Target chip.", "\"gfx900\"">:$chip,
    StringRefParameter<"Target chip features.", "\"\"">:$features,
    // Also update the default builder below and rocdl-attach-target in
    // Dialect/GPU/Transforms/Passes.td .
    StringRefParameter<"ABI version.", "\"600\"">:$abi,
    OptionalParameter<"DictionaryAttr", "Target specific flags.">:$flags,
    OptionalParameter<"ArrayAttr", "Files to link to the LLVM module.">:$link
  );
  let assemblyFormat = [{
    (`<` struct($O, $triple, $chip, $features, $abi, $flags, $link)^ `>`)?
  }];
  let builders = [
    AttrBuilder<(ins CArg<"int", "2">:$optLevel,
                     CArg<"StringRef", "\"amdgcn-amd-amdhsa\"">:$triple,
                     CArg<"StringRef", "\"gfx900\"">:$chip,
                     CArg<"StringRef", "\"\"">:$features,
                     CArg<"StringRef", "\"600\"">:$abiVersion,
                     CArg<"DictionaryAttr", "nullptr">:$targetFlags,
                     CArg<"ArrayAttr", "nullptr">:$linkFiles), [{
      return Base::get($_ctxt, optLevel, triple, chip, features, abiVersion,
                       targetFlags, linkFiles);
    }]>
  ];
  let skipDefaultBuilders = 1;
  let genVerifyDecl = 1;
  let extraClassDeclaration = [{
    bool hasFlag(StringRef flag) const;
    bool hasWave64() const;
    bool hasFastMath() const;
    bool hasDaz() const;
    bool hasFiniteOnly() const;
    bool hasUnsafeMath() const;
    bool hasCorrectSqrt() const;
  }];
  let extraClassDefinition = [{
    bool $cppClass::hasFlag(StringRef flag) const {
      if (DictionaryAttr flags = getFlags())
        return flags.get(flag) != nullptr;
      return false;
    }
    bool $cppClass::hasWave64() const {
      return hasFlag("wave64") || !hasFlag("no_wave64");
    }
    bool $cppClass::hasFastMath() const {
      return hasFlag("fast");
    }
    bool $cppClass::hasDaz() const {
      return hasFlag("daz");
    }
    bool $cppClass::hasFiniteOnly() const {
      return hasFlag("finite_only");
    }
    bool $cppClass::hasUnsafeMath() const {
      return hasFlag("unsafe_math");
    }
    bool $cppClass::hasCorrectSqrt() const {
      return !hasFlag("unsafe_sqrt");
    }
  }];
}
#endif // ROCDLIR_OPS
