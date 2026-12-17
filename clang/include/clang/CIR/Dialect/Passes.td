//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_DIALECT_PASSES_TD
#define CLANG_CIR_DIALECT_PASSES_TD

include "mlir/Pass/PassBase.td"

class CIRPass<string passArg, string operation = "">
    : Pass<passArg, operation> {
  let cppNamespace = "::mlir";
}

def CIRCanonicalize : CIRPass<"cir-canonicalize"> {
  let summary = "Performs CIR canonicalization";
  let description = [{
    Perform canonicalizations on CIR and removes some redundant operations.

    This pass performs basic cleanup and canonicalization transformations that
    are not intended to affect CIR-to-source fidelity and high-level code
    analysis passes. Example transformations performed in this pass include
    empty scope cleanup, trivial `try` cleanup, redundant branch cleanup, etc.
    Those more "heavyweight" transformations and those transformations that
    could significantly affect CIR-to-source fidelity are performed in the
    `cir-simplify` pass.
  }];

  let constructor = "mlir::createCIRCanonicalizePass()";
  let dependentDialects = ["cir::CIRDialect"];
}

def CIRFoldEmptyBranches : CIRPass<"cir-fold-empty-branches"> {
  let summary = "Removes blocks that contain only an unconditional branch";
  let description = [{
    Removes every non-entry block that has no arguments, contains only a
    `cir.br`, and is the only predecessor of the `cir.br` destination. Each
    predecessor of such a block branches directly to the `cir.br`
    destination, passing the operands the `cir.br` passed.

    A `cir.br` with a `loop_id` is never removed, so loop metadata is
    preserved. No operations other than `cir.br` are erased.
  }];

  let constructor = "mlir::createCIRFoldEmptyBranchesPass()";
  let dependentDialects = ["cir::CIRDialect"];
}

def CIRForwardReturnSlot
    : CIRPass<"cir-forward-return-slot", "cir::FuncOp"> {
  let summary = "Return the value stored to the return slot directly";
  let description = [{
    In a function with a single `cir.return` of a value loaded from its
    `return_slot` alloca, returns the stored value instead and erases the load
    and the store. The store must either be the slot's only other use and
    reach the load through a chain of single predecessors, or immediately
    precede the load. The slot is erased once unused. Volatile and atomic
    accesses and record, array and complex slots are left alone.
  }];

  let constructor = "mlir::createCIRForwardReturnSlotPass()";
  let dependentDialects = ["cir::CIRDialect"];
}

def CIRSimplify : CIRPass<"cir-simplify"> {
  let summary = "Performs CIR simplification and code optimization";
  let description = [{
    The pass performs semantics-preserving code simplifications and optimizations
    on CIR while maintaining strict program correctness.

    Unlike the `cir-canonicalize` pass, these transformations may reduce the IR's
    structural similarity to the original source code as a trade-off for improved
    code quality. This can affect debugging fidelity by altering intermediate
    representations of folded expressions, hoisted operations, and other
    optimized constructs.

    Example transformations include ternary expression folding and code hoisting
    while preserving program semantics.
  }];
  let constructor = "mlir::createCIRSimplifyPass()";
  let dependentDialects = ["cir::CIRDialect"];
}

def HoistAllocas : CIRPass<"cir-hoist-allocas"> {
  let summary = "Hoist allocas to the entry of the function";
  let description = [{
    This pass hoist all non-dynamic allocas to the entry of the function.
    This is helpful for later code generation.
  }];
  let constructor = "mlir::createHoistAllocasPass()";
  let dependentDialects = ["cir::CIRDialect"];
}

def CIRFlattenCFG : CIRPass<"cir-flatten-cfg"> {
  let summary = "Produces flatten CFG";
  let description = [{
    This pass transforms CIR by inlining all the nested regions. Thus,
    the following conditions are true after the pass applied:
    - there are no nested regions in any function body
    - all the blocks in a function belong to the parent region
    In other words, this pass removes such CIR operations like IfOp, LoopOp,
    ScopeOp and etc. and produces a flat CIR.
  }];
  let constructor = "mlir::createCIRFlattenCFGPass()";
  let dependentDialects = ["cir::CIRDialect"];
}

def GotoElimination : CIRPass<"cir-goto-elimination", "mlir::ModuleOp"> {
  let summary = "Replace symbolic gotos with control-flow edges";
  let description = [{
    Rewrites `cir.goto` into control flow that the CFG and region-branch
    interfaces describe. A goto whose `cir.label` is in the same region becomes
    a `cir.br` to the label's block.

    Any other goto stores the label's id in a per-function slot. It leaves
    each region between it and the closest region that also holds the label
    through its normal exit: `cir.break` out of loop bodies and switches,
    `cir.yield` out of cleanup scopes, a false condition out of a loop's
    condition or step, and a branch to the final `cir.yield` of if, scope,
    ternary, try and catch regions, which yields poison for any values. It then enters each region on the way to the label:
    the op that holds the region is steered by a block right before it that
    takes the op's condition or switch value as an argument, and a while or for
    loop yields true from its condition without computing it. After each op the
    goto leaves, and at the start of each region it enters, a
    `cir.switch.flat` on the slot routes it onward. Cleanups and catch
    handlers run as they would for the goto.

    Switches are normalized first. A case that is not a direct child of its
    switch (as in Duff's device) becomes a label where it was, its body a scope,
    and a direct case with its values jumps to the label. Code before a
    switch's first case that holds a label a goto names or whose address is
    taken is reached only through gotos, so it moves out of the switch, off
    the normal path, and jumps into the first case or past the switch where it
    would have fallen into or left it. Code that nothing reaches stays in the
    switch, as classic codegen emits it.

    A computed goto branches to one block that takes its address and ends in
    a `cir.indirect_br`, as classic codegen's `indirectgoto` block does. The
    block sits in the closest region that holds every label whose address is
    taken; a computed goto elsewhere stores its address in a second slot and is
    routed there like a goto. A label outside that region hands its name, and
    with it its address, to a stub next to the block that goes on to the label.

    Gotos this cannot route yet are left for `cir-goto-solver`. A label that a
    routed goto named is erased, unless a remaining goto names it or its
    address is taken. A label that nothing names stays, so the code after it is
    kept, as classic codegen keeps it. A label's address is taken by a
    `cir.block_address` op, or by a block address attribute of a `cir.global`
    or `cir.const` anywhere in the module.
  }];
  let constructor = "mlir::createGotoEliminationPass()";
  let dependentDialects = ["cir::CIRDialect"];
  let statistics = [
    Statistic<"numSameRegionGotos", "same-region-gotos",
              "Gotos replaced with a branch in the same region">,
    Statistic<"numOutwardGotos", "outward-gotos",
              "Gotos routed out of enclosing regions to their label">,
    Statistic<"numInwardGotos", "inward-gotos",
              "Gotos routed into regions that hold their label">,
    Statistic<"numComputedGotos", "computed-gotos",
              "Computed gotos turned into gotos to an indirect branch">,
    Statistic<"numErasedLabels", "erased-labels",
              "Labels erased because branches now reach their blocks">,
  ];
}

def CIRFoldGotoDispatch : CIRPass<"cir-fold-goto-dispatch", "mlir::ModuleOp"> {
  let summary = "Branch straight to goto destinations on a flat CFG";
  let description = [{
    Folds the dispatches that `cir-goto-elimination` leaves on a goto's way
    out of and into regions: a load of the `goto_dest_slot` alloca followed by
    a `cir.switch.flat` on it. A forward dataflow over the slot's constant
    stores gives its value on each edge; on a case edge of FlattenCFG's cleanup
    dispatch, it is the value stored together with that case's cleanup id.
    Each edge into a dispatch whose value is known, looking through blocks
    that only forward to it, is redirected to the block the dispatch would
    pick. An edge that passes a constant to the block before an op a goto
    enters, which only branches on that argument, goes straight to the branch
    it would take; once only normal execution reaches that block, it merges
    into its predecessor. This repeats until nothing changes. Dispatches that
    nothing reaches any more are erased, and so is the slot once nothing loads
    it. Each slot is folded in the region whose entry block holds it: the
    function body, or an OpenMP region with allocas of its own.

    An address-taken label whose block then only branches on, such as the stub
    that goto elimination puts next to an indirect branch, moves onto the code
    it reaches, so that its address names a block normal execution reaches, as
    in classic codegen. LLVM deletes a block without predecessors, which would
    break a label difference once no computed goto is left.

    It runs after FlattenCFG, when the dispatches are plain blocks. It is a
    module pass because `cir.global` attributes can take a label's address; the
    functions are then processed in parallel.
  }];
  let constructor = "mlir::createCIRFoldGotoDispatchPass()";
  let dependentDialects = ["cir::CIRDialect"];
  let statistics = [
    Statistic<"numThreadedEdges", "threaded-edges",
              "Edges redirected past a goto dispatch">,
    Statistic<"numErasedSlots", "erased-slots",
              "Goto destination slots erased">,
  ];
}

def GotoSolver : CIRPass<"cir-goto-solver", "mlir::ModuleOp"> {
  let summary = "Replaces goto operations with branches";
  let description = [{
    This pass transforms CIR and replaces goto-s with branch
    operations to the proper blocks.
  }];
  let constructor = "mlir::createGotoSolverPass()";
  let dependentDialects = ["cir::CIRDialect"];
}

def CXXABILowering : CIRPass<"cir-cxxabi-lowering", "mlir::ModuleOp"> {
  let summary = "Lower CIR according to C++ ABI requirements";
  let description = [{
    This pass lowers CIR operations and types that represent high-level C/C++
    constructs to a more fundamental form according to the target ABI
    requirements.

    See the description of the `TargetLowering` pass for the difference between
    this pass and the `TargetLowering` pass.
  }];
  let constructor = "mlir::createCXXABILoweringPass()";
  let dependentDialects = ["cir::CIRDialect"];
}

def TargetLowering : CIRPass<"cir-target-lowering", "mlir::ModuleOp"> {
  let summary = "Lower CIR to a target-specific form";
  let description = [{
    This pass lowers CIR operations from a target-agnostic form to a
    target-specific form without considering ABI requirements.

    CIR has three passes in its lowering pipeline that transform input CIR
    according to target-specific requirements, scheduled in the pipeline by the
    following order:

      1. The `TargetLowering` pass.
      2. The `CXXABILowering` pass.
      3. The `CallConvLowering` pass.

    The `TargetLowering` pass acts more like a legalization pass. It ensures
    every operation in CIR conforms to the target's constraints. An example
    would be the handling of synchronization scopes of atomic operations. The
    x86 family of targets only support a system-wide synchronization scope, thus
    any atomic operations with a different synchronization scope would be
    transformed to use the system-wide scope in this pass.

    The `CXXABILowering` pass and the `CallConvLowering` pass transform the
    CIR according to the target's ABI requirements. The former handles all
    ABI-related lowering except for calling convention handling, which is
    handled specifically in the latter. Example transformations that the
    `CXXABILowering` pass could make include:

      - Replace C/C++ types that have an ABI-defined layout with more
        fundamental types corresponding to the ABI requirements. For example,
        the layout of the pointer-to-data-member type in C++ is ABI-defined,
        thus the `CXXABILowering` pass would replace all occurrences of this
        type according to the ABI requirements. With a typical target ABI, it
        will be replaced by the `ptrdiff_t` type since this is the type most
        ABIs use for the layout of the pointer-to-data-member type.
      - Replace CIR operations that have ABI-dependent implementations with more
        fundamental operations. For example, the `dynamic_cast` operator in C++
        is implemented in an ABI-dependent way, typically by calling into a
        library function provided by the implementation. The `CXXABILowering`
        pass would thus replace all `cir.dyn_cast` operations with corresponding
        library function calls.

    The `CallConvLowering` pass is dedicated to handle calling conventions. It
    rewrites function signatures according to calling convention requirements,
    and updates function body and call sites accordingly. For example, when
    passing a large struct by value in C/C++, most ABIs require passing a
    pointer to a copy of the struct instead. Thus, the `CallConvLowering` pass
    would rewrite function signatures that take a value of a large struct type
    to take a pointer to the struct type instead, and update the function body
    and the call sites accordingly.
  }];
  let constructor = "mlir::createTargetLoweringPass()";
  let dependentDialects = ["cir::CIRDialect"];
}

def CIREHABILowering : CIRPass<"cir-eh-abi-lowering", "mlir::ModuleOp"> {
  let summary = "Lower flattened CIR EH operations to target-specific ABI form";
  let description = [{
    This pass lowers the ABI-agnostic exception handling operations produced by
    CFG flattening into an ABI-specific form. Currently only the Itanium C++
    ABI is implemented.

    For the Itanium ABI, the pass performs the following transformations:
      - Replaces `cir.eh.initiate` with `cir.eh.inflight_exception`
      - Replaces `cir.eh.dispatch` with `cir.eh.typeid` + comparison chains
      - Removes `cir.begin_cleanup` and `cir.end_cleanup` operations
      - Replaces `cir.begin_catch` with a call to `__cxa_begin_catch`
      - Replaces `cir.end_catch` with a call to `__cxa_end_catch`
      - Replaces `cir.resume` with `cir.resume.flat`
      - Sets the personality function attribute on functions that require EH

    If a non-Itanium ABI is specified, the pass emits a diagnostic indicating
    that the target is not yet implemented.
  }];
  let constructor = "mlir::createCIREHABILoweringPass()";
  let dependentDialects = ["cir::CIRDialect"];
}

def LoweringPrepare : CIRPass<"cir-lowering-prepare", "mlir::ModuleOp"> {
  let summary = "Lower to more fine-grained CIR operations before lowering to "
    "other dialects";
  let description = [{
    This pass does preparation work for lowering to other dialects. For example,
    it may expand the global variable initialziation in a more ABI-friendly form.
  }];
  let constructor = "mlir::createLoweringPreparePass()";
  let dependentDialects = ["cir::CIRDialect"];
}

def IdiomRecognizer : CIRPass<"cir-idiom-recognizer", "mlir::ModuleOp"> {
  let summary = "Raise calls to C/C++ libraries to CIR operations";
  let description = [{
    This pass recognizes idiomatic C++ usage and captures information about C++
    standard library containers, library functions calls, and types into CIR
    operations, attributes and types.
  }];
  let constructor = "mlir::createIdiomRecognizerPass()";
  let dependentDialects = ["cir::CIRDialect"];
}

def LibOpt : CIRPass<"cir-lib-opt"> {
  let summary = "Optimize C/C++ library calls";
  let description = [{
    This pass applies transformations on C/C++ standard library idioms,
    such as library function calls and structs raised to CIR operations
     using the `cir-idiom-recognize` pass.
  }];

  let constructor = "mlir::createLibOptPass()";
  let dependentDialects = ["cir::CIRDialect"];
}

def CallConvLowering : CIRPass<"cir-call-conv-lowering", "mlir::ModuleOp"> {
  let summary = "Lower CIR function signatures and call sites to match target ABI";
  let description = [{
    This pass rewrites `cir.func` signatures and `cir.call` sites to match the
    target ABI's calling convention requirements (extension attributes, struct
    coercion, sret/byval indirect passing, struct flattening, etc.).

    Requirements on the input IR:

    - All C++-specific CIR types must already be lowered to ABI-relevant
      shapes.  In particular, member pointers and method types must have
      been rewritten by `CXXABILowering` so that the pass sees only the
      final ABI representation of each value.
    - The module must carry a `dlti.dl_spec` attribute so the classifier
      can query type sizes and alignments.

    Two driver modes select how each function's classification is computed:

    - `target=<name>` selects an ABI target.  The clang pipeline picks the
      target from the module triple.  Supported targets:
      - `"x86_64"`: System V.
      - `"amdgpu"`: AMDGPU.
      - `"spirv"`: SPIR-V (`spirv`, `spirv32`, `spirv64` triples).
      - `"aarch64"`: AAPCS64 and its Darwin variant.
      - `"test"`: the MLIR test target in `mlir/lib/ABI/Targets/Test/`.
      Other targets will be added as the LLVM ABI library ships them.
    - `classification-attr=<name>` reads a `DictionaryAttr` named `<name>`
      from each `cir.func` and parses it via the test-target injection
      helper.  Used by tests to inject arbitrary classifications without
      depending on a real ABI target.

    Exactly one of the two options must be set.
  }];
  let constructor = "mlir::createCallConvLoweringPass()";
  let dependentDialects = ["cir::CIRDialect"];
  let options = [
    Option<"target", "target", "cir::CallConvTarget",
           /*default=*/"cir::CallConvTarget::None",
           "Target whose ABI rules drive classification",
           [{::llvm::cl::values(
             clEnumValN(cir::CallConvTarget::Test, "test",
                        "MLIR test ABI target"),
             clEnumValN(cir::CallConvTarget::X86_64, "x86_64",
                        "x86_64 System V"),
             clEnumValN(cir::CallConvTarget::AMDGPU, "amdgpu",
                        "AMDGPU"),
             clEnumValN(cir::CallConvTarget::SPIRV, "spirv", "SPIR-V"),
             clEnumValN(cir::CallConvTarget::AArch64, "aarch64",
                        "AArch64 AAPCS64")
           )}]>,
    Option<"classificationAttr", "classification-attr", "std::string",
           /*default=*/"\"\"",
           "Function attribute name carrying a pre-built FunctionClassification "
           "DictionaryAttr (alternative to target=, used by tests)">,
    Option<"x86AvxAbiLevel", "x86-avx-abi-level", "llvm::abi::X86AVXABILevel",
           /*default=*/"llvm::abi::X86AVXABILevel::None",
           "AVX ABI level for the x86_64 target",
           [{::llvm::cl::values(
             clEnumValN(llvm::abi::X86AVXABILevel::None, "none", "No AVX"),
             clEnumValN(llvm::abi::X86AVXABILevel::AVX, "avx", "AVX"),
             clEnumValN(llvm::abi::X86AVXABILevel::AVX512, "avx512", "AVX512")
           )}]>,
    Option<"allowsX86TargetAttrAvx", "x86-target-attr-avx", "bool",
           /*default=*/"true",
           "Let a function's own target features raise its AVX ABI level "
           "above x86-avx-abi-level">,
  ];
}

#endif // CLANG_CIR_DIALECT_PASSES_TD
