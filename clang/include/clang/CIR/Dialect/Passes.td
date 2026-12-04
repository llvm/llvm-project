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

def ACCCIRPointerSectionRewrite : CIRPass<"acc-cir-pointer-section-rewrite"> {
  let summary = "Rewrite CIR OpenACC pointer sections to map the pointee";
  let description = [{
    A data clause on a section of a pointer variable, such as
    `copyin(p[0:4])`, is a data entry operation on the address of the pointer
    variable with the bounds of the section. The bounds describe the data the
    pointer points to. This pass makes the entry operation, and the exit
    operation paired with it, map the data: their variable is the value loaded
    from the pointer variable instead of the pointer variable. In the region of
    the construct that lists the entry, the loads of the pointer variable yield
    the result of the entry, which is the device address of the data. If the
    region does more than read the pointer variable, it uses a device-side slot
    holding that device address instead.
  }];
  let dependentDialects = ["cir::CIRDialect", "mlir::acc::OpenACCDialect"];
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

def OffloadRaise : CIRPass<"cir-offload-raise", "mlir::ModuleOp"> {
  let summary = "Raise host kernel launches to cir.offload.launch";
  let description = [{
    Turns a `cir.offload.container` into linked form. The host symbols move to
    the container top level and each device module is renamed
    `cir.device.N`. Each launch site in the shape CIRGen emits becomes a
    `cir.offload.launch` that refers to the kernel in every device module.
    `cudaMalloc`/`hipMalloc` and `cudaFree`/`hipFree` calls become
    `cir.offload.alloc` and `cir.offload.free`.

    The machinery these ops stand for (device stubs, kernel handles and
    runtime declarations) moves to `module @cir.runtime`, together with what
    lowering needs to rebuild the calls and the flat container. Symbols in it
    are never erased by `symbol-dce`.

    A public kernel gets `nested` visibility when every launch of it is
    raised: the host stub has internal linkage, nothing but the stub refers to
    it, and no device code refers to the kernel. Stock `sccp` then propagates
    launch arguments into the kernel and `symbol-dce` erases kernels that are
    never launched.

    `cir-offload-lower` gives back the flat container.
  }];
  let options = [
    Option<"closedWorld", "closed-world", "bool", /*default=*/"true",
           "Give kernels whose launches are all raised nested visibility">,
  ];
  let constructor = "mlir::createOffloadRaisePass()";
  let dependentDialects = ["cir::CIRDialect"];
}

def OffloadLower : CIRPass<"cir-offload-lower", "mlir::ModuleOp"> {
  let summary = "Lower cir.offload.launch and restore the flat container";
  let description = [{
    Inverse of `cir-offload-raise`. Each `cir.offload.launch` becomes the push
    configuration call, the `cir.if` and the stub call, each allocation and
    free the runtime call. The runtime module goes back into the host module,
    minus the stubs no launch is left for. Kernel visibility and device module
    names are restored.
  }];
  let constructor = "mlir::createOffloadLowerPass()";
  let dependentDialects = ["cir::CIRDialect"];
}

def OffloadSCCP : CIRPass<"cir-offload-sccp", "mlir::ModuleOp"> {
  let summary = "Run sccp with each device module as the launch callee";
  let description = [{
    A `cir.offload.launch` calls the kernel in the first device module. With
    several device modules, this runs `sccp` once per module, each time with
    the launches calling that module's copy of the kernel.
  }];
  let constructor = "mlir::createOffloadSCCPPass()";
  let dependentDialects = ["cir::CIRDialect"];
}

def OffloadDeadKernelElimination
    : CIRPass<"cir-offload-dead-kernel-elimination", "mlir::ModuleOp"> {
  let summary = "Remove device kernels that can never be launched";
  let description = [{
    Runs on an offload container module and deletes device kernels that are
    provably unreachable, using the host<->device correspondence from
    `KernelBindingTable`.

    The pass is anchored on a module; it acts only when the module carries the
    `cir.offload.container` unit attribute, leaving any other module alone.

    A kernel is removed when it is not launchable outside this container:

      - a host stub with internal linkage and no launch left (its device
        kernels die with it), or
      - a device kernel with no host stub at all -- a static/anonymous kernel
        never launched in this TU, since an externally-linked kernel always
        emits an external stub -- provided device code does not still
        reference it (dynamic parallelism / address-taken).

    Externally-linked kernels are always preserved: another TU may launch them
    through their external host stub. Scoped to the non-RDC pipeline.

    Dynamic parallelism follows NVIDIA's terminology: kernel A launches kernel B
    from device code, so B has no host stub -- yet B is live and must be kept.
    https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/dynamic-parallelism.html
  }];
  let constructor = "mlir::createOffloadDeadKernelEliminationPass()";
  let dependentDialects = ["cir::CIRDialect"];
  let statistics = [
    Statistic<"numStubsErased", "num-stubs-erased",
              "Number of dead host stubs removed">,
    Statistic<"numKernelsErased", "num-kernels-erased",
              "Number of unlaunchable device kernels removed">,
    Statistic<"numKernelsPreserved", "num-kernels-preserved",
              "Number of stubless device kernels kept because device code "
              "still references them">,
  ];
}

def OffloadKernelArgConstantPropagation
    : CIRPass<"cir-offload-kernel-arg-const-prop", "mlir::ModuleOp"> {
  let summary = "Propagate constant launch arguments into device kernels";
  let description = [{
    Runs on an offload container module. When every launch of a kernel passes
    the same constant for a given argument, the uses of that argument inside
    the device kernel are replaced by the constant.

    The pass is anchored on a module; it acts only when the module carries the
    `cir.offload.container` unit attribute, leaving any other module alone.

    Only device code is rewritten. The kernel signature, the host argument
    buffer and the registration of the kernel are all left alone, so the
    argument simply becomes unused on the device side.

    The rewrite requires every launch to be visible. That holds when the host
    stub has internal linkage, so no other TU can call it, and every reference
    to the stub outside its own body is a direct call: a stub whose address
    escapes may be called indirectly with arguments this pass cannot see. The
    stub always references itself, since it passes its own address to
    `cudaLaunchKernel`.

    Requires the launch arguments to already be constants at the call site,
    which for anything but a literal means `mem2reg` and `sccp` have run.
  }];
  let constructor = "mlir::createOffloadKernelArgConstantPropagationPass()";
  let dependentDialects = ["cir::CIRDialect"];
  let statistics = [
    Statistic<"numArgsPropagated", "num-args-propagated",
              "Number of device kernel arguments replaced by a constant">,
    Statistic<"numKernelsRewritten", "num-kernels-rewritten",
              "Number of device kernels with at least one argument replaced">,
    Statistic<"numKernelsSkipped", "num-kernels-skipped",
              "Number of kernels skipped before any argument was examined">,
  ];
}

def OffloadLaunchBoundsPropagation
    : CIRPass<"cir-offload-launch-bounds-propagation", "mlir::ModuleOp"> {
  let summary = "Infer device kernel launch bounds from host launch sites";
  let description = [{
    Runs over a `cir.offload.container`. When every launch of a kernel is
    visible and uses a compile-time block size, the largest block size any of
    them uses is recorded on the device kernel as `nvvm.maxntid`, the bound the
    user could have written with `__launch_bounds__`.

    The bound lets ptxas budget registers against the real block size instead of
    the 1024-thread ceiling, and lets `NVVMIntrRange` narrow the range metadata
    on `tid` reads.

    Requires every launch to be visible, on the same terms as the kernel
    argument constant propagation pass: the host stub has internal linkage and
    every reference to it outside its own body is a recorded launch. A launch
    this container cannot see may use a larger block, and exceeding `maxntid` is
    a launch failure rather than a slowdown.

    An existing bound is only ever tightened. A kernel whose geometry could not
    be traced, or whose block size is a runtime value at any site, is left
    alone.

    Requires the launch geometry to already be constant at the call site, which
    for anything but a literal means `mem2reg` and `sccp` have run.
  }];
  let constructor = "mlir::createOffloadLaunchBoundsPropagationPass()";
  let dependentDialects = ["cir::CIRDialect"];
}

def OffloadPointerFacts
    : CIRPass<"cir-offload-pointer-facts", "mlir::ModuleOp"> {
  let summary = "Stamp launch-derived pointer facts on kernel parameters";
  let description = [{
    Runs over a `cir.offload.container`. Derives facts about the pointer
    parameters of a device kernel from its host launches and attaches them to
    the parameters as attributes.

    Each pointer argument of a launch is traced to the offload allocation call
    it comes from. Only CUDA's `cudaMalloc` is recognized today.

    Requires every launch to be visible. If a launch or the kernel body cannot
    be proven, the kernel gets no facts.

    Facts:

    * `llvm.noalias`: at every launch the pointer arguments come from different
      allocations, and the kernel reaches a buffer only through its parameter.
  }];
  let constructor = "mlir::createOffloadPointerFactsPass()";
  let dependentDialects = ["cir::CIRDialect"];
  let statistics = [
    Statistic<"numKernelsNoalias", "num-kernels-noalias",
              "Number of device kernels stamped with at least one llvm.noalias">,
    Statistic<"numParamsNoalias", "num-params-noalias",
              "Number of kernel pointer parameters that received llvm.noalias">,
    Statistic<"numKernelsSkipped", "num-kernels-skipped",
              "Number of kernels that received no launch-derived fact">,
  ];
}

#endif // CLANG_CIR_DIALECT_PASSES_TD
