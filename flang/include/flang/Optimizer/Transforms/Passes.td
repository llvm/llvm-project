//===-- Passes.td - Transforms pass definition file --------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains definitions for passes within the Optimizer/Transforms/
// directory.
//
//===----------------------------------------------------------------------===//

#ifndef FLANG_OPTIMIZER_TRANSFORMS_PASSES
#define FLANG_OPTIMIZER_TRANSFORMS_PASSES

include "mlir/Pass/PassBase.td"

class OptTransformPass<string passArg, string operation = "">
    : Pass<passArg, operation> {
  let cppNamespace = "::fir";
}

def AbstractResultOpt
  : OptTransformPass<"abstract-result"> {
  let summary = "Convert fir.array, fir.box and fir.rec function result to "
                "function argument";
  let description = [{
    This pass is required before code gen to the LLVM IR dialect,
    including the pre-cg rewrite pass.
  }];
  let dependentDialects = [
    "fir::FIROpsDialect", "mlir::func::FuncDialect"
  ];
  let options = [
    Option<"passResultAsBox", "abstract-result-as-box",
           "bool", /*default=*/"false",
           "Pass fir.array<T> result as fir.box<fir.array<T>> argument instead"
           " of fir.ref<fir.array<T>>.">
  ];
}

def AffineDialectPromotion : OptTransformPass<"promote-to-affine", "::mlir::func::FuncOp"> {
  let summary = "Promotes `fir.{do_loop,if}` to `affine.{for,if}`.";
  let description = [{
    Convert fir operations which satisfy affine constraints to the affine
    dialect.

    `fir.do_loop` will be converted to `affine.for` if the loops inside the body
    can be converted and the indices for memory loads and stores satisfy
    `affine.apply` criteria for symbols and dimensions.

    `fir.if` will be converted to `affine.if` where possible. `affine.if`'s
    condition uses an integer set (==, >=) and an analysis is done to determine
    the fir condition's parent operations to construct the integer set.

    `fir.load` (`fir.store`) will be converted to `affine.load` (`affine.store`)
    where possible. This conversion includes adding a dummy `fir.convert` cast
    to adapt values of type `!fir.ref<!fir.array>` to `memref`. This is done
    because the affine dialect presently only understands the `memref` type.
  }];
  let constructor = "::fir::createPromoteToAffinePass()";
  let dependentDialects = [
    "fir::FIROpsDialect", "mlir::func::FuncDialect",
    "mlir::affine::AffineDialect"
  ];
}

def AffineDialectDemotion : OptTransformPass<"demote-affine", "::mlir::func::FuncOp"> {
  let summary = "Converts `affine.{load,store}` back to fir operations";
  let description = [{
    Affine dialect's default lowering for loads and stores is different from
    fir as it uses the `memref` type. The `memref` type is not compatible with
    the Fortran runtime. Therefore, conversion of memory operations back to
    `fir.load` and `fir.store` with `!fir.ref<?>` types is required.
  }];
  let constructor = "::fir::createAffineDemotionPass()";
  let dependentDialects = [
    "fir::FIROpsDialect", "mlir::func::FuncDialect",
    "mlir::affine::AffineDialect"
  ];
}

def SelectOpsConversion : OptTransformPass<"fir-select-ops-conversion", "::mlir::func::FuncOp"> {
  let summary = "Lower fir.select / fir.select_case / fir.select_rank to cf.*";

  let description = [{
    Lowers FIR multi-way branch terminators to control-flow dialect ops
    (`cf.switch`, `cf.cond_br`, `cf.br`), keeping the same CFG shape (block
    count, branch directions, destination operand forwarding).

    `fir.select_type` is intentionally NOT handled here since it's already
    handled by `PolymorphicOpConversion`.
  }];

  let dependentDialects = ["mlir::arith::ArithDialect",
      "mlir::cf::ControlFlowDialect", "fir::FIROpsDialect"];
}

def FIRToSCFPass : OptTransformPass<"fir-to-scf"> {
  let summary = "Convert FIR structured control flow ops to SCF dialect.";
  let description = [{
    Convert FIR structured control flow ops to SCF dialect.
  }];
  let dependentDialects = [
    "fir::FIROpsDialect", "mlir::scf::SCFDialect"
  ];
  let options = [Option<"parallelUnordered", "parallel-unordered", "bool",
                        /*default=*/"false",
                        "Allow converting a fir.do_loop with the `unordered` "
                        "attribute to scf.parallel (experimental).">,
                 Option<"setNSW", "set-nsw", "bool",
                        /*default=*/"true",
                        "Add nsw flag to loop variable increments.">];
}

def AnnotateConstantOperands : OptTransformPass<"annotate-constant"> {
  let summary = "Annotate constant operands to all FIR operations";
  let description = [{
    The MLIR canonicalizer makes a distinction between constants based on how
    they are packaged in the IR. A constant value is wrapped in an Attr and that
    Attr can be attached to an Op. There is a distinguished Op, ConstantOp, that
    merely has one of these Attr attached.

    The MLIR canonicalizer treats constants referenced by an Op and constants
    referenced through a ConstantOp as having distinct semantics. This pass
    eliminates that distinction, so hashconsing of Ops, basic blocks, etc.
    behaves as one would expect.
  }];
  let constructor = "::fir::createAnnotateConstantOperandsPass()";
  let dependentDialects = [ "fir::FIROpsDialect" ];
}

def CharacterConversion : OptTransformPass<"character-conversion"> {
  let summary = "Convert CHARACTER entities with different KINDs";
  let description = [{
    Translates entities of one CHARACTER KIND to another.

    By default the translation is to naively zero-extend or truncate a code
    point to fit the destination size.
  }];
  let dependentDialects = [ "fir::FIROpsDialect" ];
  let options = [
    Option<"useRuntimeCalls", "use-runtime-calls",
           "std::string", /*default=*/"std::string{}",
           "Generate runtime calls to a named set of conversion routines. "
           "By default, the conversions may produce unexpected results.">
  ];
}

def CFGConversion : OptTransformPass<"cfg-conversion"> {
  let summary = "Convert FIR structured control flow ops to CFG ops.";
  let description = [{
    Transform the `fir.do_loop`, `fir.if`, `fir.iterate_while` and
    `fir.select_type` ops into plain old test and branch operations. Removing
    the high-level control structures can enable other optimizations.

    This pass is required before code gen to the LLVM IR dialect.
  }];
  let dependentDialects = [
    "fir::FIROpsDialect", "mlir::func::FuncDialect"
  ];
  let options = [
    Option<"forceLoopToExecuteOnce", "always-execute-loop-body", "bool",
           /*default=*/"false",
           "force the body of a loop to execute at least once">,
    Option<"setNSW", "set-nsw", "bool",
           /*default=*/"true",
           "set nsw on loop variable increment">
  ];
}

def ExternalNameConversion : OptTransformPass<"external-name-interop", "mlir::ModuleOp"> {
  let summary = "Convert name for external interoperability";
  let description = [{
    Demangle FIR internal name and mangle them for external interoperability.
  }];
  let options = [
    Option<"appendUnderscoreOpt", "append-underscore",
           "bool", /*default=*/"true",
           "Append trailing underscore to external names.">
  ];
}

def CompilerGeneratedNamesConversion : OptTransformPass<"compiler-generated-names",
    "mlir::ModuleOp"> {
  let summary = "Convert names of compiler generated globals";
  let description = [{
    Transforms names of compiler generated globals to avoid
    characters that might be unsupported by some target toolchains.
    All special symbols are replaced with a predefined 'X' character.
    This is only done for uniqued names that are not externally facing.
    The uniqued names always use '_Q' prefix, and the user entity names
    are always lower cased, so using 'X' instead of the special symbols
    will guarantee that the converted name will not conflict with the user
    space. This pass does not affect the externally facing names,
    because the expectation is that the compiler will not generate
    externally facing names on its own, and these names cannot use
    special symbols.
  }];
}

def MemRefDataFlowOpt : OptTransformPass<"fir-memref-dataflow-opt", "::mlir::func::FuncOp"> {
  let summary =
    "Perform store/load forwarding and potentially removing dead stores.";
  let description = [{
    This pass performs store to load forwarding to eliminate memory accesses and
    potentially the entire allocation if all the accesses are forwarded.
  }];
  let constructor = "::fir::createMemDataFlowOptPass()";
  let dependentDialects = [
    "fir::FIROpsDialect", "mlir::func::FuncDialect"
  ];
}

def FIRToMemRef : OptTransformPass<"fir-to-memref", "::mlir::func::FuncOp"> {
  let summary = "Convert FIR memory operations to MemRef dialect";
  let description = [{
    Lower FIR memory operations (`fir.alloca`, `fir.load`, `fir.store`, 'fir.array_coor', and etc.) to MLIR's MemRef core dialect.
  }];
  let dependentDialects = ["fir::FIROpsDialect", "mlir::arith::ArithDialect",
                           "mlir::memref::MemRefDialect"];
  let options = [
    Option<"preserveLogicalOps", "preserve-logical-ops", "bool",
           /*default=*/"false",
           "Leave fir.logical_and, fir.logical_or, fir.eqv and fir.neqv on "
           "!fir.logical operands in the logical type instead of rebuilding "
           "them with the integer type that FIRToMemRef uses for logical "
           "memory accesses">
  ];
}

// This needs to be a "mlir::ModuleOp" pass, because we are creating debug for
// the module in this pass.
def AddDebugInfo : OptTransformPass<"add-debug-info", "mlir::ModuleOp"> {
  let summary = "Add the debug info";
  let description = [{
    Emit debug info that can be understood by llvm.
  }];
  let constructor = "::fir::createAddDebugInfoPass()";
  let dependentDialects = [
    "fir::FIROpsDialect", "mlir::func::FuncDialect", "mlir::LLVM::LLVMDialect",
    "mlir::DLTIDialect"
  ];
  let options = [
    Option<"debugLevel", "debug-level",
           "mlir::LLVM::DIEmissionKind",
           /*default=*/"mlir::LLVM::DIEmissionKind::Full",
           "debug level",
           [{::llvm::cl::values(
            clEnumValN(mlir::LLVM::DIEmissionKind::Full, "Full", "Emit full debug info"),
            clEnumValN(mlir::LLVM::DIEmissionKind::LineTablesOnly, "LineTablesOnly", "Emit line tables only"),
            clEnumValN(mlir::LLVM::DIEmissionKind::DebugDirectivesOnly, "DebugDirectivesOnly", "Emit line info directives only"),
            clEnumValN(mlir::LLVM::DIEmissionKind::None, "None", "Emit no debug information")
          )}]
           >,
    Option<"isOptimized", "is-optimized",
           "bool", /*default=*/"false",
           "is optimized.">,
    Option<"debugInfoForProfiling", "debug-info-for-profiling", "bool",
           /*default=*/"false",
            "Emit extra debug info to make sample profile more accurate">,
    Option<"inputFilename", "file-name",
           "std::string",
           /*default=*/"std::string{}",
           "name of the input source file">,
    Option<"dwarfVersion", "dwarf-version",
           "int32_t",
           /*default=*/"0",
           "dwarf version">,
    Option<"splitDwarfFile", "split-dwarf-file",
           "std::string", /*default=*/"std::string{}",
           "Name of the split dwarf file">,
    Option<"dwarfDebugFlags", "dwarf-debug-flags",
           "std::string", /*default=*/"std::string{}",
           "Command-line flags to append to DWARF producer">,
    Option<"nameTableKind", "name-table-kind",
           "mlir::LLVM::DINameTableKind",
           /*default=*/"mlir::LLVM::DINameTableKind::None",
           "name table to emit",
           [{::llvm::cl::values(
            clEnumValN(mlir::LLVM::DINameTableKind::Default, "Default", "Emit the default name table"),
            clEnumValN(mlir::LLVM::DINameTableKind::GNU, "GNU", "Emit GNU pubnames"),
            clEnumValN(mlir::LLVM::DINameTableKind::None, "None", "Emit no name table"),
            clEnumValN(mlir::LLVM::DINameTableKind::Apple, "Apple", "Emit Apple accelerator tables")
          )}]
           >,
    Option<"emitFakeUseForDebugVars", "emit-fake-use-for-debug-vars",
           "bool", /*default=*/"false",
           "Emit fake use for debug variables to extend their lifetime">,
    Option<"boundsInStackSlots", "bounds-in-stack-slots",
           "bool", /*default=*/"false",
           "Keep the bounds and length parameters of a variable in stack "
           "slots, so that they can be described wherever the variable is "
           "visible">
  ];
}

// This needs to be a "mlir::ModuleOp" pass, because it inserts simplified
// functions into the module, which is invalid if a finer grain mlir::Operation
// is used as the pass specification says to not touch things outside hte scope
// of the operation being processed.
def SimplifyIntrinsics : OptTransformPass<"simplify-intrinsics", "mlir::ModuleOp"> {
  let summary = "Intrinsics simplification";
  let description = [{
    Qualifying intrinsics calls are replaced with calls to a specialized and
    simplified function. The simplified function is added to the current module.
    This function can be inlined by a general purpose inlining pass.
  }];

  let options = [
    Option<"enableExperimental", "enable-experimental", "bool",
           /*default=*/"false",
           "Enable experimental code that may not always work correctly">,
    Option<"compensatedSum", "compensated-sum", "bool",
           /*default=*/"false",
           "Preserve runtime calls that use compensated summation for "
           "floating-point SUM">
  ];
}

def CudaHeapAllocPromotion
    : OptTransformPass<"cuda-heap-alloc-promotion", "mlir::func::FuncOp"> {
  let summary = "Allocate dynamically sized automatic variables in CUDA "
                "unified or managed memory.";
  let description = [{
    Under -gpu=mem:unified|managed, which sets fir.cuda_heap_alloc on the
    module, rewrite the dynamically sized fir.alloca of the user variables into
    fir.allocmem/fir.freemem pairs marked with that mode, so that codegen calls
    the matching allocator entry points instead of libc malloc and free. The
    host pointer of such a variable has to be device accessible, so this is a
    correctness requirement of those modes rather than a placement heuristic:
    the pass runs on its own instead of being part of whichever array
    allocation pass the pipeline happens to select. The pairs it creates are
    marked fir.must_be_heap, which keeps those passes from moving them back to
    the stack. Without the module attribute the pass does nothing.

    Under mem:unified every host address is device accessible, including the
    stack, so there the promotion is a placement choice that -fstack-arrays
    opts out of. Under mem:managed only what the managed allocator hands out
    is, so the promotion always happens.
  }];
  let dependentDialects = ["fir::FIROpsDialect"];
  let options = [
    Option<"stackArrays", "stack-arrays", "bool", /*default=*/"false",
           "Keep the automatic arrays of mem:unified on the stack, as "
           "requested by -fstack-arrays.">
  ];
}

def MemoryAllocationOpt : OptTransformPass<"memory-allocation-opt", "mlir::func::FuncOp"> {
  let summary = "Convert stack to heap allocations and vice versa.";
  let description = [{
    Convert stack allocations to heap allocations and vice versa based on
    estimated size, lifetime, usage patterns, the call tree, etc.
  }];
  let dependentDialects = [ "fir::FIROpsDialect" ];
  let options = [
    Option<"dynamicArrayOnHeap", "dynamic-array-on-heap",
           "bool", /*default=*/"false",
           "Allocate all arrays with runtime determined size on heap.">,
    Option<"maxStackArraySize", "maximum-array-alloc-size",
           "std::size_t", /*default=*/"~static_cast<std::size_t>(0)",
           "Set maximum number of elements of an array allocated on the stack.">
  ];
}

def AllocationPlacement : OptTransformPass<"allocation-placement", "mlir::func::FuncOp"> {
  let summary = "Place array allocations on the stack or the heap by policy.";
  let description = [{
    Unified array allocation placement. Converts fir.alloca to fir.allocmem and
    fir.allocmem to fir.alloca based on tunable byte-size thresholds, a
    per-function stack budget, and whether the allocation is a user variable or
    a compiler temporary. Heap-to-stack conversions are only performed where the
    allocation is provably freed on all paths through the function.

    The policy normally comes from the fir.allocation_policy module attribute.
    These options override it field by field, and only when set explicitly.

    In legacy mode, the size-based policy is not used and the pass instead
    behaves like the stack-arrays pass under -fstack-arrays, and like the
    memory-allocation-opt pass otherwise: heap allocations are left alone and
    only allocations with a runtime size are moved to the heap, when
    dynamic-array-on-heap is set.
  }];
  let dependentDialects = [
    "fir::FIROpsDialect", "mlir::DLTIDialect", "mlir::LLVM::LLVMDialect",
    "mlir::arith::ArithDialect"
  ];
  let options = [
    Option<"stackArrays", "stack-arrays", "bool",
           /*default=*/"fir::AllocationPolicy::stackArraysDefault",
           "Place all array allocations on the stack (-fstack-arrays); "
           "otherwise use the size-based placement policy, or behave like "
           "the memory-allocation-opt pass in legacy mode.">,
    Option<"smallArrayThresholdBytes", "small-array-threshold", "uint64_t",
           /*default=*/"fir::AllocationPolicy::smallArrayThresholdBytesDefault",
           "Constant-size arrays up to this many bytes are considered small.">,
    Option<"totalStackLimitBytes", "total-stack-limit", "uint64_t",
           /*default=*/"fir::AllocationPolicy::totalStackLimitBytesDefault",
           "Per-function budget (bytes) for small arrays placed on the stack.">,
    Option<"legacy", "legacy", "bool", /*default=*/"false",
           "Emulate the stack-arrays and memory-allocation-opt passes instead "
           "of using the size-based placement policy.">,
    Option<"dynamicArrayOnHeap", "dynamic-array-on-heap", "bool",
           /*default=*/"false",
           "In legacy mode without stack-arrays, move all allocations with a "
           "runtime size to the heap (-fdynamic-heap-array). Ignored "
           "otherwise.">
  ];
}

// This needs to be a "mlir::ModuleOp" pass, because it inserts global constants
def ConstantArgumentGlobalisationOpt : OptTransformPass<"constant-argument-globalisation-opt", "mlir::ModuleOp"> {
  let summary = "Convert constant function arguments to global constants.";
  let description = [{
    Convert scalar literals of function arguments to global constants.
  }];
  let dependentDialects = [ "fir::FIROpsDialect" ];
}

def StackArrays : OptTransformPass<"stack-arrays", "mlir::func::FuncOp"> {
  let summary = "Move local array allocations from heap memory into stack memory";
  let description = [{
    Convert heap allocations for arrays, even those of unknown size, into stack
    allocations.
  }];
  let dependentDialects = [
    "fir::FIROpsDialect", "mlir::DLTIDialect", "mlir::LLVM::LLVMDialect"
  ];
}

def StackReclaim : OptTransformPass<"stack-reclaim"> {
  let summary = "Insert stacksave/stackrestore in region with allocas";
  let description = [{
    Insert stacksave/stackrestore in loop region to reclaim alloca done in its
    scope.
  }];
  let dependentDialects = [ "mlir::LLVM::LLVMDialect" ];
}

def AttachDeclareScope
    : OptTransformPass<"fir-attach-declare-scope", "::mlir::func::FuncOp"> {
  let summary = "Attach the owning procedure scope to [hl]fir.declare";
  let description = [{
    Set the scope operand of the [hl]fir.declare operations that do not have
    the dummy_scope operand (i.e. that do not declare a dummy argument) to the
    fir.dummy_scope operation of the enclosing function. This makes the
    ownership of these declarations by the runtime instance of the procedure
    explicit, so that it is preserved when the function is inlined into another
    one. A declaration without an explicit scope has an unknown owner, and the
    optimizer treats it conservatively once the function has several
    fir.dummy_scope operations (e.g. no TBAA tag is attached).

    The pass only handles functions with a single fir.dummy_scope operation,
    and must run before any inlining: it is added by the FIR inliner callback,
    right before the inliner. It skips the declarations nested in
    operations that may be outlined (e.g. OpenMP, OpenACC, CUDA Fortran regions
    and DO CONCURRENT), which therefore keep an unknown owner.
  }];
}

def AddAliasTags : OptTransformPass<"fir-add-alias-tags", "mlir::ModuleOp"> {
  let summary = "Add tbaa tags to operations that implement FirAliasAnalysisOpInterface";
  let description = [{
    TBAA (type based alias analysis) is one method to pass pointer alias information
    from language frontends to LLVM. This pass uses fir::AliasAnalysis to add this
    information to fir.load and fir.store operations.
    Additional tags are added during codegen. See fir::TBAABuilder.
    This needs to be a separate pass so that it happens before structured control
    flow operations are lowered to branches and basic blocks (this makes tracing
    the source of values much eaiser). The other TBAA tags need to be applied to
    box loads and stores which are implicit in FIR and so cannot be annotated
    until codegen.
    TODO: this is currently a pass on mlir::ModuleOp to avoid parallelism. In
    theory, each operation could be considered in prallel, so long as there
    aren't races adding new tags to the mlir context.
  }];
  // The pass inserts TBAA attributes from LLVM dialect.
  let dependentDialects = ["mlir::LLVM::LLVMDialect"];
}

def O0CanonicalizerPass : OptTransformPass<"fir-o0-canonicalize"> {
  let summary = "Simplify operations while preserving statement-entry branches";
  let description = [{
    Clean up IR after CFG lowering at O0, using canonicalization patterns from
    all loaded dialects except ControlFlow. CF canonicalizations can bypass
    loop-entry branches carrying an array assignment's source location and
    move its PHI initializations into preceding statements, losing the
    assignment's breakpoint location outside the loop.

    Both dialect-wide and operation-level CF pattern registrations are omitted.
    Folding and dead operation elimination remain enabled; region simplification
    is disabled. This pass does not promise to preserve arbitrary CFG structure
    against transformations registered by other dialects.
  }];
}

def SimplifyRegionLite : OptTransformPass<"simplify-region-lite"> {
  let summary = "Region simplification";
  let description = [{
    Run region DCE and erase unreachable blocks in regions.
  }];
}

def AlgebraicSimplification : OptTransformPass<"flang-algebraic-simplification"> {
  let summary = "";
  let description = [{
    Run algebraic simplifications for Math/Complex/etc. dialect operations.
    This is a flang specific pass, because we may want to "tune"
    the rewrite patterns specifically for Fortran (e.g. increase
    the limit for constant exponent value that defines the cases
    when pow(x, constant) is transformed into a set of multiplications, etc.).

    A complex power with a negative constant exponent is not simplified.
    The simplification would turn it into an inline complex division, whose
    intermediate results can overflow although the power is representable.
  }];
  let dependentDialects = [ "mlir::math::MathDialect" ];
  let constructor = "::fir::createAlgebraicSimplificationPass()";
  let options = [
    Option<"keepNegativeComplexPowi", "keep-negative-complex-powi", "bool",
           /*default=*/"true",
           "Do not simplify a complex power with a negative constant "
           "exponent.">
  ];
}

def PolymorphicOpConversion : OptTransformPass<"fir-polymorphic-op", "mlir::ModuleOp"> {
  let summary =
    "Simplify operations on polymorphic types";
  let description = [{
    This pass breaks up the lowering of operations on polymorphic types by
    introducing an intermediate FIR level that simplifies code generation.
  }];
  let dependentDialects = [
    "fir::FIROpsDialect", "mlir::func::FuncDialect"
  ];
}

def LoopVersioning : OptTransformPass<"loop-versioning", "mlir::func::FuncOp"> {
  let summary = "Loop Versioning";
  let description = [{
    Loop Versioning pass adds a check and two variants of a loop when the input
    array is an assumed shape array, to optimize for the (often common) case where
    an array has element sized stride. The element sizes stride allows some
    loops to be vectorized as well as other loop optimizations. Accesses through
    a local POINTER associated with such an array are handled the same way. A
    loop that is versioned anyway also checks the local POINTER arrays that it
    accesses if their pointer assignment is not visible.
  }];
  let dependentDialects = [ "fir::FIROpsDialect", "mlir::DLTIDialect" ];
  let options = [
    Option<"enableSlices", "enable-slices", "bool",
           /*default=*/"true",
           "Enable versioning for supported static-unit array slices; disabling "
           "this option leaves other loop versioning active">
  ];
}

def LoopTripCountVersioning
    : OptTransformPass<"loop-tripcount-versioning", "mlir::func::FuncOp"> {
  let summary = "Version innermost loops on a likely constant trip count";
  let description = [{
    Adds a runtime check and two variants of an innermost loop whose trip count
    is likely to equal a compile-time constant, so that one variant has a
    constant trip count that LLVM can fully unroll, or at least vectorize
    without a minimum-iteration check and remainder loop. Both variants are the
    original loop with only the bound changed, so the transformation is legal
    wherever the runtime check is uniform across the threads executing the
    loop. Device code is excluded: on a GPU the check could differ between
    threads and send them to different copies of a convergent operation such
    as a barrier.

    The heuristics decide only where it is worthwhile. The first heuristic
    takes the constant from the declared extent of an explicit-shape array
    whose leading dimension the loop indexes: for `a(1:n, :)` on `a(4, :)` the
    innermost loop runs `1..n`, and versioning on `n == 4` gives the fast
    variant a trip count of 4. Further heuristics may be added in the future.

    Candidates are limited by the declared extent (`max-section-extent`) and
    by the size of the fully unrolled fast variant, extent times FIR operations
    in the loop body (`max-unrolled-ops`). The latter is a heuristic proxy for
    LLVM's full-unroll decision, which is made on target-costed instructions
    after lowering. The default of 300 is a proxy for LLVM's -O3 threshold on
    the scalar unroll path; where the vectorizer takes the loop first, LLVM
    collapses larger products as well, so the default is conservative on
    wide-vector targets.
  }];
  let dependentDialects = [ "fir::FIROpsDialect", "mlir::arith::ArithDialect" ];
  let options = [
    Option<"maxSectionExtent", "max-section-extent", "unsigned",
           /*default=*/"32",
           "Do not version on declared extents larger than this; 0 disables">,
    Option<"maxUnrolledOps", "max-unrolled-ops", "unsigned",
           /*default=*/"300",
           "Do not version if the declared extent times the number of FIR "
           "operations in the loop body exceeds this; 0 removes the limit">
  ];
}

def LoopIdiomRecognize : OptTransformPass<"flang-loop-idiom", "mlir::func::FuncOp"> {
  let summary = "Recognize and optimize specific loop idioms in FIR";
  let description = [{
    Eliminate redundant min/max value tracking in masked location-search loops
    where the mask is an equality test against a loop-invariant value.
  }];
  let dependentDialects = [
    "fir::FIROpsDialect",
    "mlir::arith::ArithDialect",
    "hlfir::hlfirDialect"
  ];
}

def VScaleAttr : OptTransformPass<"vscale-attr", "mlir::func::FuncOp"> {
  let summary = "Add vscale_range attribute to functions";
  let description = [{
     Set an attribute for the vscale range on functions, to allow scalable
     vector operations to be used on processors with variable vector length.
  }];
  let dependentDialects = ["mlir::LLVM::LLVMDialect"];
  let options = [Option<"vscaleMin", "vscale-min", "unsigned", /*default=*/"1",
                        "vector scale minimum value. Defaults to \"1\"">,
                 Option<"vscaleMax", "vscale-max", "unsigned", /*default=*/"0",
                        "vector scale maximum value. Defaults to \"0\"">,
  ];
}

def FunctionAttr : OptTransformPass<"function-attr", "mlir::func::FuncOp"> {
  let summary = "Pass that adds function attributes expected at LLVM IR level";
  let description = [{ This feature introduces a general attribute aimed at
     customizing function characteristics. 
     Options include:
     Add "frame-pointer" attribute to functions: Set an attribute for the frame 
     pointer on functions, to avoid saving the frame pointer in a register in 
     functions where it is unnecessary. This eliminates the need for
     instructions to save, establish, and restore frame pointers, while also
     freeing up an additional register in numerous functions. However, this
     approach can make debugging unfeasible on certain machines.
  }];
  let options =
      [Option<"framePointerKind", "frame-pointer",
              "mlir::LLVM::framePointerKind::FramePointerKind",
              /*default=*/"mlir::LLVM::framePointerKind::FramePointerKind{}",
              "frame pointer", [{::llvm::cl::values(
            clEnumValN(mlir::LLVM::framePointerKind::FramePointerKind::None, "None", ""),
            clEnumValN(mlir::LLVM::framePointerKind::FramePointerKind::NonLeaf, "NonLeaf", ""),
            clEnumValN(mlir::LLVM::framePointerKind::FramePointerKind::All, "All", ""),
            clEnumValN(mlir::LLVM::framePointerKind::FramePointerKind::Reserved, "Reserved", ""),
            clEnumValN(mlir::LLVM::framePointerKind::FramePointerKind::NonLeafNoReserve, "NonLeafNoReserve", "")
          )}]>,
       Option<"instrumentFunctionEntry", "instrument-function-entry",
              "std::string", /*default=*/"",
              "Sets the name of the profiling function called during function "
              "entry">,
       Option<"instrumentFunctionExit", "instrument-function-exit",
              "std::string", /*default=*/"",
              "Sets the name of the profiling function called during function "
              "exit">,
       Option<"noInfsFPMath", "no-infs-fp-math", "bool", /*default=*/"false",
              "Set the ninf flag on instructions in the module.">,
       Option<"noNaNsFPMath", "no-nans-fp-math", "bool", /*default=*/"false",
              "Set the nnan flag on instructions in the module.">,
       Option<"approxFuncFPMath", "approx-func-fp-math", "bool",
              /*default=*/"false",
              "Set the afn flag on instructions in the module.">,
       Option<"noSignedZerosFPMath", "no-signed-zeros-fp-math", "bool",
              /*default=*/"false",
              "Set the no-signed-zeros-fp-math attribute on functions in the "
              "module.">,
       Option<"unsafeFPMath", "unsafe-fp-math", "bool", /*default=*/"false",
              "Set all fast-math flags on instructions in the module.">,
       Option<"reciprocals", "mrecip", "std::string", /*default=*/"",
              "Set the reciprocal-estimates attribute on functions in the "
              "module.">,
       Option<"preferVectorWidth", "prefer-vector-width", "std::string",
              /*default=*/"",
              "Set the prefer-vector-width attribute on functions in the "
              "module.">,
       Option<"UseSampleProfile", "use-sample-profile", "bool",
              /*default=*/"false",
              "Set the use-sample-profile attribute on functions in the "
              "module.">,
       Option<"disableTailCalls", "disable-tail-calls", "bool",
              /*default=*/"false",
              "Set the disable-tail-calls attribute on functions to prevent "
              "tail call optimization.">,
       Option<"UniqueInternalLinkageNames", "unique-internal-linkage-names",
              "bool", /*default=*/"false",
              "Set the sample-profile-suffix-elision-policy attribute on "
              "internal linkage functions in the module.">,
       Option<"tuneCPU", "tune-cpu", "std::string", /*default=*/"",
              "Set the tune-cpu attribute on functions in the module.">,
       Option<"setNoCapture", "set-nocapture", "bool", /*default=*/"false",
              "Set LLVM captures attribute on function arguments, "
              "if possible">,
       Option<"setNoAlias", "set-noalias", "bool", /*default=*/"false",
              "Set LLVM noalias attribute on function arguments, "
              "if possible">,
       Option<"setReadOnly", "set-readonly", "bool", /*default=*/"false",
              "Set LLVM readonly attribute on INTENT(IN) by-reference "
              "function arguments, if possible">,
       Option<"uwtableKind", "uwtable-kind", "mlir::LLVM::uwtable::UWTableKind",
              /*default=*/"mlir::LLVM::uwtable::UWTableKind::None",
              "Set the uwtable attribute on function definitions",
              [{::llvm::cl::values(
            clEnumValN(mlir::LLVM::uwtable::UWTableKind::None, "None", ""),
            clEnumValN(mlir::LLVM::uwtable::UWTableKind::Sync, "Sync", ""),
            clEnumValN(mlir::LLVM::uwtable::UWTableKind::Async, "Async", "")
          )}]>,
  ];
  let dependentDialects = ["mlir::LLVM::LLVMDialect"];
}

def AssumedRankOpConversion : OptTransformPass<"fir-assumed-rank-op", "mlir::ModuleOp"> {
  let summary =
    "Simplify operations on assumed-rank types";
  let description = [{
    This pass breaks up the lowering of operations on assumed-rank types by 
    introducing an intermediate FIR level that simplifies code generation. 
  }];
  let dependentDialects = [
    "fir::FIROpsDialect", "mlir::func::FuncDialect"
  ];
}

def CUFAllocDelay : OptTransformPass<"cuf-alloc-delay", "::mlir::func::FuncOp"> {
  let summary = "Delay cuf.alloc of descriptor types to just before first use";
  let description = [{
    Moves cuf.alloc operations for allocatable/pointer descriptors (box types)
    from function entry to just before their first use, but never into a block
    on a CFG cycle, where the alloc would run on every trip. This defers
    cudaMallocManaged calls so that users can call cudaSetDevice before any
    CUDA context is created.
  }];
  let dependentDialects = ["fir::FIROpsDialect", "cuf::CUFDialect"];
}

def CUFAllocationConversion : OptTransformPass<"cuf-allocation-convert", "mlir::ModuleOp"> {
  let summary = "Convert allocation related CUF operations to runtime calls";
  let dependentDialects = ["fir::FIROpsDialect"];
  let options = [
    Option<"descriptorAllocFunction", "descriptor-alloc-function",
           "std::string", /*default=*/"",
           "Name of the function to call to allocate CUDA Fortran descriptors. "
           "Must have the same signature as CUFAllocDescriptor. "
           "Defaults to CUFAllocDescriptor.">,
    Option<"descriptorFreeFunction", "descriptor-free-function",
           "std::string", /*default=*/"",
           "Name of the function to call to free CUDA Fortran descriptors. "
           "Must have the same signature as CUFFreeDescriptor and, like it, "
           "keep a descriptor freed during a stream capture until the "
           "captured graphs are destroyed. Defaults to CUFFreeDescriptor.">
  ];
}

def CUFOpConversion : OptTransformPass<"cuf-convert", "mlir::ModuleOp"> {
  let summary = "Convert some CUF operations to runtime calls";
  let dependentDialects = ["fir::FIROpsDialect", "hlfir::hlfirDialect",
                           "mlir::arith::ArithDialect", "mlir::gpu::GPUDialect",
                           "mlir::DLTIDialect"];
  let options = [Option<
      "deferAccRoutineDataTransfers", "defer-acc-routine-data-transfers",
      "bool", /*default=*/"false",
      "Do not convert cuf.data_transfer or cuf.on_device operations in the "
      "host copy of an OpenACC routine. The routine is later specialized for "
      "host and device, after which each copy can be handled according to its "
      "execution context.">];
}

def CUFOpConversionLate : OptTransformPass<"cuf-convert-late", "mlir::ModuleOp"> {
  let summary = "Convert CUF operations to runtime calls late in the pipeline";
  let dependentDialects = [
    "fir::FIROpsDialect", "mlir::arith::ArithDialect", "mlir::gpu::GPUDialect"
  ];
}

def CUFDeviceGlobal :
    OptTransformPass<"cuf-device-global", "mlir::ModuleOp"> {
  let summary = "Flag globals used in device function with data attribute";
  let dependentDialects = [
    "cuf::CUFDialect", "mlir::gpu::GPUDialect", "mlir::NVVM::NVVMDialect"
  ];
  let options = [
    Option<"skipDeadDeclares", "skip-dead-declares", "bool",
           /*default=*/"true",
           "Skip globals whose only use is a dead fir.declare">,
    Option<"cudaUnified", "cuda-unified", "bool", /*default=*/"false",
           "Treat host module globals as unified memory (-gpu=mem:unified): "
           "clone them into the GPU module as external declarations so PTX "
           "emits `.extern .global ...`. The CUDA runtime maps the device "
           "extern to the host pointer via __cudaRegisterHostVar.">
  ];
}

def CUFSharedTypeInfo : OptTransformPass<"cuf-shared-type-info", "mlir::ModuleOp"> {
  let summary = "Share host runtime type information with device code";
  let description = [{
    Under -gpu=mem:managed, a descriptor in managed memory can be written by
    device code and read by host code, so the type descriptor address it holds
    must be valid on both sides.

    This pass makes the host runtime type information writable and places it
    in the `__nv_type_info` section, which CUFAddConstructor registers with the
    CUDA runtime so device code can read it through its host address. Each
    type descriptor present in the GPU module gets a managed pointer, which
    the CUDA Fortran constructor sets to the host address of the type
    descriptor. The GPU module attribute `cuf.shared_type_descs` maps type
    descriptor names to these pointers, and code generation loads the type
    descriptor address from them in device code. The `acc.declare` attribute
    is dropped so OpenACC does not copy the type information to the device.

    Each translation unit defining such type information also ends the
    section with a page-aligned global, so that the registered pages hold
    nothing but type information.

    Device code then sees the host binding tables, so type-bound procedures
    cannot be called from device code.
  }];
  let dependentDialects = ["mlir::gpu::GPUDialect", "cuf::CUFDialect",
                           "mlir::LLVM::LLVMDialect"];
}

def CUFAddConstructor : OptTransformPass<"cuf-add-constructor", "mlir::ModuleOp"> {
  let summary = "Add constructor to register CUDA Fortran allocators";
  let dependentDialects = [
    "cuf::CUFDialect", "mlir::func::FuncDialect", "mlir::DLTIDialect",
    "mlir::LLVM::LLVMDialect"
  ];
  let options = [
    Option<"allocatorRegistrationFunction",
           "allocator-registration-function", "std::string", /*default=*/"",
           "Name of the function to call to register CUDA Fortran allocators. "
           "Defaults to CUFRegisterAllocator.">,
    Option<"cudaUnified", "cuda-unified", "bool", /*default=*/"false",
           "Treat host module globals as unified memory (-gpu=mem:unified): "
           "register every plain host module global that is mirrored in the "
           "GPU module via cuf.register_variable_static, so the CUDA driver "
           "maps the device-side symbol to the host pointer at module-load "
           "time and HMM/ATS handles migration.">,
    Option<"cudaManagedTypeInfo", "cuda-managed-type-info", "bool",
           /*default=*/"false",
           "Register the runtime type information shared with device code "
           "under -gpu=mem:managed (see cuf-shared-type-info): register the "
           "pages of its section with the CUDA runtime.">,
    Option<"priority", "priority", "int32_t", /*default=*/"0",
           "Priority for the CUDA Fortran global constructor in "
           "llvm.mlir.global_ctors.">,
    Option<"emitCudaCompiled", "emit-cuda-compiled", "bool",
           /*default=*/"false",
           "Declare an undefined cuda_compiled symbol so linking without the "
           "CUDA Fortran runtime fails with a clear diagnostic.">,
    ListOption<"extraConstructors", "extra-constructors",
               "std::string",
               "Extra functions to declare and call from the CUDA Fortran "
               "constructor.">,
   ListOption<"entryOnlyConstructors", "entry-only-constructors",
               "std::string",
               "Extra functions to declare and call from the CUDA Fortran "
               "constructor only if the entry function is present.">

  ];
}

def CUFGPUToLLVMConversion : OptTransformPass<"cuf-gpu-convert-to-llvm", "mlir::ModuleOp"> {
  let summary = "Convert some GPU operations lowered from CUF to runtime calls";
  let dependentDialects = [
    "mlir::LLVM::LLVMDialect", "mlir::DLTIDialect"
  ];
}

def CUFComputeSharedMemoryOffsetsAndSize
    : OptTransformPass<"cuf-compute-shared-memory", "mlir::ModuleOp"> {
  let summary = "Create the shared memory global variable and set offsets";

  let description = [{
    Compute the size and alignment of the shared memory global and materialize
    it. Compute the offset of each cuf.shared_memory operation according to
    the global and set it.
  }];

  let dependentDialects = [
    "cuf::CUFDialect", "fir::FIROpsDialect", "mlir::gpu::GPUDialect",
    "mlir::DLTIDialect"
  ];
}

def CUFDuplicateDeviceFunc
    : OptTransformPass<"cuf-duplicate-device-func", "::mlir::ModuleOp"> {
  let summary = "Give host_device procedures a device copy before optimization";
  let description = [{
    Creates the device copy of every attributes(host,device) procedure, and of
    every procedure without a device attribute that device code calls, as a
    func.func in the host module. The copy carries the device proc attribute,
    the device allocation policy and a cuf.device_copy_of marker naming the
    original, and device code is redirected to it while host code keeps the
    original. Running before the FIR optimizer lets each copy be optimized for
    its own target; cuf-transform-device-func later moves the copies into the
    GPU module under their original name.
  }];
  let dependentDialects = ["cuf::CUFDialect", "fir::FIROpsDialect"];
}

def CUFDeviceFuncTransform
    : OptTransformPass<"cuf-transform-device-func", "::mlir::ModuleOp"> {
  let summary = "Transform device function to GPU func";
  let dependentDialects = ["mlir::gpu::GPUDialect",
                           "mlir::cf::ControlFlowDialect",
                           "mlir::NVVM::NVVMDialect"];
  let options =
      [Option<"computeCap", "compute-capability", "int",
              /*default=*/"0", "CUDA compute capability version">,
       Option<"checkioOutputDescriptor", "check-io-output-descriptor", "bool",
              /*default=*/"false",
              "Report an error if device code contains a call to "
              "descriptor I/O">];
}

def CUFLaunchAttachAttr : OptTransformPass<"cuf-launch-attach-attr", ""> {
  let summary = "Attach CUDA attribute to CUF kernel generated launch";
  let description = [{
    CUF kernel is generated via gpu.launch and then outlined. The resulting
    launch operation needs to hava a CUDA attribute attached so it will
    be distinguishable from other launch.
  }];
  let dependentDialects = ["cuf::CUFDialect"];
}

def CUFPredefinedVarToGPU
    : OptTransformPass<"cuf-predefined-var-to-gpu", "::mlir::func::FuncOp"> {
  let summary = "Transform predefined variables to GPU operations";
  let description = [{
    Change the predefined variables injected in the device function to their
    corresponding NVVM dialect operations.
  }];
  let dependentDialects = ["mlir::NVVM::NVVMDialect"];
}

def SetRuntimeCallAttributes
    : OptTransformPass<"set-runtime-call-attrs", "mlir::func::FuncOp"> {
  let summary = "Set Fortran runtime fir.call attributes targeting LLVM IR";
  let description = [{
    This pass sets different attributes for Fortran runtime calls
    that enable more optimizations in LLVM backend.
    For the time being, the meaning of these attributes is not
    strictly defined for HLFIR/FIR.
  }];
  let dependentDialects = ["fir::FIROpsDialect", "mlir::LLVM::LLVMDialect"];
}

def GenRuntimeCallsForTest
    : OptTransformPass<"gen-runtime-calls-for-test", "mlir::ModuleOp"> {
  let summary =
      "Print FIR containing declarations/calls of Fortran runtime functions";
  let description = [{
    This pass is only for developers to be able to print FIR
    that declares and calls Fortran runtime functions.
    It helps producing/updating tests for passes that modify
    the func/call operations based on some knowledge of
    Fortran runtime.
  }];
  let options =
      [Option<"doGenerateCalls", "do-generate-calls", "bool",
              /*default=*/"false",
              "Generate thin wrapper functions that call Fortran runtime "
              "functions. If it is set to false, then only the declarations "
              "are generated.">,
  ];
  let dependentDialects = ["fir::FIROpsDialect", "mlir::func::FuncDialect"];
}

def SimplifyFIROperations : OptTransformPass<"simplify-fir-operations", "mlir::ModuleOp"> {
  let summary = "Simplifies complex FIR operations";
  let description = [{
    Expands complex FIR operations into their equivalent using
    FIR, SCF and other usual dialects. It may also generate calls
    to Fortran runtime.
  }];

  let options = [Option<
      "preferInlineImplementation", "prefer-inline-implementation", "bool",
      /*default=*/"false",
      "Prefer expanding without using Fortran runtime calls.">];
}

def ConvertComplexPow : OptTransformPass<"convert-complex-pow", "mlir::ModuleOp"> {
  let summary = "Convert complex.pow operations to library calls";
  let description = [{
    Replace `complex.pow` operations with calls to the appropriate
    Fortran runtime or libm functions.
  }];
  let dependentDialects = ["fir::FIROpsDialect", "mlir::func::FuncDialect",
                           "mlir::complex::ComplexDialect",
                           "mlir::arith::ArithDialect"];
}

def OptimizeArrayRepacking
    : OptTransformPass<"optimize-array-repacking", "mlir::func::FuncOp"> {
  let summary = "Optimizes redundant array repacking operations";
  let description = [{
    If the source of fir.pack_array is known to be contiguous,
    then this pass erases such operations. The corresponding
    fir.unpack_array operations are also removed.
  }];
}

def SimplifyContiguousArrayCoor
    : OptTransformPass<"simplify-contiguous-array-coor", "mlir::func::FuncOp"> {
  let summary = "Simplifies element addressing of contiguous arrays in boxes";
  let description = [{
    Rewrites fir.array_coor operations on boxes that describe contiguous
    arrays into fir.array_coor operations on the base addresses of
    the arrays, with shapes made of the extents from the boxes.
    The address computation then uses the extents instead of the byte
    strides from the boxes, so the stride of the innermost dimension
    is the element size, which is usually a compile time constant.
  }];
  let dependentDialects = ["fir::FIROpsDialect", "mlir::arith::ArithDialect"];
}

def MIFOpConversion : OptTransformPass<"mif-convert", "mlir::ModuleOp"> {
  let summary = "Convert some MIF operations to runtime calls";
  let dependentDialects = ["fir::FIROpsDialect", "mlir::LLVM::LLVMDialect",
                           "mlir::cf::ControlFlowDialect", "mlir::DLTIDialect"];
}

def EmitMIFGlobalCtors : OptTransformPass<"emit-mif-global-ctors", "mlir::ModuleOp"> {
  let summary = "Generate GlobalCtorOp to init MIF and allocate coarrays.";
  let dependentDialects = ["fir::FIROpsDialect", "mlir::LLVM::LLVMDialect"];
}

def LoopInvariantCodeMotion : OptTransformPass<"flang-licm", "::mlir::func::FuncOp"> {
  let summary = "Hoist invariants from loops";
  let description = [{
    Hoist invariants from loops. This is a FIR-specific version of loop
    invariant code motion, which relies on FIR types, operations (such as
    fir.declare) and interfaces such as FortranObjectViewOpInterface.
    The pass only moves existing operations, so there are no dependent
    dialects.

    With only-inside set, a loop must have an ancestor with the given operation
    name, within the current function (including the function itself). A loop
    matching the name does not qualify on that basis alone. No matching ancestor
    means no hoisting. The pass and its analyses remain rooted at the function.
  }];
  let options = [Option<"hoistFromNestedRegions", "hoist-from-nested-regions",
                        "::fir::LICMNestedHoistingMode",
                        /*default=*/"::fir::LICMNestedHoistingMode::Cheap",
                        "Control hoisting of invariant ops from nested regions "
                        "(e.g. scf.if within loops)",
                        [{::llvm::cl::values(
            clEnumValN(::fir::LICMNestedHoistingMode::None,
                       "none", "Do not hoist from nested regions"),
            clEnumValN(::fir::LICMNestedHoistingMode::Cheap,
                       "cheap", "Only hoist cheap ops like fir.convert, "
                                "fir.address_of, and scalar or descriptor "
                                "loads"),
            clEnumValN(::fir::LICMNestedHoistingMode::Aggressive,
                       "aggressive", "Hoist all safe invariant ops")
           )}]>,
    Option<"onlyInside", "only-inside", "std::string",
           /*default=*/"std::string{}",
           "Only hoist from loops nested in an operation with this name "
           "(empty means all loops)">
  ];
}

#endif // FLANG_OPTIMIZER_TRANSFORMS_PASSES
