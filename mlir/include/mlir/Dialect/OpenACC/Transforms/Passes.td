//===-- Passes.td - OpenACC pass definition file -----------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_OPENACC_TRANSFORMS_PASSES
#define MLIR_DIALECT_OPENACC_TRANSFORMS_PASSES

include "mlir/Pass/PassBase.td"

class OpenACCPass<string passArg, string operation = "">
    : Pass<passArg, operation> {
  let cppNamespace = "::mlir::acc";
}

class OpenACCInterfacePass<string passArg, string interface>
    : InterfacePass<passArg, interface> {
  let cppNamespace = "::mlir::acc";
}

//===----------------------------------------------------------------------===//
// Common options shared by multiple ACC passes
//===----------------------------------------------------------------------===//

def AccDeviceTypeOption : Option<"deviceType", "device-type",
    "mlir::acc::DeviceType", "mlir::acc::DeviceType::None",
    "Target device type. One use case is ensuring that device_type-specific "
    "clauses are considered. Another is device-specific specializations.",
    [{::llvm::cl::values(
       clEnumValN(mlir::acc::DeviceType::None, "none", "none"),
       clEnumValN(mlir::acc::DeviceType::Host, "host", "host"),
       clEnumValN(mlir::acc::DeviceType::Multicore, "multicore", "multicore"),
       clEnumValN(mlir::acc::DeviceType::Nvidia, "nvidia", "nvidia"),
       clEnumValN(mlir::acc::DeviceType::Radeon, "radeon", "radeon"))
    }]>;

// Runtime `acc_device_t` values for which `acc.on_device` is true on the
// target device. These values are the integers carried by `acc.on_device`.
def AccTheDeviceTypesOption : ListOption<"theDeviceTypes", "the-device-types",
    "int64_t",
    "Runtime acc_device_t values for which acc.on_device is true on the target">;

//===----------------------------------------------------------------------===//
// Pass definitions
//===----------------------------------------------------------------------===//

def LegalizeDataValuesInRegion
    : OpenACCInterfacePass<"openacc-legalize-data-values", "mlir::FunctionOpInterface"> {
  let summary = "Legalizes SSA values in compute regions with results from data clause operations";
  let description = [{
    This pass replace uses of the `varPtr` in compute regions (kernels,
    parallel, serial) with the result of data clause operations (`accPtr`).
  }];
  let options = [
    Option<"hostToDevice", "host-to-device", "bool", "true",
           "Replace varPtr uses with accPtr if true. Replace accPtr uses with "
           "varPtr if false">,
    Option<"applyToAccDataConstruct", "apply-to-acc-data-construct", "bool", "true",
           "Replaces varPtr uses with accPtr for acc compute regions contained "
           "within acc.data or acc.declare region.">
  ];
}

def ACCImplicitData : OpenACCPass<"acc-implicit-data", "mlir::ModuleOp"> {
  let summary = "Generate implicit data attributes for OpenACC compute constructs";
  let description = [{
    This pass implements the OpenACC specification for "Variables with
    Implicitly Determined Data Attributes" (OpenACC 3.4 spec, section 2.6.2).

    The pass automatically generates data clause operations for variables used
    within OpenACC compute constructs (parallel, kernels, serial) that do not
    already have explicit data clauses. The semantics follow these rules:

    1. If there is a default(none) clause visible, no implicit data actions
       apply.

    2. An aggregate variable (arrays, derived types, etc.) will be treated as:
       - In a present clause when default(present) is visible.
       - In a copy clause otherwise.

    3. A scalar variable will be treated as if it appears in:
       - A copy clause if the compute construct is a kernels construct.
       - A firstprivate clause otherwise (parallel, serial).
  }];
  let dependentDialects = ["mlir::memref::MemRefDialect",
      "mlir::arith::ArithDialect"];
  let options = [
    Option<"enableImplicitReductionCopy", "enable-implicit-reduction-copy",
           "bool", "true",
           "Enable applying implicit copy in lieu of implicit firstprivate for "
           "reduction variables. This allows uniform treatment of reduction "
           "variables between combined constructs (e.g., 'parallel loop') and "
           "separate constructs (e.g., 'parallel' followed by 'loop'), where "
           "the OpenACC spec requires copy semantics for the former but "
           "firstprivate would normally apply for the latter.">,
    Option<"ignoreDefaultNone", "ignore-default-none", "bool", "false",
           "When disabled (default), if the region has a default(none) clause, "
           "this pass does not generate implicit data attributes. When enabled, "
           "implicit data is generated even with default(none). This is useful "
           "when the frontend has robust default(none) verification: user "
           "variables are already verified, so any remaining live-ins are "
           "variables that still need mapping handling.">
  ];
}

def ACCImplicitDeclare : OpenACCPass<"acc-implicit-declare", "mlir::ModuleOp"> {
  let summary = "Applies implicit acc declare to globals referenced in compute and routine acc regions";
  let description = [{
    This pass applies implicit `acc declare` actions to global variables
    referenced in OpenACC compute regions and routine functions.

    The pass performs the following actions:

    1. Hoists address-of operations for non-constant globals out of OpenACC
       regions when they can be implicitly mapped rather than declared.

    2. Collects global symbols referenced in:
       - OpenACC compute constructs (parallel, kernels, serial)
       - Functions marked with acc routine
       - Initialization regions of existing acc declare globals
       - Private/firstprivate/reduction recipe operations

    3. Marks collected globals with the acc.declare attribute using the
       copyin data clause.

    The pass avoids unnecessary declare marking by:
    - Skipping function symbols (which use acc routine instead)
    - Hoisting non-constant global references that can use implicit mapping
    - Only processing symbols that are not already valid in device regions
  }];
}

def ACCImplicitRoutine : OpenACCPass<"acc-implicit-routine", "mlir::ModuleOp"> {
  let summary = "Generate implicit acc routine for functions in acc regions";
  let description = [{
    This pass implements the implicit rules described in OpenACC specification
    for `Routine Directive` (OpenACC 3.4 spec, section 2.15.1).

    "If no explicit routine directive applies to a procedure whose definition
    appears in the program unit being compiled, then the implementation applies
    an implicit routine directive to that procedure if any of the following
    conditions holds:
    - The procedure is called or its address is accessed in a compute region."

    The specification further states:
    "When the implementation applies an implicit routine directive to a procedure,
    it must recursively apply implicit routine directives to other procedures for
    which the above rules specify relevant dependencies. Such dependencies can
    form a cycle, so the implementation must take care to avoid infinite recursion."

    This pass implements these requirements by:
    1. Walking through all OpenACC compute constructs and functions already
       marked with `acc routine` in the module and identifying function calls
       within these regions.
    2. Creating implicit `acc.routine` operations for functions that don't already
       have routine declarations.
    3. Recursively walking through all existing `acc routine` and creating
       implicit routine operations for function calls within these routines,
       while avoiding infinite recursion through proper tracking.
  }];
  let options = [ AccDeviceTypeOption, AccTheDeviceTypesOption ];
}

def ACCDeclareGPUModuleInsertion : OpenACCPass<"acc-declare-gpu-module-insertion", "mlir::ModuleOp"> {
  let summary = "Copy globals with acc.declare into the GPU module";
  let description = [{
    Copies globals that have the `acc.declare` attribute into the GPU module so
    that device code can reference them.
  }];
  let dependentDialects = ["mlir::gpu::GPUDialect"];
  let options = [
    Option<"cudaUnified", "cuda-unified", "bool", "false",
           "Emit declaration-only device globals for CUDA unified memory.">
  ];
}

def ACCDeclareCtorDtorConversion
    : OpenACCPass<"acc-declare-ctor-dtor-conversion", "mlir::ModuleOp"> {
  let summary = "Convert OpenACC declare global constructors and destructors "
                "to LLVM functions";
  let description = [{
    Converts `acc.global_ctor` into `llvm.func` entry points and registers them
    in `llvm.mlir.global_ctors`. When enabled, similarly converts
    `acc.global_dtor` and registers the functions in `llvm.mlir.global_dtors`;
    otherwise, removes the destructor operations.

    The ctor/dtor priority defaults to 102 so declare constructors run after
    libacctarget init (priority 101).

    Nested OpenACC operations inside the ctor/dtor regions are left unchanged
    for later lowering.
  }];
  let options = [
    Option<"priority", "priority", "int32_t", /*default=*/"102",
           "Priority for ACC declare global constructors and destructors">,
    Option<"generateDtors", "generate-dtors", "bool", /*default=*/"true",
           "Generate LLVM destructor functions and register them globally">,
    Option<"extraCtorName", "extra-ctor-name", "std::string",
           /*default=*/"\"acc.extra_ctor\"",
           "Name of the extra constructor function added to global ctors.">,
    ListOption<"extraConstructors", "extra-constructors", "std::string",
               "Extra functions to declare and call from an OpenACC "
               "constructor.">,
    ListOption<"entryOnlyConstructors", "entry-only-constructors",
               "std::string",
               "Extra functions to declare and call from an OpenACC "
               "constructor when the entry-point-name is defined and present "
               "in the module">,
    Option<"entryPointName", "entry-point-name", "std::string",
           /*default=*/"",
           "Symbol name of the entry point. Extra constructors with "
           "in entryOnlyConstructors are emitted only when this symbol is "
           "present. Empty means entryOnlyConstructors are never emitted.">
  ];
  let dependentDialects = ["mlir::LLVM::LLVMDialect"];
}

def ACCLegalizeSerial : OpenACCPass<"acc-legalize-serial", "mlir::func::FuncOp"> {
  let summary = "Legalize OpenACC serial constructs";
  let description = [{
    This pass converts `acc.serial` constructs into `acc.parallel` constructs
    with `num_gangs(1)`, `num_workers(1)`, and `vector_length(1)`.

    This transformation simplifies processing of acc regions by unifying the
    handling of serial and parallel constructs. Since an OpenACC serial region
    executes sequentially (like a parallel region with a single gang, worker,
    and vector), this conversion is semantically equivalent while enabling code
    reuse in later compilation stages.
  }];
  let dependentDialects = ["mlir::arith::ArithDialect"];
}

def ACCEmitRemarksLoop
    : OpenACCInterfacePass<"acc-emit-remarks-loop", "mlir::FunctionOpInterface"> {
  let summary = "Emit OpenACC loop parallelism mapping remarks";
  let description = [{
    This pass emits optimization remarks describing how loops inside OpenACC
    compute regions are mapped to parallelism levels (gang, worker, vector,
    sequential) and the corresponding GPU parallel dimensions.

    The pass walks `acc.compute_region` operations that originated from OpenACC
    compute constructs and reports remarks for each loop carrying an
    `acc.par_dims` attribute.
  }];
  let options = [
    Option<"gpuDimSeparator", "gpu-dim-separator", "std::string", "\".\"",
           "Separator between GPU index prefix and axis name in remarks ">
  ];
}

def ACCEmitRemarksPrivate
    : OpenACCInterfacePass<"acc-emit-remarks-private",
                           "mlir::FunctionOpInterface"> {
  let summary = "Emit OpenACC private and firstprivate remarks";
  let description = [{
    This pass emits optimization remarks describing the private and firstprivate
    variables associated with OpenACC compute and loop constructs.

    The pass walks compute constructs and `acc.loop` operations and, for each,
    reports the implicit and explicit `private` and `firstprivate` variables it
    carries.
  }];
}

def ACCEmitRemarksData
    : OpenACCInterfacePass<"acc-emit-remarks-data", "mlir::FunctionOpInterface"> {
  let summary = "Emit OpenACC data-mapping remarks";
  let description = [{
    This pass emits remarks describing the data clauses associated
    with OpenACC data constructs and unstructured data directives.
  }];
}

def ACCLoopTiling : OpenACCPass<"acc-loop-tiling", "mlir::func::FuncOp"> {
  let summary = "Tile OpenACC loops with tile clauses";
  let description = [{
    This pass implements loop tiling transformations for OpenACC loops that
    have tile clauses. The pass transforms loops with `tile(size1, size2, ...)`
    clauses into tiled loop nests.

    The transformation produces two loops, each carrying all the induction
    variables of the original loop:
    - A tile group loop that iterates over tiles
    - An element group loop that iterates within each tile

    The tile clause lists its sizes innermost loop first (OpenACC 3.4,
    section 2.9.8). In the example below, 32 tiles the `j` loop and 4 tiles
    the `i` loop.

    Example transformation:
    ```
    // Before:
    #pragma acc loop tile(32, 4)
    for (i = 0; i < N; i++)
      for (j = 0; j < M; j++)
        A[i][j] = ...

    // After:
    for (i = 0; i < N; i += 4, j = 0; j < M; j += 32)       // tile group
      for (ii = i; ii < min(N, i+4); ii++,
           jj = j; jj < min(M, j+32); jj++)                 // element group
        A[ii][jj] = ...
    ```

    The pass handles:
    - Constant tile sizes
    - Wildcard tile sizes ('*') which use a default tile size
    - Proper handling of loop attributes (gang, worker, vector)
  }];
  let dependentDialects = ["mlir::arith::ArithDialect"];
  let options = [
    Option<"defaultTileSize", "default-tile-size", "int32_t", "32",
           "Default tile size to use for wildcard ('*') tile sizes">
  ];
}

def ACCLoopCollapse : OpenACCPass<"acc-loop-collapse", "mlir::func::FuncOp"> {
  let summary = "Collapse multi-dimensional parallel loops";
  let description = [{
    This pass collapses each multi-dimensional `scf.parallel` loop inside an
    `acc.compute_region` into a one-dimensional `scf.parallel` loop whose
    iteration space is the product of the original ones. Loops outside an
    `acc.compute_region` are left unchanged. The original induction variables
    are recovered from the collapsed one with remainder and division
    operations. Reductions of the original loop are carried over to the
    collapsed loop.

    The number of collapsed dimensions is recorded in `acc.collapse_count`.

    Example:
    ```
    // Before:
    scf.parallel (%i, %j) = (%c0, %c0) to (%c10, %c20) step (%c1, %c1) {
      ...
    } {acc.par_dims = #acc<par_dims[block_x]>}

    // After:
    scf.parallel (%ij) = (%c0) to (%c200) step (%c1) {
      %j = arith.remsi %ij, %c20 : index
      %i = arith.divsi %ij, %c20 : index
      ...
    } {acc.collapse_count = 2 : i64, acc.par_dims = #acc<par_dims[block_x]>}
    ```
  }];
  let dependentDialects = [
    "mlir::affine::AffineDialect",
    "mlir::arith::ArithDialect",
    "mlir::scf::SCFDialect"
  ];
}

def ACCParallelDimAssignment
    : OpenACCInterfacePass<"acc-parallel-dim-assignment",
                           "mlir::FunctionOpInterface"> {
  let summary = "Assign parallel dimensions and launch widths to OpenACC loops";
  let description = [{
    Assigns GPU parallel dimensions (`acc.par_dims`) to `scf.parallel` loops
    inside `acc.compute_region` operations and sizes their launch widths
    (`acc.par_width`).
  }];
  let options = [
    Option<"serializeUnsizedDims", "serialize-unsized-dims", "bool",
           /*default=*/"false",
           "Set the launch width of every dimension that has no given width "
           "to 1">,
    Option<"overrideRoutineThread", "override-routine-thread", "bool",
           /*default=*/"true",
           "Replace a given thread width with the default two-dimension width "
           "for non-seq routine calls">,
    Option<"fallbackGridDim", "fallback-grid-dim", "int64_t",
           /*default=*/"0",
           "Grid width for a loop whose trip count is not known: a positive "
           "width, a negative value to leave it to the runtime, or 0 for the "
           "default block width">,
    Option<"preferredMaxBlocksX", "preferred-max-blocks-x", "int64_t",
           /*default=*/"0",
           "Largest gridDim.x sized from a trip count; zero or less leaves "
           "the hardware limit">
  ];
  let dependentDialects = [
    "mlir::acc::OpenACCDialect",
    "mlir::arith::ArithDialect"
  ];
}

def ACCPartitionKernelLoops
    : OpenACCInterfacePass<"acc-partition-kernel-loops",
                           "mlir::FunctionOpInterface"> {
  let summary = "Give each OpenACC parallel loop one GPU dimension";
  let description = [{
    Strip-mines each `scf.parallel` in an `acc.compute_region` over the GPU
    dimensions in its `acc.par_dims`. Each dimension becomes an outer loop
    bounded by that dimension's launch width, and the original loop walks the
    remaining iterations. A `gang(static:N)` loop also gets a chunk loop of
    width N. The result is the one-dimension-per-loop form that GPU lowering
    expects.
  }];
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::scf::SCFDialect",
    "mlir::LLVM::LLVMDialect"
  ];
}

def ACCSpecializeForDevice : OpenACCPass<"acc-specialize-for-device", "mlir::func::FuncOp"> {
  let summary = "Strip OpenACC constructs inside device code";
  let description = [{
    In a specialized acc routine or compute construct, many OpenACC operations
    do not make sense because they are host-side constructs. This pass removes
    or transforms these operations appropriately.

    The following operations are handled:
    - Data entry ops (replaced with var): acc.attach, acc.copyin, acc.create,
      acc.declare_device_resident, acc.declare_link, acc.deviceptr,
      acc.get_deviceptr, acc.nocreate, acc.present, acc.update_device,
      acc.use_device
    - Data exit ops (erased): acc.copyout, acc.delete, acc.detach,
      acc.update_host
    - Structured data (inline region): acc.data, acc.host_data,
      acc.kernel_environment
    - Unstructured data (erased): acc.enter_data, acc.exit_data, acc.update,
      acc.declare_enter, acc.declare_exit
    - Compute constructs (inline region): acc.parallel, acc.serial, acc.kernels
    - Runtime ops (erased): acc.init, acc.shutdown, acc.set, acc.wait
                  (folded if known): acc.on_device
  }];
  let options = [ AccTheDeviceTypesOption ];
  // Multi-block regions are unwrapped into scf.execute_region.
  let dependentDialects = ["mlir::scf::SCFDialect"];
}

def ACCSpecializeForHost : OpenACCPass<"acc-specialize-for-host", "mlir::func::FuncOp"> {
  let summary = "Convert OpenACC operations for host execution";
  let description = [{
    This pass converts OpenACC operations to host-compatible representations.
    It serves as a conversion pass that transforms ACC constructs to enable
    execution on the host rather than on accelerator devices.

    There are two modes of operation:

    1. Default mode (orphan operations only): Only orphan operations that are
       not allowed outside compute regions are converted. Structured/unstructured
       data constructs, compute constructs, and their associated data operations
       are NOT removed.

    2. Host fallback mode (enableHostFallback=true): ALL ACC operations within
       the region are converted to host equivalents. This is used when the `if`
       clause evaluates to false at runtime.

    The following operations are handled:
    - Atomic ops: converted to load/store operations
    - Loop ops: converted to scf.for or scf.execute_region
    - Data entry ops (orphan): replaced with var operand
    - In host fallback mode: all data, compute, and runtime ops are removed
  }];
  let dependentDialects = ["mlir::scf::SCFDialect"];
  let options = [
    Option<"enableHostFallback", "enable-host-fallback", "bool", "false",
           "Enable host fallback mode which converts ALL ACC operations, "
           "not just orphan operations. Use this when the `if` clause "
           "evaluates to false.">
  ];
}

def ACCIfClauseLowering : OpenACCPass<"acc-if-clause-lowering", "mlir::func::FuncOp"> {
  let summary = "Lower if clauses in ACC compute constructs";
  let description = [{
    This pass lowers OpenACC compute constructs (parallel, kernels, serial) with
    `if` clauses using region specialization. It creates two execution paths:
    device execution when the condition is true, host execution when false.

    When an ACC compute construct has an `if` clause, the construct should only
    execute on the device when the condition is true. If the condition is false,
    the code should execute on the host instead. This pass transforms:

    ```mlir
    acc.parallel if(%cond) { ... }
    ```

    Into:

    ```mlir
    scf.if %cond {
      // Device path: clone data ops, compute construct without if, exit ops
      acc.parallel { ... }
    } else {
      // Host path: original region body with ACC ops converted to host
    }
    ```

    The transformation handles:
    - Data entry operations (acc.copyin, acc.create, etc.) are cloned to device path
    - Data exit operations (acc.copyout, acc.delete, etc.) are cloned to device path
    - The host path uses `populateACCHostFallbackPatterns` to convert ACC ops
  }];
  let dependentDialects = ["mlir::scf::SCFDialect"];
}

def OffloadLiveInValueCanonicalization
    : OpenACCInterfacePass<"offload-livein-value-canonicalization",
                    "mlir::FunctionOpInterface"> {
  let summary = "Canonicalize live-in values for regions destined for outlining";
  let description = [{
    This pass canonicalizes live-in values for regions destined for outlining.
    It handles operations that produce synthetic types or values that cannot
    be passed as arguments to outlined regions.

    The pass performs the following transformations:

    1. **Sinking**: Operations whose results are only used inside the region
       are moved into the region. This reduces the number of live-in values
       and keeps related operations together.

    2. **Rematerialization**: Operations whose results are used both inside
       and outside the region are cloned into the region. The uses inside
       the region are updated to use the cloned operation's results.

    Operations are considered candidates for these transformations if they
    implement the `OutlineRematerializationOpInterface` or match constant
    patterns. These operations typically produce synthetic types (shapes,
    bounds, field indices) that cannot be passed as function arguments.

    The pass iterates until convergence since canonicalizing one value may
    expose new candidates (e.g., a bounds operation's operands may themselves
    be constants that should be rematerialized).

    Example transformation (rematerialization):
    ```mlir
    // Before:
    %c0 = arith.constant 0 : index
    %c10 = arith.constant 10 : index
    %bounds = acc.bounds lowerbound(%c0 : index) upperbound(%c10 : index)
    acc.parallel {
      %priv = acc.private varPtr(%ptr : ...) bounds(%bounds) -> ...
      acc.yield
    }
    // %bounds is also used elsewhere

    // After:
    %c0 = arith.constant 0 : index
    %c10 = arith.constant 10 : index
    %bounds = acc.bounds lowerbound(%c0 : index) upperbound(%c10 : index)
    acc.parallel {
      %c0_clone = arith.constant 0 : index
      %c10_clone = arith.constant 10 : index
      %bounds_clone = acc.bounds lowerbound(%c0_clone : index) upperbound(%c10_clone : index)
      %priv = acc.private varPtr(%ptr : ...) bounds(%bounds_clone) -> ...
      acc.yield
    }
    ```

    Example transformation (sinking):
    ```mlir
    // Before:
    %c0 = arith.constant 0 : index
    %c10 = arith.constant 10 : index
    %bounds = acc.bounds lowerbound(%c0 : index) upperbound(%c10 : index)
    acc.parallel {
      %priv = acc.private varPtr(%ptr : ...) bounds(%bounds) -> ...
      acc.yield
    }
    // %bounds is NOT used elsewhere

    // After:
    acc.parallel {
      %c0 = arith.constant 0 : index
      %c10 = arith.constant 10 : index
      %bounds = acc.bounds lowerbound(%c0 : index) upperbound(%c10 : index)
      %priv = acc.private varPtr(%ptr : ...) bounds(%bounds) -> ...
      acc.yield
    }
    ```
  }];
  let dependentDialects = ["mlir::acc::OpenACCDialect"];
}

def ACCRecipeMaterialization : OpenACCPass<"acc-recipe-materialization", "mlir::ModuleOp"> {
  let summary = "Materialize OpenACC private, firstprivate and reduction recipes";
  let description = [{
    Materializes OpenACC privatization, firstprivate and reduction recipes by
    cloning init, copy, combiner, and destroy into the construct. Replaces recipe
    references with materialized values (including acc.reduction_init,
    acc.reduction_combine_region and acc.reduction_destroy for reductions) and
    removes unused recipe symbols.
  }];
  let dependentDialects = ["mlir::arith::ArithDialect"];
}

def OffloadTargetVerifier : OpenACCPass<"offload-target-verifier", "mlir::func::FuncOp"> {
  let summary = "Verify values and symbols live into offload regions for legality";
  let description = [{
    This pass verifies that values and symbols used within OpenACC compute
    constructs and other offload regions are legal for the target execution
    model.

    The pass performs two main checks:

    1. **Live-in Value Verification**: Checks that all values that are live
       into an offload region are valid for use in that region. This includes
       checking that pointer-like and mappable types have appropriate data
       clauses or device attributes.

    2. **Symbol Use Verification**: Checks that all symbol references within
       an offload region are valid for that region. This includes checking for
       acc.routine declarations and acc.declare attributes.

    The device_type option notes the target execution model:
    - `none`, `nvidia`, `radeon`: Device execution (GPU offload)
    - `host`, `multicore`: Host execution

    When soft_check is enabled, the pass only emits debug messages for illegal
    values/symbols instead of failing compilation. This is useful for
    diagnostic purposes.
  }];
  let dependentDialects = ["mlir::acc::OpenACCDialect"];
  let options = [
    AccDeviceTypeOption,
    Option<"softCheck", "soft-check", "bool", "false",
           "When true, illegal values are printed via LLVM_DEBUG instead of "
           "failing compilation. Useful for diagnostic purposes.">
  ];
}

def ACCComputeLowering
    : OpenACCInterfacePass<"acc-compute-lowering", "mlir::FunctionOpInterface"> {
  let summary = "Lower ACC compute constructs to acc.compute_region";
  let description = [{
    Converts ACC frontend compute constructs (`acc.parallel`, `acc.kernels`,
    `acc.serial`) to `acc.compute_region` wrapped in `acc.kernel_environment`.
    Converts `acc.loop` to SCF parallel/for loops with parallel dimension
    annotations.

    The pass applies two phases of pattern rewrites:
    1. Loop conversion: `acc.loop` is converted to `scf.parallel` or `scf.for`
       while the parent compute construct is still present (needed to determine
       loop conversion strategy).
    2. Compute construct conversion: `acc.parallel`, `acc.kernels`, and
       `acc.serial` are replaced by `acc.kernel_environment` containing
       `acc.compute_region`.

    Each compute construct with a file location also gets the kernel name
    `<function symbol><line><suffix>` in `kernel_func_name` of its
    `acc.compute_region`. The suffix is set by `kernel-name-suffix`. For code
    that was inlined into the function, the line is the one of the outermost
    call site.
  }];
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::scf::SCFDialect"
  ];
  let options = [
    AccDeviceTypeOption,
    Option<"kernelNameSuffix", "kernel-name-suffix", "std::string",
           /*default=*/"\"_gpu\"",
           "Suffix added to the kernel names, which are made of the function "
           "symbol and the line of the compute construct">
  ];
}

def ACCRoutineLowering : OpenACCPass<"acc-routine-lowering", "mlir::ModuleOp"> {
  let summary = "Specialize `acc routine` functions for device";
  let description = [{
    This pass handles `acc routine` directive by creating specialized
    functions with appropriate parallelism information that can be used for
    eventual creation of device function.

    For each acc.routine that is not bound by name, the pass creates a new
    function (the "device" copy) whose body is a single acc.compute_region
    containing a clone of the original (host) function body. Parallelism is
    expressed by one acc.par_width derived from the routine's clauses (seq,
    vector, worker, gang). The pass does not use acc.kernel_environment. It
    sets acc.specialized_routine on the new function and updates the
    acc.routine's func_name to point to it. Routines with bind(name) and
    external functions are skipped.
  }];
  let dependentDialects = [
    "mlir::func::FuncDialect",
    "mlir::scf::SCFDialect"
  ];
  let options = [ AccDeviceTypeOption ];
}

def ACCRoutineToGPUFunc : OpenACCPass<"acc-routine-to-gpu-func", "mlir::ModuleOp"> {
  let summary = "Move ACC routine functions into the GPU module as gpu.func";
  let description = [{
    This pass moves functions associated with `acc routine` (and any callees
    that must be present on the device) into the GPU module as `gpu.func`
    operations.
  }];
  let dependentDialects = ["mlir::gpu::GPUDialect"];
  let options = [ AccDeviceTypeOption ];
}

def ACCMaterializeRoutineBindTargets
    : OpenACCPass<"acc-materialize-routine-bind-targets"> {
  let summary = "Materialize string-bound ACC routine call targets";
  let description = [{
    Materialize declarations for string-valued `acc routine bind` targets in
    the current symbol table. This parent-level pass must run before
    `acc-bind-routine`, which can then rewrite calls in parallel without
    mutating a parent operation.
  }];
  let dependentDialects = ["mlir::func::FuncDialect"];
  let options = [ AccDeviceTypeOption ];
}

def ACCBindRoutine
    : OpenACCInterfacePass<"acc-bind-routine", "mlir::FunctionOpInterface"> {
  let summary = "Apply bind clause to function calls in ACC compute regions";
  let description = [{
    For calls inside offload regions that target a function with an
    `acc routine` directive and a `bind(name)` clause, rewrite the
    call to use the bound symbol so device code calls the correct
    call target. String-valued bind targets must first be created by
    `acc-materialize-routine-bind-targets`.
  }];
  let options = [ AccDeviceTypeOption ];
}

def ACCRoutineSlotAnalysis
    : OpenACCPass<"acc-routine-slot-analysis", "mlir::ModuleOp"> {
  let summary = "Analyze the routines of a module for acc-cg-to-gpu";
  let description = [{
    `acc-cg-to-gpu` lowers one function at a time and may not look into the
    other functions of the module, which may be lowered at the same time. This
    pass computes what it needs to know about them: the workgroup memory each
    `acc routine` takes for its privates, and whether a routine may be called
    back by the routines it calls.

    Schedule it directly before the `acc-cg-to-gpu` pipelines: the analysis
    describes the module as it is then, so no pass in between may change
    calls, routines or their privates. Without it, `acc-cg-to-gpu` places no
    private of a region that calls a function in shared memory, and keeps the
    privates of a routine that calls a function on the heap.
  }];
}

def ACCCGToGPU : OpenACCInterfacePass<"acc-cg-to-gpu", "mlir::FunctionOpInterface"> {
  let summary = "Lower acc.compute_region to gpu.launch";
  let description = [{
    Generate GPU code for acc.compute_region loop nests by converting them to
    gpu.launch and mapping acc.par_dims parallelism to GPU block and thread
    dimensions.
  }];
  let options = [
    AccDeviceTypeOption,
    Option<"maxWorkgroupSharedMemory", "max-workgroup-shared-memory", "int64_t",
        "49152",
        "Maximum workgroup shared memory budget in bytes.">,
    Option<"maxThreadPrivateStack", "max-thread-private-stack", "int64_t",
        "16384",
        "Maximum thread-private stack allocation in bytes.">,
    Option<"subgroupSize", "subgroup-size", "int64_t", "32",
        "Subgroup size used for block-dimension alignment and reductions.">
  ];
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::complex::ComplexDialect",
    "mlir::gpu::GPUDialect",
    "mlir::scf::SCFDialect",
    "mlir::NVVM::NVVMDialect",
    "mlir::memref::MemRefDialect"
  ];
}

def ACCOffloadRegistration
    : OpenACCPass<"acc-offload-registration", "mlir::ModuleOp"> {
  let summary = "Register OpenACC GPU kernels with the offload runtime";
  let description = [{
    Prepares the GPU modules whose kernels are launched from an
    `acc.kernel_environment` for registration with the OpenACC offload
    runtime:

    - The GPU module gets the `#acc.offload_packager` offloading handler, so
      that the LLVM IR translation embeds its binary in the host object. Any
      other offloading handler is replaced.
    - Each kernel of the module gets a host function of the same name with
      the `acc.offload_entry` attribute. The kernel launch passes the address
      of that function to the runtime, and the LLVM IR translation registers
      it as the offloading entry of the kernel.

    The offload runtime is initialized when the linker sees an embedded OpenACC
    device image and emits a global constructor to register it. A module with
    no OpenACC kernels still needs the runtime initialized. If no GPU module
    has the `#acc.offload_packager` handler, the default OpenACC GPU module
    gets it, and is created empty if it does not exist.
  }];
  let dependentDialects = [
    "mlir::acc::OpenACCDialect",
    "mlir::gpu::GPUDialect",
    "mlir::LLVM::LLVMDialect"
  ];
}

#endif // MLIR_DIALECT_OPENACC_TRANSFORMS_PASSES
