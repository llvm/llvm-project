# MLIR Release Notes

This document tries to provide some context about MLIR important changes in the
context of LLVM releases. It is updated on a best effort basis.

At the moment the MLIR community does not qualify the LLVM release branch
specifically, it is a snapshot of the MLIR development at the time of the release.

[TOC]

## LLVM 24

### TableGen positional substitutions

MLIR TableGen reads positional substitution indices as decimal, including
indices with leading zeroes. `$010` now selects index 10. If a template relied
on the former octal interpretation, write `$8` to keep selecting index 8.

`FmtContext::addSubst("_self", ...)` and `addSubst("_builder", ...)` now set
the same bindings as `withSelf()` and `withBuilder()`, with the last
registration winning. They were previously ignored when expanding `$_self` and
`$_builder`. `FmtContext::getSubstFor("_self")` likewise returns that binding
instead of nothing.

Operation trait predicates with unavailable substitutions now fail during
TableGen generation with a source diagnostic instead of leaving
`<no-subst-found>` in generated C++. Out-of-tree `.td` files must provide the
required bindings. In particular, use `$_op` to refer to the operation in a
trait predicate, or `!subst` to replace `$_self` with the intended expression.

When PDLL imports ODS attribute and type constraints, a predicate whose only
unavailable substitution is `$_op` is skipped until referenced. Any other
unavailable substitution, such as `$_builder`, now fails the include with a
diagnostic instead of leaving `<no-subst-found>` in the imported constraint.

### TableGen formatting API deprecations

The following C++ APIs in `mlir::tblgen` are deprecated and remain temporarily
available for compatibility. Out-of-tree TableGen generators should migrate
to the checked formatting APIs:

- The pointer-taking `tgfmt` and `tgfmtv` overloads in
  `mlir/TableGen/Format.h`: pass a `FmtContext` reference instead of a pointer
  and handle the returned `llvm::Expected<std::string>`. Use `FmtContext{}`
  instead of `nullptr` for positional-only formatting. Formatting is eager;
  successful results own their text, and invalid substitutions return an
  error instead of embedding `<no-subst-found>` in generated C++.
- `FmtReplacement`, `FmtObjectBase`, `FmtObject`, and `FmtStrVecObject`: use
  the checked formatting functions and store the resulting owned string
  instead of a lazy formatting object. Replace `.str()` and implicit string
  conversions with explicit success/error handling.
- `FmtContext::PHKind`, `getSubstFor(PHKind)`, and `getPlaceHolderKind`: use
  `getSubstFor(StringRef)` with names such as `"_self"` or `"_builder"`, without
  the leading `$`, instead of classifying names into placeholder kinds.
- `buildErrorStreamingString` in `mlir/TableGen/CodeGenHelpers.h`: use
  `buildErrorStreamingStringChecked` and handle its
  `llvm::Expected<std::string>`, or use `buildErrorStreamingStringOrFatal` at a
  generator boundary that terminates on invalid input.

For example, replace `tgfmt("return $0;", nullptr, value).str()` with explicit
error handling:

```cpp
auto result = tgfmt("return $0;", FmtContext{}, value);
if (!result)
  return result.takeError();
return std::move(*result);
```

At a generator boundary that terminates on invalid input, `tgfmtOrFatal` and
`tgfmtvOrFatal` accept a `FmtOrigin` to report source-aware diagnostics. See
[Format templates in a generator](DefiningDialects/Operations.md#format-templates-in-a-generator)
for guidance on choosing and using the checked APIs.

### CMake generated-header dependencies

Object libraries used to wait for their public link providers as whole
targets. They now wait for generated headers published by the providers.
On a clean parallel build, a header generated outside the owning library's
`DEPENDS` can be missing when a consumer compiles. List the custom generator
in the owner's `DEPENDS`. Custom targets are published by default. Set
`LLVM_GENERATED_HEADER_TARGET` to `FALSE` for source-only generators.

`mlir_target_link_libraries` no longer links `obj.<target>`, so compile
definitions and options of its listed targets no longer reach the object
library.

Add compile-only links through `LINK_LIBS`. For raw `target_link_libraries`
calls, wrap the link in `$<BUILD_LOCAL_INTERFACE:...>` to keep it out of
exports. Libraries created by `llvm_add_library` also order generation for
compile-only dependencies inherited through another target's link interface.

The `add_mlir_dialect_library`, `add_mlir_conversion_library`,
`add_mlir_extension_library`, and `add_mlir_translation_library` helpers no
longer depend on `mlir-headers` by default. `add_mlir_library` and
`add_mlir_example_library` no longer depend on `mlir-generic-headers` by
default. This breaks downstream builds that relied on either implicit
dependency. Clean parallel builds can fail with missing generated headers.

To migrate, list each library's own generators in `DEPENDS` and link the
libraries that own the other generated headers it uses. If a consumer needs
another library's headers without linking its implementation, use
`"$<COMPILE_ONLY:Lib>"` in `LINK_LIBS`. If a generator has no owning library,
list it in the consumer's `DEPENDS`.

Both aggregate targets remain available. When building against MLIR from
source, downstream projects can temporarily restore the old ordering by
adding `mlir-headers` or `mlir-generic-headers` to `DEPENDS`, as appropriate.
See the [generated-header dependency guide][generated-header guide].

[generated-header guide]: CMakeInfrastructure.md#generated-header-dependencies

### Context Locking Without Parallel Execution

Clients that access an `MLIRContext` from their own threads can enable
thread-safe locking without creating a context-owned thread pool or enabling
parallel execution within MLIR:

```c++
MLIRContext context(MLIRContext::Threading::DISABLED);
context.enableThreadSafeLocking();
```

This enables locking for uniquing types, attributes, affine expressions, and
operation names. Dialects must be loaded before accessing the context
concurrently. `isMultithreadingEnabled()` remains false, so MLIR's parallel
helpers execute sequentially. Enabling multithreading also enables locking;
disabling multithreading disables locking, which can then be re-enabled
independently. The `--mlir-disable-threading` debugging flag does not override
explicit calls to `enableThreadSafeLocking()`.

`StorageUniquer::disableMultithreading(disable)` has been renamed to
`StorageUniquer::setThreadSafeLocking(!disable)` to reflect that it controls
locking. The new setter takes an explicit boolean argument.

### Strict Property Assembly Formats

Property-backed operations now use strict declarative assembly formats by
default. Setting the dialect option `useStrictPropertiesInAssemblyFormat = 0`
is deprecated and temporarily retains the legacy behavior. Dialects using
this setting must migrate their declarative assembly formats to bind every
inherent attribute and property directly or include `prop-dict`. Under the
default rules, `attr-dict` contains only discardable attributes. See
[the guide](DefiningDialects/_index.md/#strict-property-assembly-formats).

### `strictfp` on LLVM Dialect Floating-Point Intrinsics

The floating-point `llvm.intr.*` operations have an inherent `strictfp` unit
attribute, for example `llvm.intr.fabs(%x) strictfp : (f32) -> f32`. The export
sets it on the call, and the import reads it back. The class
`LLVM_IntrStrictfp` adds the export and import code.

- The builders of these operations that take one parameter per argument have a
  trailing `strictfp` parameter.
- `llvm.intr.lround`, `llvm.intr.llround`, `llvm.intr.lrint` and
  `llvm.intr.llrint` had no attribute before. Their builders that take all
  operands as one `ValueRange` are now deprecated. Pass the operand alone.

### GPU/AMDGPU Changes

- `mlir::amdgpu::Chipset` is deprecated in favour of `mlir::ROCDL::TargetInfo`,
  which describes a target by its triple, subarch, and the resolved set of
  target features from LLVM's own tables. Lowerings should ask whether a target
  has a feature rather than inaccurately compare chipset versions.
  `TargetInfo` also represents generic targets such as `gfx9-4-generic` and,
  unlike `Chipset`, explicitly stores the wavesize for targets where it is
  configurable.
- The `chipset` option in AMDGPU passes is renamed to an `arch` option, which
  uses Clang target naming syntax. It accepts a GPU name with optional
  modifiers (`gfx942`, `gfx942:xnack+`, `gfx9-4-generic`), a triple
  (`amdgpu9.42-amd-amdhsa`), or a full target ID
  (`amdgpu9.0a-amd-amdhsa--gfx90a:sramecc+:xnack-`, which is what `rocminfo`
  prints for a device's ISA). `chipset` or `chip` remain as compatibility
  names. The default arch is `invalid`, so a target must be passed explicitly,
  removing the old "fallback" `gfx000` GPU.
- Wavefront size is not a target-ID feature, so `convert-gpu-to-rocdl` takes it
  as a separate `wavesize` option (32, 64, or 0 for the architecture's
  default). The `wave64` flag on `gpu-lower-to-rocdl-pipeline` and on
  `rocdl-attach-target` is likewise replaced by the same `wavesize` option,
  which has the same allowed values.
- In keeping with broader LLVM changes, `xnack` and `sramecc` are no longer
  architecture features but module flags. In keeping with Clang, the target
  specifier still includes these xnack/sramecc flags where they're configurable,
  but lowering passes now convert these to module flags. Downstream users should
  call `migrateArchFeaturesToModuleFlags` to lower these attributes in custom
  pipelines.
- `rocdl-attach-target` gains `arch` alongside its existing `triple`, `chip` and
  `features`. When `arch` is given, it overrides `triple` and `chip`, and
  handles xnack/sramecc modifier migration.
- `gpu-lower-to-rocdl-pipeline`, however, only supports `arch`/`chip` now, as
  manually setting a triple/chipset/features combination is a low-level
  operation that should require a manual `rocdl-attach-target` call.

### Target-Independent GPU Transforms

`MLIRGPUTransforms` no longer links any target dialect or target library. The
target-specific GPU passes and patterns moved into per-target libraries with
their own pass headers; pass names and options are unchanged:

| Library | Header | Contents |
| --- | --- | --- |
| `MLIRGPUNVVMTransforms` | `mlir/Dialect/GPU/Transforms/NVVM/Passes.h` | `nvvm-attach-target` |
| `MLIRGPUROCDLTransforms` | `mlir/Dialect/GPU/Transforms/ROCDL/Passes.h` | `rocdl-attach-target`, `populateGpuPromoteShuffleToAMDGPUPatterns`, `populateGpuLowerSubgroupReduceToDPPPatterns`, `populateGpuLowerClusteredSubgroupReduceToDPPPatterns` |
| `MLIRGPUSPIRVTransforms` | `mlir/Dialect/GPU/Transforms/SPIRV/Passes.h` | `spirv-attach-target` |
| `MLIRGPUXeVMTransforms` | `mlir/Dialect/GPU/Transforms/XeVM/Passes.h` | `xevm-attach-target` |

Each header provides its own registration function (for example
`registerGPUNVVMPasses()`). The C API functions for these passes are renamed
to match, e.g. `mlirCreateGPUGpuNVVMAttachTarget` is now
`mlirCreateGPUNVVMGpuNVVMAttachTarget`.

The C API and the Python bindings are split the same way. `MLIRCAPIGPU` and
`mlir-c/Dialect/GPU.h` only provide the target-independent passes. The
target-specific passes are in `MLIRCAPIGPU<Target>Passes` (for example
`MLIRCAPIGPUNVVMPasses`), declared in `mlir-c/Dialect/GPU/<Target>Passes.h`.
In Python, `mlir.dialects.gpu.passes` only registers the target-independent
passes. The passes of a target are registered by importing
`mlir.dialects.gpu.passes.<target>` (`nvvm`, `rocdl`, `spirv` or `xevm`).
Python packages that do not embed all of `MLIRPythonSources` have to add the
corresponding `MLIRPythonSources.Dialects.gpu.passes.<target>` source group to
get them; `MLIRPythonSources.Dialects.gpu` no longer embeds any GPU target.

### Execution Engine C API

`mlirExecutionEngineCreate` no longer registers the OpenMP dialect translation
and `MLIRCAPIExecutionEngine` no longer links it, matching the C++
`ExecutionEngine`, which registers no translations at all. Only the builtin and
LLVM dialect translations are still registered automatically. C API clients
that JIT IR containing `omp` operations must register the translation
themselves, e.g. with `mlirRegisterAllLLVMTranslations`. Python packages built
with `_mlirRegisterEverything` are unaffected since it registers all LLVM
translations for every context; custom site initializers must register the
OpenMP translation themselves.

### LLVM Dialect Inline Memory Intrinsics

`llvm.intr.memcpy.inline` and `llvm.intr.memset.inline` take their length as an
SSA integer operand, matching LLVM IR's support for runtime lengths. This
prevents failures when importing LLVM IR that uses runtime lengths in these
intrinsics. `isVolatile` remains an immediate attribute.

## LLVM 21

### GPU/NVVM Changes

- The default NVVM target architecture has been changed from `sm_50` to `sm_75`.
  `sm_75` is the oldest GPU variant compatible with the widest range of recent
  major CUDA Toolkit versions (11/12/13). This affects the `NVVMTargetAttr`,
  `GpuNVVMAttachTarget` pass, and the `gpu-lower-to-nvvm-pipeline`.

## LLVM 20

All the MLIR runners other than `mlir-cpu-runner` have been removed, as their functionality has been merged into it, and it has been renamed to `mlir-runner`.

## LLVM 18

### Properties: beyond attributes

See LLVM 17 notes below. The Dialect option `let usePropertiesForAttributes = 1;` is
now the default. You can set it to 0 to revert to the previous behavior. This will be
removed in LLVM 19.

## LLVM 17

See also the [deprecations and refactoring](https://mlir.llvm.org/deprecation/) doc.

### Bytecode

MLIR now support a [bytecode serialization](https://mlir.llvm.org/docs/BytecodeFormat/)
with versionning compatibility allowing 2 ways compatibility scheme, and lazy-loading
capabilities.

### Properties: beyond attributes

This is a new mechanism to implement storage for operations without having to
use attributes. You can opt-in to use Properties for ODS inherent attributes
using `let usePropertiesForAttributes = 1;` in your dialect definition (the flag
will be default in the next release). See
[slides](https://mlir.llvm.org/OpenMeetings/2023-02-09-Properties.pdf) and
[recording](https://youtu.be/7ofnlCFzlqg) of the open meeting presentation for
details.

### Action: Tracing and Debugging MLIR-based Compilers

[Action](https://mlir.llvm.org/docs/ActionTracing/) is a new mechanism to
encapsulate any transformation of any granularity in a way that can be
intercepted by the framework for debugging or tracing purposes, including
skipping a transformation programmatically (think about “compiler fuel” or
“debug counters” in LLVM). As such, “executing a pass” is an Action, so is “try
to apply one canonicalization pattern”, or “tile this loop”.

[slides](https://mlir.llvm.org/OpenMeetings/2023-02-23-Actions.pdf) and
[recording](https://youtu.be/ayQSyekVa3c) of the open meeting presentation for
details.

### Transform Dialect

See this [EuroLLVM talk](https://www.youtube.com/watch?v=P4gUj3QtH_Y&t=1s) and
[the online tutorial](https://mlir.llvm.org/docs/Tutorials/transform/).

### Others

- There is now support for
  "[distinct attributes](https://mlir.llvm.org/docs/Dialects/Builtin/#distinctattribute)".
- "Resources" (a way to store data outside the MLIR context) and "configuration"
  can now be serialized alongside the IR.
