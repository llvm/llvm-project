
# AMDGPU Support

Clang supports OpenCL, HIP and OpenMP on AMD GPU targets.

## Predefined Macros

| Macro | Description |
| --- | --- |
| `__AMDGPU__` | Indicates that the code is being compiled for an AMD GPU. |
| `__AMDGCN__` | Defined if the GPU target is AMDGCN. |
| `__<ArchName>__` | Defined with the name of the architecture (e.g., `__gfx906__` for the gfx906 architecture). |
| `__<GFXN>__` | Defines the GFX family (e.g., for gfx906, this macro would be `__GFX9__`). |
| `__amdgcn_processor__` | Defined with the processor name as a string (e.g., `"gfx906"`). |
| `__amdgcn_target_id__` | Defined with the target ID as a string. |
| `__amdgcn_feature_<feature-name>__` | Defined for each supported target feature. The value is 1 if the feature is enabled and 0 if it is disabled. Allowed feature names are sramecc and xnack. |
| `__AMDGCN_CUMODE__` | Defined as 1 if the CU mode is enabled and 0 if the WGP mode is enabled. |
| `__AMDGCN_UNSAFE_FP_ATOMICS__` | Defined if unsafe floating-point atomics are allowed. |
| `__HAS_FMAF__` | Defined if FMAF instruction is available (deprecated). |
| `__HAS_LDEXPF__` | Defined if LDEXPF instruction is available (deprecated). |
| `__HAS_FP64__` | Defined if FP64 instruction is available (deprecated). |

Please note that the specific architecture and feature names will vary depending on the GPU. Also, some macros are deprecated and may be removed in future releases.

## Listing Subarchitectures

`--print-supported-subarches` lists the subarchitectures valid in an
AMDGPU target triple, without compiling anything. Build systems can
use it instead of hardcoding the list.

```console
$ clang --target=amdgpu-amd-amdhsa --print-supported-subarches
amdgpu7       wavefrontsize64                  amdgpu7       -
amdgpu7.00    wavefrontsize64                  amdgpu7       gfx700
...
amdgpu9       wavefrontsize64                  amdgpu9       gfx9-generic
amdgpu9.00    wavefrontsize64                  amdgpu9       gfx900
amdgpu9.02    wavefrontsize64                  amdgpu9       gfx902
...
amdgpu9.0a    wavefrontsize64                  amdgpu9.0a    gfx90a
...
amdgpu11      wavefrontsize32,wavefrontsize64  amdgpu11      gfx11-generic
amdgpu11.00   wavefrontsize32,wavefrontsize64  amdgpu11      gfx1100
...
```

Each line has four fields separated by one or more spaces:

1. The subarchitecture name, as used in the triple.

2. A comma-separated list of features a build may need a separate
   library for. Only the supported wavefront sizes are listed today,
   default first.

3. The [major
   subarchitecture](https://llvm.org/docs/AMDGPUUsage.html#amdgpu-subarch-compatibility)
   covering this one. A major subarchitecture lists itself. Code
   compiled for a major subarchitecture with a generic processor is
   compatible with the subarchitectures it covers.

4. The processor name, as used with `-mcpu`, or `-` for a major
   subarchitecture that has [no generic
   processor](https://llvm.org/docs/AMDGPUUsage.html#amdgpu-major-subarch-table).
   The subarchitecture in the triple already selects the processor, so
   `-mcpu` is not needed with it. This field is for legacy systems that
   still map between processor names and subarchitectures.

   The `-` is a placeholder for a generic processor that is not
   implemented yet. Build for the covered subarchitectures instead.

If the triple names a subarchitecture, only it and the
subarchitectures it covers are listed:

```console
$ clang --target=amdgpu9.4-amd-amdhsa --print-supported-subarches
amdgpu9.4   wavefrontsize64  amdgpu9.4  gfx9-4-generic
amdgpu9.42  wavefrontsize64  amdgpu9.4  gfx942
amdgpu9.50  wavefrontsize64  amdgpu9.4  gfx950
```

Subarchitectures not supported by the triple's OS are omitted. For
example, `amdhsa` does not support `amdgpu6`.

The option is an error for other targets, and for a subarchitecture
the compiler does not know.

## Target-Specific Builtins

Clang exposes AMDGPU hardware intrinsics as target-specific builtins with the
`__builtin_amdgcn_` prefix. These are documented in {doc}`AMDGPUBuiltinReference`.

## Target-Specific Types

### Named Workgroup Barrier Type

The `__amdgpu_named_workgroup_barrier_t` type is used to represent the GFX12.5 named barriers.

This type is subject to certain restrictions when used to declare non-static fields of classes.
See the {ref}`named barrier wrappers<namedbarrierwrappers>` section below for more information.

Example usage:

```c
__amdgpu_named_workgroup_barrier_t x;
__amdgpu_named_workgroup_barrier_t arr[2]; // Arrays are also fine

struct SimpleWrapper {
  __amdgpu_named_workgroup_barrier_t foo;
};

void foo(int a)
{
  __builtin_amdgcn_s_barrier_init(&x, a);
}
```

(namedbarrierwrappers)=
### Named Barrier Wrappers

A "named barrier wrapper" is a class that contains exactly one non-static field
of one of the following types:

* `__amdgpu_named_workgroup_barrier_t`, or an array thereof.
* Another named barrier wrapper, or an array thereof.

In C++, a class that inherits from a named barrier wrapper is also considered a
named barrier wrapper, and all named barrier wrappers must be standard-layout
types (see `std::is_standard_layout`). This means that named barrier wrappers:

* May not have a virtual table: they cannot declare or inherit any virtual
  functions, or inherit from a virtual base class.
* May not have any extra fields, either declared by the class or inherited
  from a base class.
