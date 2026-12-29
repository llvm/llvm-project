# SYCL Compiler and Runtime architecture design


## Introduction

This document describes the architecture of the SYCL compiler and runtime
library. More details are provided in
[external document](https://github.com/intel/llvm/blob/sycl/sycl/doc/design/CompilerAndRuntimeDesign.md),
which are going to be added to clang documentation in the future.

## Predefined Macros

| Macro | Description |
| --- | --- |
| `__CLANG_RDC__` | Defined when Clang is compiling code in Relocatable Device Code (RDC) mode. RDC is necessary for linking device code across translation units. It is enabled by default for SYCL and can be disabled with the `-fno-gpu-rdc` compiler option. |

## Address space handling

The SYCL specification represents pointers to disjoint memory regions using C++
wrapper classes on an accelerator to enable compilation with a standard C++
toolchain and a SYCL compiler toolchain. Section 3.8.2 of SYCL 2020
specification defines
[memory model](https://www.khronos.org/registry/SYCL/specs/sycl-2020/html/sycl-2020.html#_sycl_device_memory_model),
section 4.7.7 - [address space classes](https://www.khronos.org/registry/SYCL/specs/sycl-2020/html/sycl-2020.html#_address_space_classes)
and section 5.9 covers [address space deduction](https://www.khronos.org/registry/SYCL/specs/sycl-2020/html/sycl-2020.html#_address_space_deduction).
The SYCL specification allows two modes of address space deduction: "generic as
default address space" (see section 5.9.3) and "inferred address space" (see
section 5.9.4). Current implementation supports only "generic as default address
space" mode.

SYCL borrows its memory model from OpenCL however SYCL doesn't perform
the address space qualifier inference as detailed in
[OpenCL C v3.0 6.7.8](https://www.khronos.org/registry/OpenCL/specs/3.0-unified/html/OpenCL_C.html#addr-spaces-inference).

The default address space is "generic-memory", which is a virtual address space
that overlaps the global, local, and private address spaces. SYCL mode enables
following conversions:

- explicit conversions to/from the default address space from/to the address
  space-attributed type
- implicit conversions from the address space-attributed type to the default
  address space
- explicit conversions to/from the global address space from/to the
  `__attribute__((opencl_global_device))` or
  `__attribute__((opencl_global_host))` address space-attributed type
- implicit conversions from the `__attribute__((opencl_global_device))` or
  `__attribute__((opencl_global_host))` address space-attributed type to the
  global address space

All named address spaces are disjoint and sub-sets of default address space.

The SPIR target allocates SYCL namespace scope variables in the global address
space.

Pointers to default address space should get lowered into a pointer to a generic
address space (or flat to reuse more general terminology). But depending on the
allocation context, the default address space of a non-pointer type is assigned
to a specific address space. This is described in
[common address space deduction rules](https://www.khronos.org/registry/SYCL/specs/sycl-2020/html/sycl-2020.html#subsec:commonAddressSpace)
section.

This is also in line with the behaviour of CUDA ([small example](https://godbolt.org/z/veqTfo9PK)).

`multi_ptr` class implementation example:

```C++
// check that SYCL mode is ON and we can use non-standard decorations
#if defined(__SYCL_DEVICE_ONLY__)
// GPU/accelerator implementation
template <typename T, address_space AS> class multi_ptr {
  // DecoratedType applies corresponding address space attribute to the type T
  // DecoratedType<T, global_space>::type == "__attribute__((opencl_global)) T"
  // See sycl/include/CL/sycl/access/access.hpp for more details
  using pointer_t = typename DecoratedType<T, AS>::type *;

  pointer_t m_Pointer;
  public:
  pointer_t get() { return m_Pointer; }
  T& operator* () { return *reinterpret_cast<T*>(m_Pointer); }
}
#else
// CPU/host implementation
template <typename T, address_space AS> class multi_ptr {
  T *m_Pointer; // regular undecorated pointer
  public:
  T *get() { return m_Pointer; }
  T& operator* () { return *m_Pointer; }
}
#endif
```

Depending on the compiler mode, `multi_ptr` will either decorate its internal
data with the address space attribute or not.

To utilize clang's existing functionality, we reuse the following OpenCL address
space attributes for pointers:

| Address space attribute                         | SYCL address_space enumeration |
| ----------------------------------------------- | ------------------------------ |
| `__attribute__((opencl_global))`                | global_space, constant_space   |
| `__attribute__((opencl_global_device))`         | global_space                   |
| `__attribute__((opencl_global_host))`           | global_space                   |
| `__attribute__((opencl_local))`                 | local_space                    |
| `__attribute__((opencl_private))`               | private_space                  |

```C++
//TODO: add support for __attribute__((opencl_global_host)) and __attribute__((opencl_global_device)).
```

## Options for Intel device compilers

SPIR-V device code can be compiled ahead of time for Intel GPUs by `ocloc` or for Intel CPUs by `opencl-aot`.
For just-in-time compilation, the upstream liboffload Level Zero plugin reads build flags from the device image and passes them to `zeModuleCreate`.
Liboffload does not currently pass these flags to an OpenCL JIT compiler.

| Option                 | Ahead of time                        | Just in time                      |
| ---------------------- | ------------------------------------ | --------------------------------- |
| `-Xintel-backend <arg>` | build flag (`ocloc -options`, `opencl-aot --bo`) | build flag recorded in the device image |
| `-Xocloc <arg>`        | `ocloc` argument                     | ignored                           |
| `-Xopencl-aot <arg>`   | `opencl-aot` argument                | ignored                           |

Each option passes exactly one argument, which is never split on whitespace.
With the default `-fgpu-rdc`, pass the options to the link command because that is when device code is finalized.
With `-fno-gpu-rdc`, pass them to the compile command instead because each translation unit's device code is finalized there.
For example, with the default RDC mode:

```console
clang++ -fsycl --offload-arch=xe-bmg-g21 a.cpp \
  -Xintel-backend -ze-opt-large-register-file -Xocloc -v
```

`-Xintel-backend` also applies to OpenMP offloading to `spirv64-intel`, except with `-fopenmp-target-jit`, where it is reported as unused because the device image is embedded as LLVM bitcode rather than packaged SPIR-V.

`--offload-arch` does not accept Intel CPUs for SYCL currently, so `-Xopencl-aot` only has an effect if an input object file contains device code for one or when invoking `clang --sycl-link` directly with an Intel CPU architecture.

## Non-relocatable device code

By default, SYCL device code is compiled in Relocatable Device Code (RDC) mode:
the device code of all translation units is linked together when the
executable or shared library is linked. With `-fno-gpu-rdc`, the device code of
each translation unit is instead compiled and finalized into device images at
compile time. The device images are embedded into the host object file, which
also registers them with the SYCL runtime, so no device code linking is done
when the program is linked.

```console
clang++ -fsycl -fno-gpu-rdc -c a.cpp b.cpp
clang++ -fsycl a.o b.o -o app
```

The `-fsycl` option passed to the link stage in the example above is needed only to
provide SYCL header paths and the SYCL runtime library for linking.

In this mode, device code can only call `SYCL_EXTERNAL` functions that are
defined in the same translation unit, and `__CLANG_RDC__` is not defined.
`-fno-gpu-rdc` is not supported with multiple SYCL offload targets currently.

## Relocatable linking

With `-r`, clang links the SYCL device code embedded in the input object files
and merges those object files into one. That object file also contains the code
that registers the device code with the SYCL runtime, so any host linker can
link it later, also from a static library.

```console
clang++ -fsycl -c a.cpp b.cpp
clang++ -fsycl -r a.o b.o -o ab.o
clang++ -c main.cpp
clang++ main.o ab.o -L<libsycl dir> -lLLVMSYCL -o app
```

Without `-fsycl`, use `--offload-link -r`. Relocatable linking is not
supported for Windows (COFF) targets. See {doc}`OffloadingDesign` for details.
