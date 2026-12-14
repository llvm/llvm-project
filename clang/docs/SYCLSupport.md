# SYCL Compiler and Runtime architecture design


## Introduction

This document describes the architecture of the SYCL compiler and runtime
library. More details are provided in
[external document](https://github.com/intel/llvm/blob/sycl/sycl/doc/design/CompilerAndRuntimeDesign.md),
which are going to be added to clang documentation in the future.

## Predefined Macros

| Macro | Description |
| --- | --- |
| `__CLANG_RDC__` | Defined when Clang is compiling code in Relocatable Device Code (RDC) mode. RDC is necessary for linking device code across translation units. It is enabled by default for SYCL, except with `--offload-arch` for an Intel GPU or an IGCA target, and can be disabled with the `-fno-gpu-rdc` compiler option. |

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

## Non-relocatable device code

By default, SYCL device code is compiled in Relocatable Device Code (RDC) mode:
the device code of all translation units is linked together when the
executable or shared library is linked. With `-fno-gpu-rdc`, or with
`--offload-arch` for an Intel GPU or an IGCA target (e.g. `xe-mtl-u`,
`xe_12.60.7`, `igca_30r` or `native`) without `-fgpu-rdc`, the device code of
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
Non-relocatable device code is not supported with multiple SYCL offload
targets currently; pass `-fgpu-rdc` to use `--offload-arch` with multiple SYCL
offload targets.

With `-fgpu-rdc`, the object file keeps the SYCL device code as LLVM IR, which
is linked when the program is linked. LLVM IR is not guaranteed to be
compatible between compiler releases, so such object files should be linked
with the same compiler release that compiled them.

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
