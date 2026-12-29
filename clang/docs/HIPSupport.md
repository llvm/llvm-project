```{raw} html
<style type="text/css">
  .none { background-color: #FFCCCC }
  .part { background-color: #FFFF99 }
  .good { background-color: #CCFF99 }
</style>
```

```{role} none
```

```{role} part
```

```{role} good
```


# HIP Support

HIP (Heterogeneous-Compute Interface for Portability) [https://github.com/ROCm/HIP](https://github.com/ROCm/HIP) is
a C++ Runtime API and Kernel Language. It enables developers to create portable applications for
offloading computation to different hardware platforms from a single source code.

## AMD GPU Support

Clang provides HIP support on AMD GPUs via the ROCm platform [https://rocm.docs.amd.com/en/latest/#](https://rocm.docs.amd.com/en/latest/#).
The ROCm runtime forms the base for HIP host APIs, while HIP device APIs are realized through HIP header
files and the ROCm device library. The Clang driver uses the HIPAMD toolchain to compile HIP device code
to AMDGPU ISA via the AMDGPU backend, or SPIR-V via the workflow outlined below.
The compiled code is then bundled and embedded in the host executables.

## Intel GPU Support

Clang provides partial HIP support on Intel GPUs using the CHIP-Star project [https://github.com/CHIP-SPV/chipStar](https://github.com/CHIP-SPV/chipStar).
CHIP-Star implements the HIP runtime over oneAPI Level Zero or OpenCL runtime. The Clang driver uses the HIPSPV
toolchain to compile HIP device code into LLVM IR, which is subsequently translated to SPIR-V via the SPIR-V
backend or the out-of-tree LLVM-SPIRV translator. The SPIR-V is then bundled and embedded into the host executables.

:::{note}
While Clang does not directly provide HIP support for NVIDIA GPUs and CPUs, these platforms are supported via other means:

- NVIDIA GPUs: HIP support is offered through the HIP project [https://github.com/ROCm/HIP](https://github.com/ROCm/HIP), which provides a header-only library for translating HIP runtime APIs into CUDA runtime APIs. The code is subsequently compiled using NVIDIA's `nvcc`.
- CPUs: HIP support is available through the HIP-CPU runtime library [https://github.com/ROCm/HIP-CPU](https://github.com/ROCm/HIP-CPU). This header-only library enables CPUs to execute unmodified HIP code.
:::

## Example Usage

To compile a HIP program, use the following command:

```shell
clang++ -c --offload-arch=gfx906 -xhip sample.cpp -o sample.o
```

The `-xhip` option indicates that the source is a HIP program. If the file has a `.hip` extension,
Clang will automatically recognize it as a HIP program:

```shell
clang++ -c --offload-arch=gfx906 sample.hip -o sample.o
```

To link a HIP program, use this command:

```shell
clang++ --hip-link --offload-arch=gfx906 sample.o -o sample
```

In the above command, the `--hip-link` flag instructs Clang to link the HIP runtime library. However,
the use of this flag is unnecessary if a HIP input file is already present in your program.

For convenience, Clang also supports compiling and linking in a single step:

```shell
clang++ --offload-arch=gfx906 -xhip sample.cpp -o sample
```

In the above commands, `gfx906` is the GPU architecture that the code is being compiled for. The supported GPU
architectures can be found in the [AMDGPU Processor Table](https://llvm.org/docs/AMDGPUUsage.html#processors).
Alternatively, you can use the `amdgpu-arch` tool that comes with Clang to list the GPU architecture on your system:

```shell
amdgpu-arch
```

You can use `--offload-arch=native` to automatically detect the GPU architectures on your system:

```shell
clang++ --offload-arch=native -xhip sample.cpp -o sample
```

## Path Setting for Dependencies

Compiling a HIP program depends on the HIP runtime and device library. The paths to the HIP runtime and device libraries
can be specified either using compiler options or environment variables. The paths can also be set through the ROCm path
if they follow the ROCm installation directory structure.

### Order of Precedence for HIP Path

1. `--hip-path` compiler option
2. `HIP_PATH` environment variable *(use with caution)*
3. `--rocm-path` compiler option
4. `ROCM_PATH` environment variable *(use with caution)*
5. Default automatic detection (relative to Clang or at the default ROCm installation location)

### Order of Precedence for Device Library Path

1. `--hip-device-lib-path` compiler option
2. `HIP_DEVICE_LIB_PATH` environment variable *(use with caution)*
3. `--rocm-path` compiler option
4. `ROCM_PATH` environment variable *(use with caution)*
5. Default automatic detection (relative to Clang or at the default ROCm installation location)

```{list-table}
:header-rows: 1

* - Compiler Option
  - Environment Variable
  - Description
  - Default Value
* - `--rocm-path=<path>`
  - `ROCM_PATH`
  - Specifies the ROCm installation path.
  - Automatic detection
* - `--hip-path=<path>`
  - `HIP_PATH`
  - Specifies the HIP runtime installation path.
  - Determined by ROCm directory structure
* - `--hip-device-lib-path=<path>`
  - `HIP_DEVICE_LIB_PATH`
  - Specifies the HIP device library installation path.
  - Determined by ROCm directory structure
```

:::{note}
We recommend using the compiler options as the primary method for specifying these paths. While the environment variables `ROCM_PATH`, `HIP_PATH`, and `HIP_DEVICE_LIB_PATH` are supported, their use can lead to implicit dependencies that might cause issues in the long run. Use them with caution.
:::

## Predefined Macros

```{list-table}
:header-rows: 1

* - Macro
  - Description
* - `__CLANG_RDC__`
  - Defined when Clang is compiling code in Relocatable Device Code (RDC)
    mode. RDC, enabled with the `-fgpu-rdc` compiler option, is necessary for
    linking device codes across translation units.
* - `__HIP__`
  - Defined when compiling with HIP language support, indicating that the code
    targets the HIP environment.
* - `__HIPCC__`
  - Alias to `__HIP__`.
* - `__HIP_DEVICE_COMPILE__`
  - Defined during device code compilation in Clang's separate compilation
    process for the host and each offloading GPU architecture.
* - `__HIP_MEMORY_SCOPE_SINGLETHREAD`
  - Represents single-thread memory scope in HIP (value is 1).
* - `__HIP_MEMORY_SCOPE_WAVEFRONT`
  - Represents wavefront memory scope in HIP (value is 2).
* - `__HIP_MEMORY_SCOPE_WORKGROUP`
  - Represents workgroup memory scope in HIP (value is 3).
* - `__HIP_MEMORY_SCOPE_CLUSTER`
  - Represents cluster memory scope in HIP (value is 6).
* - `__HIP_MEMORY_SCOPE_AGENT`
  - Represents agent memory scope in HIP (value is 4).
* - `__HIP_MEMORY_SCOPE_SYSTEM`
  - Represents system-wide memory scope in HIP (value is 5).
* - `__HIP_NO_IMAGE_SUPPORT__`
  - Defined with a value of 1 when the target device lacks support for HIP
    image functions.
* - `__HIP_NO_IMAGE_SUPPORT`
  - Alias to `__HIP_NO_IMAGE_SUPPORT__`. Deprecated.
* - `__HIP_API_PER_THREAD_DEFAULT_STREAM__`
  - Defined when the GPU default stream is set to per-thread mode.
* - `HIP_API_PER_THREAD_DEFAULT_STREAM`
  - Alias to `__HIP_API_PER_THREAD_DEFAULT_STREAM__`. Deprecated.
```

Note that some architecture specific AMDGPU macros will have default values when
used from the HIP host compilation.

## Compilation Modes

Each HIP source file contains intertwined device and host code. Depending on the chosen compilation mode by the compiler options `-fno-gpu-rdc` and `-fgpu-rdc`, these portions of code are compiled differently.

### Device Code Compilation

**\`\`-fno-gpu-rdc\`\` Mode (default)**:

- Compiles to a self-contained, fully linked offloading device binary for each offloading device architecture.
- Device code within a Translation Unit (TU) cannot call functions located in another TU.

**\`\`-fgpu-rdc\`\` Mode**:

- Compiles to a bitcode for each GPU architecture.
- For each offloading device architecture, the bitcode from different TUs are linked together to create a single offloading device binary.
- Device code in one TU can call functions located in another TU.

### Host Code Compilation

**Both Modes**:

- Compiles to a relocatable object for each TU.
- These relocatable objects are then linked together.
- Host code within a TU can call host functions and launch kernels from another TU.

## HIP Fat Binary Registration and Unregistration

When compiling HIP for AMD GPUs, Clang embeds device code into HIP "fat
binaries" and generates host-side helper functions that register these
fat binaries with the HIP runtime at program start and unregister them at
program exit. In non-RDC mode (`-fno-gpu-rdc`), each compilation unit
typically produces its own HIP fat binary: a container that holds, for every
enabled GPU architecture, a fully linked offloading device image (for example,
a GPU code object) that can be loaded directly by the HIP runtime. In RDC mode
(`-fgpu-rdc`), each compilation unit contributes device code in a relocatable
form (for example, GPU object files or LLVM IR). A later device-link step links
those relocatable inputs into fully linked device images per GPU architecture
and then packages those images into a HIP fat binary container.

Registering a HIP fat binary allows the runtime to discover the kernels and
device variables defined in that container and to associate host-side addresses
and symbols with the corresponding GPU-side entities. For example, when a
host-side kernel launch stub is called, the HIP runtime uses information
established during registration (and the fat binary handle it returned) to
identify which GPU kernel symbol to launch from which device image.

At the LLVM IR level, Clang/LLVM typically create an internal module
constructor (for example `__hip_module_ctor` or a `.hip.fatbin_reg`
function) and add it to `@llvm.global_ctors`. This constructor is called by
the C runtime before `main` and it:

- calls `__hipRegisterFatBinary` with a pointer to an internal wrapper
  object that describes the HIP fat binary;
- stores the returned handle in an internal global variable;
- calls an internal helper such as `__hip_register_globals` to register
  kernels, device variables and other metadata associated with the fat binary;
- registers a corresponding module destructor with `atexit` so it will run
  during program termination and use the stored handle to unregister the fat
  binary from the HIP runtime.

The compiler-generated wrapper object is placed in the `.hipFatBinSegment`
section. Its layout is:

```c++
struct {
  uint32_t magic;
  uint32_t version;
  void *image;
  void *reserved;
};
```

The section is an internal ABI between Clang-generated host objects, the HIP
runtime, and binary tools that need to find HIP fat binaries. Consumers may
walk the raw section contents as a packed array of wrapper records, so compiler
and instrumentation passes must preserve the wrapper object layout in the
section.

The module destructor (for example `__hip_module_dtor` or a
`.hip.fatbin_unreg` function) loads the stored handle, checks that it is
non-null, calls `__hipUnregisterFatBinary` to unregister the fat binary from
the HIP runtime, and then clears the handle. This ensures that the HIP runtime
sees each fat binary registered exactly once and that it is unregistered once
at exit, even when multiple translation units contribute HIP kernels to the
same host program.

These registration/unregistration helpers are implementation details of Clang's
HIP code generation; user code should not call `__hipRegisterFatBinary` or
`__hipUnregisterFatBinary` directly.

### Implications for HIP Application Developers

From the point of view of HIP application code, Clang and the HIP runtime
provide the following guarantees:

- Kernels and device variables defined in HIP code will be registered with the
  HIP runtime before `main` begins execution.
- Fat binaries will be unregistered via an `atexit`-registered module
  destructor after `main` returns (or after `exit` is called).

Beyond these points, the detailed ordering of fat binary registration and
unregistration relative to user-defined global constructors, destructors and
other `atexit` handlers is not specified and should not be relied upon.
Applications should avoid depending on HIP kernels or device variables being
usable from global constructors or destructors, and instead perform HIP
initialization and teardown that touches device state in `main` (or in
functions called from `main`).

### Implications for HIP Runtime Developers

HIP runtime implementations that are linked with Clang-generated host code
must handle registration and unregistration in the presence of uncertain
global ctor/dtor ordering:

- `__hipRegisterFatBinary` must accept a pointer to the compiler-generated
  wrapper object and return an opaque handle that remains valid for as long as
  the fat binary may be used.
- `__hipUnregisterFatBinary` must accept the handle previously returned by
  `__hipRegisterFatBinary` and perform any necessary cleanup. It may be
  called late in process teardown, after other parts of the runtime have
  started shutting down, so it should be robust in the presence of partially
  torn-down state.
- Runtimes should use appropriate synchronization and guards so that fat
  binary registration does not observe uninitialized resources and
  unregistration does not release resources that are still required by other
  runtime components. In particular, registration and unregistration routines
  should be written to be safe under repeated calls and in the presence of
  concurrent or overlapping initialization/teardown logic.

## Syntax Difference with CUDA

Clang's front end, used for both CUDA and HIP programming models, shares the same parsing and semantic analysis mechanisms. This includes the resolution of overloads concerning device and host functions. While there exists a comprehensive documentation on the syntax differences between Clang and NVCC for CUDA at [Dialect Differences Between Clang and NVCC](https://llvm.org/docs/CompileCudaWithLLVM.html#dialect-differences-between-clang-and-nvcc), it is important to note that these differences also apply to HIP code compilation.

### Predefined Macros for Differentiation

To facilitate differentiation between HIP and CUDA code, as well as between device and host compilations within HIP, Clang defines specific macros:

- `__HIP__` : This macro is defined only when compiling HIP code. It can be used to conditionally compile code specific to HIP, enabling developers to write portable code that can be compiled for both CUDA and HIP.
- `__HIP_DEVICE_COMPILE__` : Defined exclusively during HIP device compilation, this macro allows for conditional compilation of device-specific code. It provides a mechanism to segregate device and host code, ensuring that each can be optimized for their respective execution environments.

## Function Pointers Support

Function pointers' support varies with the usage mode in Clang with HIP. The following table provides an overview of the support status across different use-cases and modes.

| Use Case                                 | `-fno-gpu-rdc` Mode (default) | `-fgpu-rdc` Mode |
| ---------------------------------------- | ----------------------------- | ---------------- |
| Defined and used in the same TU          | Supported                     | Supported        |
| Defined in one TU and used in another TU | Not Supported                | Supported        |

In the `-fno-gpu-rdc` mode, the compiler calculates the resource usage of kernels based only on functions present within the same TU. This mode does not support the use of function pointers defined in a different TU due to the possibility of incorrect resource usage calculations, leading to undefined behavior.

On the other hand, the `-fgpu-rdc` mode allows the definition and use of function pointers across different TUs, as resource usage calculations can accommodate functions from disparate TUs.

## Virtual Function Support

In Clang with HIP, support for calling virtual functions of an object in device or host code is contingent on where the object is constructed.

- **Constructed in Device Code**: Virtual functions of an object can be called in device code on a specific offloading device if the object is constructed in device code on an offloading device with the same architecture.
- **Constructed in Host Code**: Virtual functions of an object can be called in host code if the object is constructed in host code.

In other scenarios, calling virtual functions is not allowed.

### Explanation

An object constructed on the device side contains a pointer to the virtual function table on the device side, which is not accessible in host code, and vice versa. Thus, trying to invoke virtual functions from a context different from where the object was constructed will be disallowed because the appropriate virtual table cannot be accessed. The virtual function tables for offloading devices with different architectures are different, therefore trying to invoke virtual functions from an offloading device with a different architecture than where the object is constructed is also disallowed.

### Example Usage

```c++
class Base {
public:
   __device__ virtual void virtualFunction() {
      // Base virtual function implementation
   }
};

class Derived : public Base {
public:
   __device__ void virtualFunction() override {
      // Derived virtual function implementation
   }
};

__global__ void kernel() {
   Derived obj;
   Base* basePtr = &obj;
   basePtr->virtualFunction(); // Allowed since obj is constructed in device code
}
```

## Alias Attribute Support

Clang supports alias attributes in HIP code, allowing creation of alternative names for functions and variables.
: - Aliases work with `__host__`, `__device__`, and `__host__ __device__` functions and variables.
  - The alias attribute uses the syntax `__attribute__((alias("target_name")))`. Both weak and strong aliases are supported.
  - Outside of `extern "C"`, the alias target must use the mangled name of the aliasee
  - The alias is only emitted if the aliasee is emitted on the same side (ie \_\_host\_\_ or \_\_device\_\_), otherwise it is ignored.

### Example Usage

```c++
extern "C" {
  // Host function alias
  int __HostFunc(void) { return 0; }
  int HostFunc(void) __attribute__((weak, alias("__HostFunc")));

  // Device function alias
  __device__ int __DeviceFunc(void) { return 1; }
  __device__ int DeviceFunc(void) __attribute__((weak, alias("__DeviceFunc")));

  // Host-device function alias
  __host__ __device__ int __BothFunc(void) { return 2; }
  __host__ __device__ int BothFunc(void) __attribute__((alias("__BothFunc")));

  // Variable alias
  int __host_var = 3;
  extern int __attribute__((weak, alias("__host_var"))) host_var;
}
// Mangled / overload alias
__host__ __device__ float __Four(float f) { return 2.0f * f; }
__host__ __device__ int Four(void) __attribute__((weak, alias("_Z6__Fourv")));
__host__ __device__ float Four(float f) __attribute__((weak, alias("_Z6__Fourf")));
```

## Managed Variables

Clang currently implements the following diagnostics involving
`__managed__` variables:

- No dynamic initialization. Only constant initialization is permitted:

  ```c++
  struct A {
    int a;
    A() { a = 1; }
  };

  __managed__ A a; // error: dynamic initialization is not supported

  ```

- The address of a managed variable is not a constant expression:

  ```c++
  __managed__ int x;

  void foo() {
    static constexpr auto a = &x; // error: constexpr variable 'a' must be
                                  // initialized by a constant expression
  }
  ```

- Managed variables shall not be used in the initializer of a static/thread-local object,
  because that initialization may run before the HIP runtime has registered the
  managed variable, leaving its address null.
  Clang can diagnose direct uses of a managed variable within an initializer;
  however, it will not follow function calls, constructors,
  destructors, function pointers, or definitions in other translation units,
  i.e. even if a managed variable is used there, an error won't be emitted.
  Accessing a managed variable during static or thread-local initialization or
  destruction is still undefined behavior, even if Clang does not emit a
  diagnostic. Example:

  ```c++
  __managed__ int x;

  int *hostglob = &x;             // error: invalid use of a __managed__ variable

  int *getX() {
    return &x;
  }
  int *p = getX();                // No error emitted.
  ```

A managed variable is accessible from both host and device and its host and
device initializers must be consistent; otherwise the behavior is undefined.
A managed variable is emitted as an undefined global symbol in the device binary
and is registered with the HIP runtime by `__hipRegisterManagedVar` function
call during device module loading. Clang replaces device accesses to
a managed variable with loads from a pointer to a chunk of managed memory
allocated by the HIP runtime.

## C++17 Class Template Argument Deduction (CTAD) Support

Clang supports C++17 Class Template Argument Deduction (CTAD) in both host and
device code for HIP. This allows you to omit template arguments when creating
class template instances, letting the compiler deduce them from constructor
arguments.

```c++
#include <tuple>

__host__ __device__ void func() {
  std::tuple<int, int> t = std::tuple(1, 1);
}
```

In the above example, `std::tuple(1, 1)` automatically deduces the type to be
`std::tuple<int, int>`.

### Deduction Guides

User-defined deduction guides are also supported. Since deduction guides are not
executable code and only participate in type deduction, they semantically behave
as `__host__ __device__`. This ensures they are available for deduction in both
host and device contexts, and CTAD continues to respect any constraints on the
corresponding constructors in the usual C++ way.

```c++
template <typename T>
struct MyType {
  T value;
  __device__ MyType(T v) : value(v) {}
};

MyType(float) -> MyType<double>;

__device__ void deviceFunc() {
  MyType m(1.0f); // Deduces MyType<double>
}
```

:::{note}
Explicit HIP target attributes such as `__host__` or `__device__`
are currently only permitted on deduction guides when both are present
(`__host__ __device__`). This usage is deprecated and will be rejected
in a future version of Clang; prefer omitting HIP target attributes on
deduction guides entirely. Clang treats all deduction guides as if they
were `__host__ __device__`, so `__host__`-only, `__device__`-only,
or `__global__` deduction guides are rejected as ill-formed.
:::

## Host and Device Attributes of Default Destructors

If a default destructor does not have explicit host or device attributes,
clang infers these attributes based on the destructors of its data members
and base classes. If any conflicts are detected among these destructors,
clang diagnoses the issue. Otherwise, clang adds an implicit host or device
attribute according to whether the data members's and base classes's
destructors can execute on the host or device side.

For explicit template classes with virtual destructors, which must be emitted,
the inference adopts a conservative approach. In this case, implicit host or
device attributes from member and base class destructors are ignored. This
precaution is necessary because, although a constexpr destructor carries
implicit host or device attributes, a constexpr function may call a
non-constexpr function, which is by default a host function.

Users can override the inferred host and device attributes of default
destructors by adding explicit host and device attributes to them.

## Deleted Functions

A function declared with `= delete` and no explicit or inferred execution
space participates in overload resolution on both the host and the device.
A deleted function with an explicit or inferred execution space follows the
usual target rules. A call that selects a deleted function is ill-formed.

For example, consider these overloads.

```cpp
__device__ int pick(long);
int pick(long long) = delete;

__device__ void test() {
  pick(0L);  // Calls pick(long).
  pick(0);   // Ambiguous. Both conversions have the same rank.
  pick(0LL); // Ill-formed. The exact match is deleted.
}
```

The call to `pick(0)` is ambiguous even in ordinary C++ without any host or
device attributes. As the [C++20 working draft][n4861] explains in
[over.best.ics]p2, overload resolution ignores whether a function is deleted
when comparing implicit conversion sequences.

The literal `0` has type `int`. Its conversions to `long` and `long long`
are both integral conversions of the same rank
([over.ics.scs]p3 and [over.ics.rank]p4). Neither overload is a better
match, so `pick(0)` is ambiguous. A call refers to a deleted overload only
if overload resolution selects it, as in `pick(0LL)` ([dcl.fct.def.delete]p2).

[n4861]: https://www.open-std.org/jtc1/sc22/wg21/docs/papers/2020/n4861.pdf

Clang preserves this ambiguity in HIP and CUDA. When two overloads with
different signatures are otherwise equally good and one is a deletion
without an explicit or inferred execution space, the execution space does
not break the tie.

The same rule applies when ordinary lookup and argument-dependent lookup
(ADL) find functions in different namespaces, even if their parameter types
are identical.

```cpp
namespace N {
struct X {};
__device__ void f(X);
}

void f(N::X) = delete;

__device__ void probe(N::X x) {
  f(x); // Ambiguous. Ordinary lookup finds ::f and ADL finds N::f.
}
```

Clang and NVCC 13.0 both diagnose the ambiguous calls above. If the deleted
overload is marked `__host__`, Clang excludes it for the device-only caller.
NVCC 13.0 still considers it during overload resolution.

### Matching declarations

Clang uses the host signature to match a deleted function declaration
when no execution space is specified or inferred. For example, after
`int f(int) = delete;`, consider each of these declarations separately.

| Subsequent declaration | Effect in Clang |
| --- | --- |
| `int f(int);` | Redeclares the deleted function. |
| `__host__ int f(int);` | Redeclares the deleted function. Clang ignores the added attribute with a warning. |
| `__device__ int f(int);` | Declares a separate device overload. |
| `__host__ __device__ int f(int);` | Conflicts with the host declaration. |

When lookup finds separate host and device versions of the same signature
in the same scope, Clang still applies the usual target preference. In the
third case, a device call to `f(0)` selects the device overload. NVCC 13.0
treats the two declarations as a single host/device function and diagnoses
a call to the deleted function.

An unannotated redeclaration of an explicitly host-only deletion keeps
its host target. Importing functions from unrelated namespaces or
sibling bases into one scope does not turn them into target variants.
Static and nonstatic members also remain distinct for this tie-break.

Clang preserves any execution space it infers independently of `= delete`.
For example, Clang infers both `__host__` and `__device__` for
`constexpr int g(int) = delete;` by default. NVCC 13.0 treats this
declaration as host-only.

### Inherited members

A derived class can import a base class's overloads and delete one of them.

```cpp
struct Base {
  void f(int);
  void f(double);
};

struct Derived : Base {
  using Base::f;
  void f(int) = delete;
};

void host(Derived &d) {
  d.f(0.5); // Calls Base::f(double).
  d.f(0);   // Ill-formed because Derived::f(int) is deleted.
}
```

The deleted `f(int)` hides the matching host member introduced by `using`.
The overload taking `double` remains visible. If the base supplies separate
host and device versions of `f(int)`, the deletion hides the host version.
A device call can still select the device version.

If `Base::f(int)` is instead a single `__host__ __device__` function, the
declaration `void f(int) = delete;` hides it on both sides. Adding
`__host__` to the deleted declaration in `Derived` lets a device call to
`d.f(0)` select `Base::f(int)` in Clang. NVCC 13.0 diagnoses a call to
the deleted member in both cases.

A matching host/device member in a derived class also hides a bare deleted
base member imported by `using`. For virtual overriding, a deleted member
without an explicit or inferred execution space can override a host or
host/device virtual. The usual C++ restriction on deleted overrides still
applies. In particular, a deleted function cannot override a non-deleted one.

A class-specific deallocation function keeps its usual execution-space
rules. A device `delete` expression can select a bare deleted
`operator delete(void *)`, in which case it is ill-formed. It ignores an
explicitly host-only unsized deallocation function and can select a sized
device overload.

### Deleted overloads in constraints

A library can use a deleted overload to decide which implementation to call.
In this C++20 example, argument-dependent lookup finds the generic
`iter_swap` declared in the iterator's namespace.

```cpp
namespace iterators {
struct Iter {};
template <class I> __host__ __device__ void iter_swap(I, I);
}

namespace algorithm {
template <class I> void iter_swap(I, I) = delete;

template <class I> __device__ constexpr bool has_custom_swap() {
  return requires(I a, I b) { iter_swap(a, b); };
}
}

__device__ void check_swap() {
  static_assert(!algorithm::has_custom_swap<iterators::Iter>());
}
```

The two templates are equally good matches, so the requirement is false and
the algorithm can use its fallback. A more specific overload supplied by the
iterator can still win.

A range view can use a similar check to accept an lvalue and reject an
rvalue or a wrapper convertible to both reference types.

```cpp
struct Range {};
struct Wrapper {
  __host__ __device__ operator Range &() const;
  __host__ __device__ operator Range &&() const;
};

struct Bind {
  __host__ __device__ static void from(Range &);
  static void from(Range &&) = delete;
};

template <class T> __device__ constexpr bool can_bind() {
  return requires(T &&x) { Bind::from(static_cast<T &&>(x)); };
}

__device__ void check_binding() {
  static_assert(can_bind<Range &>());
  static_assert(!can_bind<Range>());
  static_assert(!can_bind<Wrapper>());
}
```

An rvalue selects the deleted overload. The wrapper makes the call ambiguous.
Both requirements are false on the device.

## Deferred Diagnostics

In HIP (and CUDA), a `__host__ __device__` function can be called from both
host and device code. Certain operations may not be valid on one side (e.g.,
calling a host-only function from device code, or referencing a device-only
function from host code). However, a `__host__ __device__` function
containing such operations is only ill-formed if the function is actually
reachable from a caller where the operation cannot be emitted.

Clang handles this through *deferred diagnostics*: errors and warnings in
`__host__ __device__` functions are recorded during parsing but not emitted
immediately. They are only emitted when a function whose linkage guarantees
IR emission (e.g., a kernel, or an externally visible `__host__` or
`__device__` function) directly or indirectly calls the
`__host__ __device__` function containing the invalid operation.

### HD-Promoted Functions

An *HD-promoted function* is a function that is implicitly or explicitly
`__host__ __device__` and is only emitted because a caller requires it —
it does not have standalone linkage that guarantees emission. HD-promoted
functions are the primary source of deferred diagnostics.

Common examples of HD-promoted functions:

- Lambdas without explicit `__host__` or `__device__` attributes
- `inline __host__ __device__` helper functions
- `__host__ __device__` template instantiations

When an HD-promoted function contains operations that are not valid on the
caller's side, clang emits the deferred diagnostics along with notes showing
how the function was reached.

#### Example

```c++
__host__ void host_only();

// This lambda is implicitly __host__ __device__. It is HD-promoted
// when called from a __device__ function.
__device__ auto lambda = [] {
  host_only();  // error: only emitted if lambda is used from device code
};

__device__ void df1() {
  lambda();  // triggers deferred diagnostic for lambda
}

__device__ void df2() {
  lambda();  // same lambda, same error — not duplicated
}
```

Clang emits the error once and lists all device callers:

```text
error: reference to __host__ function 'host_only' in __host__ __device__ function
  note: 'host_only' declared here
  note: called by 'df1'
  note: called by 'df2'
```

#### Call Chain Notes

When an HD-promoted function is reached through a chain of intermediate
functions, clang shows the full call chain. The first note in each chain uses
"called by" and subsequent notes use "which is called by":

```text
error: reference to __host__ function 'host_only' in __host__ __device__ function
  note: called by 'helper1'
  note: which is called by 'device_func1'
  note: called by 'helper2'
  note: which is called by 'device_func2'
```

Each "called by" starts a new chain, and "which is called by" continues it.
This makes it clear which device function ultimately forced the code into
device context.

## C++ Standard Parallelism Offload Support: Compiler And Runtime

## Introduction

This section describes the implementation of support for offloading the
execution of standard C++ algorithms to accelerators that can be targeted via
HIP. Furthermore, it enumerates restrictions on user defined code, as well as
the interactions with runtimes.

## Algorithm Offload: What, Why, Where

C++17 introduced overloads
[for most algorithms in the standard library](https://www.open-std.org/jtc1/sc22/wg21/docs/papers/2016/p0024r2.html)
which allow the user to specify a desired
[execution policy](https://en.cppreference.com/w/cpp/algorithm#Execution_policies).
The [parallel_unsequenced_policy](https://en.cppreference.com/w/cpp/algorithm/execution_policy_tag_t)
maps relatively well to the execution model of AMD GPUs. This, coupled with the
the availability and maturity of GPU accelerated algorithm libraries that
implement most / all corresponding algorithms in the standard library
(e.g. [rocThrust](https://github.com/ROCm/rocm-libraries/tree/develop/projects/rocthrust)), makes
it feasible to provide seamless accelerator offload for supported algorithms,
when an accelerated version exists. Thus, it becomes possible to easily access
the computational resources of an AMD accelerator, via a well specified,
familiar, algorithmic interface, without having to delve into low-level hardware
specific details. Putting it all together:

- **What**: standard library algorithms, when invoked with the
  `parallel_unsequenced_policy`
- **Why**: democratise AMDGPU accelerator programming, without loss of user
  familiarity
- **Where**: only AMDGPU accelerators targeted by Clang/LLVM via HIP

## Small Example

Given the following C++ code:

```C++
bool has_the_answer(const std::vector<int>& v) {
  return std::find(std::execution::par_unseq, std::cbegin(v), std::cend(v), 42) != std::cend(v);
}
```

if Clang is invoked with the `--hipstdpar --offload-arch=foo` flags, the call
to `find` will be offloaded to an accelerator that is part of the `foo`
target family. If either `foo` or its runtime environment do not support
transparent on-demand paging (such as e.g. that provided in Linux via
[HMM](https://docs.kernel.org/mm/hmm.html)), it is necessary to also include
the `--hipstdpar-interpose-alloc` flag. If the accelerator specific algorithm
library `foo` uses doesn't have an implementation of a particular algorithm,
execution seamlessly falls back to the host CPU. It is legal to specify multiple
`--offload-arch`s. All the flags we introduce, as well as a thorough view of
various restrictions an their implementations, will be provided below.

## Implementation - General View

We built support for Algorithm Offload support atop the pre-existing HIP
infrastructure. More specifically, when one requests offload via `--hipstdpar`,
compilation is switched to HIP compilation, as if `-x hip` was specified.
Similarly, linking is also switched to HIP linking, as if `--hip-link` was
specified. Note that these are implicit, and one should not assume that any
interop with HIP specific language constructs is available e.g. `__device__`
annotations are neither necessary nor guaranteed to work.

Since there are no language restriction mechanisms in place, it is necessary to
relax HIP language specific semantic checks performed by the FE; they would
identify otherwise valid, offloadable code, as invalid HIP code. Given that we
know that the user intended only for certain algorithms to be offloaded, and
encoded this by specifying the `parallel_unsequenced_policy`, we rely on a
pass over IR to clean up any and all code that was not "meant" for offload. If
requested, allocation interposition is also handled via a separate pass over IR.

To interface with the client HIP runtime, and to forward offloaded algorithm
invocations to the corresponding accelerator specific library implementation, an
implementation detail forwarding header is implicitly included by the driver,
when compiling with `--hipstdpar`. In what follows, we will delve into each
component that contributes to implementing Algorithm Offload support.

## Implementation - Driver

We augment the `clang` driver with the following flags:

- `--hipstdpar` enables algorithm offload, which depending on phase, has the
  following effects:

  - when compiling:

    - `-x hip` gets prepended to enable HIP support;
    - the `AMDGPUToolchain` component checks for the `hipstdpar_lib.hpp`
      forwarding header,
      [rocThrust](https://rocm.docs.amd.com/projects/rocThrust/en/latest/) and
      [rocPrim](https://rocm.docs.amd.com/projects/rocPRIM/en/latest/) in
      their canonical locations, which can be overriden via flags found below;
      if all are found, the forwarding header gets implicitly included,
      otherwise an error listing the missing component is generated;
    - the `LangOpts.HIPStdPar` member is set.

  - when linking:

    - `--hip-link` and `-frtlib-add-rpath` gets appended to enable HIP
      support.

- `--hipstdpar-interpose-alloc` enables the interposition of standard
  allocation / deallocation functions with accelerator aware equivalents; the
  `LangOpts.HIPStdParInterposeAlloc` member is set;

- `--hipstdpar-path=` specifies a non-canonical path for the forwarding
  header; it must point to the folder where the header is located and not to the
  header itself;

- `--hipstdpar-thrust-path=` specifies a non-canonical path for
  [rocThrust](https://rocm.docs.amd.com/projects/rocThrust/en/latest/); it
  must point to the folder where the library is installed / built under a
  `/thrust` subfolder;

- `--hipstdpar-prim-path=` specifies a non-canonical path for
  [rocPrim](https://rocm.docs.amd.com/projects/rocPRIM/en/latest/); it must
  point to the folder where the library is installed / built under a
  `/rocprim` subfolder;

The [--offload-arch](https://llvm.org/docs/AMDGPUUsage.html#amdgpu-processors)
flag can be used to specify the accelerator for which offload code is to be
generated.

## Implementation - Front-End

When `LangOpts.HIPStdPar` is set, we relax some of the HIP language specific
`Sema` checks to account for the fact that we want to consume pure unannotated
C++ code:

1. `__device__` / `__host__ __device__` functions (which would originate in
   the accelerator specific algorithm library) are allowed to call implicitly
   `__host__` functions;
2. `__global__` functions (which would originate in the accelerator specific
   algorithm library) are allowed to call implicitly `__host__` functions;
3. resolving `__builtin` availability is deferred, because it is possible that
   a `__builtin` that is unavailable on the target accelerator is not
   reachable from any offloaded algorithm, and thus will be safely removed in
   the middle-end;
4. ASM parsing / checking is deferred, because it is possible that an ASM block
   that e.g. uses some constraints that are incompatible with the target
   accelerator is not reachable from any offloaded algorithm, and thus will be
   safely removed in the middle-end.

`CodeGen` is similarly relaxed, with implicitly `__host__` functions being
emitted as well. Because CUDA device code generation otherwise discards the
exception-handling representation of a C++ `try` statement, HIPStdPar emits an
unsupported-operation marker that is diagnosed later only if the containing
function is reachable from an accelerator kernel.

## Implementation - Middle-End

We add two `opt` passes:

1. `HipStdParAcceleratorCodeSelectionPass`

   - For all kernels in a `Module`, compute reachability, where a function
     `F` is reachable from a kernel `K` if and only if there exists a direct
     call-chain rooted in `F` that includes `K`;
   - Diagnose unsupported constructs, including C++ exception handling, when
     they are reachable from a kernel;
   - Remove all functions that are not reachable from kernels;
   - This pass is only run when compiling for the accelerator.

The first pass assumes that the only code that the user intended to offload was
that which was directly or transitively invocable as part of an algorithm
execution. It also assumes that an accelerator aware algorithm implementation
would rely on accelerator specific special functions (kernels), and that these
effectively constitute the only roots for accelerator execution graphs. Both of
these assumptions are based on observing how widespread accelerators,
such as GPUs, work.

1. `HipStdParAllocationInterpositionPass`

   - Iterate through all functions in a `Module`, and replace standard
     allocation / deallocation functions with accelerator-aware equivalents,
     based on a pre-established table; the list of functions that can be
     interposed is available
     [here](https://github.com/ROCm/roc-stdpar#allocation--deallocation-interposition-status);
   - This is only run when compiling for the host.

The second pass is optional.

## Implementation - Forwarding Header

The forwarding header implements two pieces of functionality:

1. It forwards algorithms to a target accelerator, which is done by relying on
   C++ language rules around overloading:

   - overloads taking an explicit argument of type
     `parallel_unsequenced_policy` are introduced into the `std` namespace;
   - these will get preferentially selected versus the master template;
   - the body forwards to the equivalent algorithm from the accelerator specific
     library

2. It provides allocation / deallocation functions that are equivalent to the
   standard ones, but obtain memory by invoking
   [hipMallocManaged](https://rocm.docs.amd.com/projects/HIP/en/latest/.doxygen/docBin/html/group___memory_m.html#gab8cfa0e292193fa37e0cc2e4911fa90a)
   and release it via [hipFree](https://rocm.docs.amd.com/projects/HIP/en/latest/.doxygen/docBin/html/group___memory.html#ga740d08da65cae1441ba32f8fedb863d1).

## Predefined Macros

```{list-table}
:header-rows: 1

* - Macro
  - Description
* - `__HIPSTDPAR__`
  - Defined when Clang is compiling code in algorithm offload mode, enabled
    with the `--hipstdpar` compiler option.
* - `__HIPSTDPAR_INTERPOSE_ALLOC__` / `__HIPSTDPAR_INTERPOSE_ALLOC_V1__`
  - Defined only when compiling in algorithm offload mode, when the user
    enables interposition mode with the `--hipstdpar-interpose-alloc` compiler
    option, indicating that all dynamic memory allocation / deallocation
    functions should be replaced with accelerator aware variants.
```

## Restrictions

We define two modes in which runtime execution can occur:

1. **HMM Mode** - this assumes that the
   [HMM](https://docs.kernel.org/mm/hmm.html) subsystem of the Linux kernel
   is used to provide transparent on-demand paging i.e. memory obtained from a
   system / OS allocator such as via a call to `malloc` or `operator new` is
   directly accessible to the accelerator and it follows the C++ memory model;
2. **Interposition Mode** - this is a fallback mode for cases where transparent
   on-demand paging is unavailable (e.g. in the Windows OS), which means that
   memory must be allocated via an accelerator aware mechanism, and system
   allocated memory is inaccessible for the accelerator.

The following restrictions imposed on user code apply to both modes:

1. Pointers to function, and all associated features, such as e.g. dynamic
   polymorphism, cannot be used (directly or transitively) by the user provided
   callable passed to an algorithm invocation;
2. `static` (except for program-wide unique ones) / `thread` storage
   duration variables cannot be used (directly or transitively) in name by the
   user provided callable;
3. User code must be compiled in `-fgpu-rdc` mode in order for global /
   namespace scope variables / program-wide unique `static` storage duration
   variables to be usable in name by the user provided callable;
4. Only algorithms that are invoked with the `parallel_unsequenced_policy` are
   candidates for offload;
5. Only algorithms that are invoked with iterator arguments that model
   [random_access_iterator](https://en.cppreference.com/w/cpp/iterator/random_access_iterator)
   are candidates for offload;
6. [Exceptions](https://en.cppreference.com/w/cpp/language/exceptions) cannot
   be used by the user provided callable;
7. Dynamic memory allocation (e.g. `operator new`) cannot be used by the user
   provided callable;
8. Selective offload is not possible i.e. it is not possible to indicate that
   only some algorithms invoked with the `parallel_unsequenced_policy` are to
   be executed on the accelerator.

In addition to the above, using **Interposition Mode** imposes the following
additional restrictions:

1. All code that is expected to interoperate has to be recompiled with the
   `--hipstdpar-interpose-alloc` flag i.e. it is not safe to compose libraries
   that have been independently compiled;

## Current Support

At the moment, C++ Standard Parallelism Offload is only available for AMD GPUs,
when the [ROCm](https://rocm.docs.amd.com/en/latest/) stack is used, on the
Linux operating system. Support is synthesised in the following table:

| [Processor](https://llvm.org/docs/AMDGPUUsage.html#amdgpu-processors) | HMM Mode | Interposition Mode |
| ---------------------------------------------------------------------- | -------- | ------------------ |
| GCN GFX9 (Vega)                                                        | YES      | YES                |
| GCN GFX10.1 (RDNA 1)                                                   | *NO*     | YES                |
| GCN GFX10.3 (RDNA 2)                                                   | *NO*     | YES                |
| GCN GFX11 (RDNA 3)                                                     | *NO*     | YES                |
| GCN GFX12 (RDNA 4)                                                     | *NO*     | YES                |

The minimum Linux kernel version for running in HMM mode is 6.4.

The forwarding header is packaged by
[ROCm](https://rocm.docs.amd.com/en/latest/), and is obtainable by installing
the `hipstdpar` packege. The list algorithms that can be offloaded is available
[here](https://github.com/ROCm/roc-stdpar#algorithm-support-status). More
details are available via the dedicated blog
[https://rocm.blogs.amd.com/software-tools-optimization/hipstdpar/README.html](https://rocm.blogs.amd.com/software-tools-optimization/hipstdpar/README.html).

### HIP Specific Elements

1. There is no defined interop with the
   [HIP kernel language](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/kernel_language.html);
   whilst things like using `__device__` annotations might accidentally "work",
   they are not guaranteed to, and thus cannot be relied upon by user code;

   - A consequence of the above is that both bitcode linking and linking
     relocatable object files will "work", but it is not guaranteed to remain
     working or actively tested at the moment; this restriction might be relaxed
     in the future.

2. Combining explicit HIP, CUDA or OpenMP Offload compilation with
   `--hipstdpar` based offloading is not allowed or supported in any way.

3. There is no way to target different accelerators via a standard algorithm
   invocation ([this might be addressed in future C++ standards](https://www.open-std.org/jtc1/sc22/wg21/docs/papers/2023/p2500r1.html));
   an unsafe (per the point above) way of achieving this is to spawn new threads
   and invoke the [hipSetDevice](https://rocm.docs.amd.com/projects/HIP/en/latest/.doxygen/docBin/html/group___device.html#ga43c1e7f15925eeb762195ccb5e063eae)
   interface e.g.:

   ```c++
   int accelerator_0 = ...;
   int accelerator_1 = ...;

   bool multiple_accelerators(const std::vector<int>& u, const std::vector<int>& v) {
     std::atomic<unsigned int> r{0u};

     thread t0{[&]() {
       hipSetDevice(accelerator_0);

       r += std::count(std::execution::par_unseq, std::cbegin(u), std::cend(u), 42);
     }};
     thread t1{[&]() {
       hitSetDevice(accelerator_1);

       r += std::count(std::execution::par_unseq, std::cbegin(v), std::cend(v), 314152)
     }};

     t0.join();
     t1.join();

     return r;
   }
   ```

   Note that this is a temporary, unsafe workaround for a deficiency in the C++
   Standard.

## Open Questions / Future Developments

1. The restriction on the use of `static` / `thread` storage duration
   variables in offloaded algorithms might be lifted;
2. The restriction on the use of dynamic memory allocation in offloaded
   algorithms will be lifted in the future.
3. The restriction on the use of pointers to function, and associated features
   such as dynamic polymorphism might be lifted in the future, when running in
   **HMM Mode**;
4. Offload support might be extended to cases where the `parallel_policy` is
   used for some or all targets.

## Profile-Guided Optimization for Device Code

Clang supports IR-level profile-guided optimization (PGO) for HIP device
code on AMD GPUs. `-fprofile-generate` instruments both host and
device code; running the instrumented binary writes separate host and
device raw profiles, which are merged independently and consumed by a
second build that passes the appropriate profile to each side.

### Prerequisites

The toolchain must be built with the AMDGPU profile runtime enabled,
which requires building `compiler-rt` for the `amdgcn-amd-amdhsa`
target via the runtimes build. A minimal CMake configuration is:

```console
$ cmake <llvm-project>/llvm \
    -DLLVM_ENABLE_PROJECTS='clang;lld' \
    -DLLVM_ENABLE_RUNTIMES=compiler-rt \
    -DLLVM_RUNTIME_TARGETS='default;amdgcn-amd-amdhsa' \
    -DRUNTIMES_amdgcn-amd-amdhsa_CACHE_FILES=<llvm-project>/compiler-rt/cmake/caches/AMDGPU.cmake \
    -DRUNTIMES_amdgcn-amd-amdhsa_LLVM_ENABLE_RUNTIMES='compiler-rt;libc' \
    -DRUNTIMES_amdgcn-amd-amdhsa_RUNTIMES_USE_LIBC=llvm-libc
```

`COMPILER_RT_BUILD_PROFILE_ROCM` controls building the host-side
ROCm/HIP device profile collection runtime, `clang_rt.profile_rocm`.
It is on by default for normal Linux and Windows compiler-rt builds,
and off for bare-metal profile builds; leave it enabled.
`RUNTIMES_USE_LIBC=llvm-libc` is required so the amdgcn profile
compile picks up LLVM-libc's `-isystem` / `-nostdlibinc` headers.

### Generate phase

The driver forwards `-fprofile-generate` to the device compiler and
links the device profile runtime into the embedded device image.

```console
$ clang++ -x hip demo.hip \
    --offload-arch=gfx1100 --offload-arch=gfx1101 \
    -fprofile-generate=pgo_data \
    -o demo.instr

$ ./demo.instr
```

When the instrumented binary exits, the runtime writes raw profile
files into `pgo_data/`. Host profiles use the standard LLVM profile
filename; device profiles use the same filename with the GPU
architecture name prepended to the basename, so each
`--offload-arch=` value produces its own set of device files. The
usual `LLVM_PROFILE_FILE` substitutions (`%p` for process ID,
`%m` for binary signature, etc.) apply to both, so multi-process
runs do not need a separate device-side naming scheme.

Merge the host profile and each device architecture's profile
separately:

```console
$ llvm-profdata merge -o host.profdata           pgo_data/default_*.profraw
$ llvm-profdata merge -o device.gfx1100.profdata pgo_data/gfx1100*.profraw
$ llvm-profdata merge -o device.gfx1101.profdata pgo_data/gfx1101*.profraw
```

### Use phase

Host and device compilations consume different profiles, and each GPU
architecture consumes its own. `-Xarch_host` selects the host
profile and `-Xarch_<gpu-arch>` selects the per-architecture device
profile:

```console
$ clang++ -x hip demo.hip \
    --offload-arch=gfx1100 --offload-arch=gfx1101 \
    -Xarch_host    -fprofile-use=host.profdata \
    -Xarch_gfx1100 -fprofile-use=device.gfx1100.profdata \
    -Xarch_gfx1101 -fprofile-use=device.gfx1101.profdata \
    -o demo
```

For a single-arch build, `-Xarch_device` is a convenient shorthand
that applies the same profile to every offload architecture:

```console
$ clang++ -x hip demo.hip --offload-arch=gfx1101 \
    -Xarch_host   -fprofile-use=host.profdata \
    -Xarch_device -fprofile-use=device.gfx1101.profdata \
    -o demo
```

### Block uniformity profiles

On AMDGPU targets, device PGO also records a per-block uniformity
signal. For each instrumented block, the profile records whether the
block is usually entered with all lanes in the wave active. During the
use phase, Clang attaches this information to the corresponding IR
terminators as `!block.uniformity.profile` metadata, which lets later
AMDGPU code generation distinguish blocks that are usually uniform from
blocks that are divergent.

No extra driver option is needed; use the same generate, merge, and use
commands shown above. `llvm-profdata show --counts` prints the
uniformity information when it is present:

```text
Block uniformity: [U, U, D, U]
```

`U` means the block was classified as uniform, and `D` means it was
classified as divergent. Profiles produced by older toolchains or by
targets that do not emit this data can still be used for ordinary PGO,
but they do not provide block-uniformity guidance.

### Notes

- The instrumented build is slower than a normal build; only the use
  phase produces the optimized binary intended for deployment.
- Set `LLVM_PROFILE_VERBOSE=1` to print runtime diagnostics for
  profile file creation and device profile collection.

## Source-Based Code Coverage for Device Code

Clang supports source-based code coverage for HIP device code on AMD GPUs.
Device code is instrumented with the same `-fprofile-instr-generate
-fcoverage-mapping` flags used for host code; counters live in the device
binary, are written to a `.profraw` file at process exit, and can be
consumed by `llvm-profdata` and `llvm-cov`.

### Prerequisites

Source-based device coverage relies on the AMDGPU profile runtime, so
the toolchain must be built with the same CMake configuration used for
HIP offload PGO. See the *Prerequisites* subsection under
[Profile-Guided Optimization for Device Code](#profile-guided-optimization-for-device-code).

### Example

Given a HIP program `demo.hip`, the following commands produce an LCOV
report covering device code:

```console
$ clang++ -x hip demo.hip \
    --offload-arch=gfx1101 \
    -fprofile-instr-generate -fcoverage-mapping \
    -o demo

$ llvm-objcopy --dump-section=.hip_fatbin=fatbin.bin demo
$ clang-offload-bundler --type=o --input=fatbin.bin \
    --output=device.gfx1101.o \
    --targets=hip-amdgcn-amd-amdhsa--gfx1101 --unbundle

$ LLVM_PROFILE_FILE="cov.%p.profraw" ./demo
$ llvm-profdata merge -sparse -o cov.profdata cov.*.profraw

$ llvm-cov report device.gfx1101.o -instr-profile=cov.profdata
$ llvm-cov show   device.gfx1101.o -instr-profile=cov.profdata
$ llvm-cov export device.gfx1101.o -instr-profile=cov.profdata \
    -format=lcov > coverage.lcov
```

The device ELF is extracted from the `.hip_fatbin` section of the host
binary and then unbundled with `clang-offload-bundler`. The unbundle
target string uses the bundle ID `hip-amdgcn-amd-amdhsa--<arch>`,
which is the offload kind (`hip`) followed by the standard
four-component target triple (`amdgcn-amd-amdhsa-`, with the empty
environment field giving the trailing dash) and then the target ID
(`<arch>`). See {doc}`ClangOffloadBundler` for the full bundle entry
ID grammar. `llvm-cov` is invoked against the device object because
the coverage mapping for device functions is emitted there.

## SPIR-V Support on HIPAMD ToolChain

The HIPAMD ToolChain supports targeting
[AMDGCN Flavoured SPIR-V](https://llvm.org/docs/SPIRVUsage.html#target-triples).
The support for SPIR-V in the ROCm and HIPAMD ToolChain is under active
development.

### Compilation Process

When compiling HIP programs with the intent of utilizing SPIR-V, the process
diverges from the traditional compilation flow:

#### Using `--offload-arch=amdgcnspirv`

- **Target Triple**: The `--offload-arch=amdgcnspirv` flag instructs the
  compiler to use the target triple `spirv64-amd-amdhsa`. This approach does
  generates generic AMDGCN SPIR-V which retains architecture specific elements
  without hardcoding them, thus allowing for optimal target specific code to be
  generated at run time, when the concrete target is known.
- **SPIR-V emission**: The program is compiled to LLVM Intermediate
  Representation (IR), which is subsequently lowered into SPIR-V via the SPIR-V
  backend.

  :::{note}
  The SPIR-V backend does not currently preserve debug information. Pass
  `-no-use-spirv-backend` on the command line to fall back to the legacy
  translation path, which retains debug information.
  :::
- **Clang Offload Bundler**: The resulting SPIR-V is embedded in the Clang
  offload bundler with the bundle ID `hip-spirv64-amd-amdhsa--amdgcnspirv`.

### Architecture Specific Macros

None of the architecture specific {doc}`AMDGPU macros <AMDGPUSupport>` are
defined when targeting SPIR-V. An alternative, more flexible mechanism to enable
doing per target / per feature code selection will be added in the future.
