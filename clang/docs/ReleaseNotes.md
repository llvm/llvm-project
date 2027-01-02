---
myst:
  enable_extensions:
    - attrs_block
    - colon_fence
    - substitution
---

% If you want to modify sections/contents permanently, you should modify both
% ReleaseNotes.md and ReleaseNotesTemplate.txt.

{#clang-release-releasenotestitle}
# Clang {{ (('(In-Progress) ' if env.app.tags.has('PreRelease') else '') ~ 'Release Notes') if env.config.project == 'Clang' else '|ReleaseNotesTitle|' }}


Written by the [LLVM Team](https://llvm.org/)

::::{only} PreRelease

:::{warning}
These are in-progress notes for the upcoming Clang {{env.config.version}} release.
Release notes for previous releases can be found on
[the Releases Page](https://llvm.org/releases/).
:::
::::

## Introduction

This document contains the release notes for the Clang C/C++/Objective-C
frontend, part of the LLVM Compiler Infrastructure, release {{env.config.release}}. Here we
describe the status of Clang in some detail, including major
improvements from the previous release and new feature work. For the
general LLVM release notes, see [the LLVM
documentation](https://llvm.org/docs/ReleaseNotes.html). For the libc++ release notes,
see [this page](https://libcxx.llvm.org/ReleaseNotes.html). All LLVM releases
may be downloaded from the [LLVM releases web site](https://llvm.org/releases/).

For more information about Clang or LLVM, including information about the
latest release, please see the [Clang Web Site](https://clang.llvm.org) or the
[LLVM Web Site](https://llvm.org).

## Potentially Breaking Changes

### C/C++ Language Potentially Breaking Changes

- `-Wunicode-whitespace` now defaults to an error.
The previous behavior can be restored with `-Wno-error=unicode-whitespace`.
Clang will stop accepting non-ascii whitespaces as token separators
in a future version of Clang.

### C++ Specific Potentially Breaking Changes

- The `[[carries_dependency]]` attribute is no longer recognized, in any language
  mode, as it was removed from the standard by
  [P3475R2](https://wg21.link/P3475R2).

- Because specializations of templated functions can now be instantiated during
  constant evaluation, certain expressions that could not previously be
  evaluated as constant expressions can now be evaluated as such. This can
  affect overload resolution, which can in some cases change the semantics of a
  program. For example:

  ```cpp
  // Construct a function `g` for which `g()` is only a constant expression if
  // `f<int>` can be instantiated during constant evaluation.
  template <typename T> constexpr T f();
  constexpr int g() { return f<int>(); }
  template <typename T> constexpr T f() { return T{1}; }

  // Construct a family of overloads named `h` such that the result of `h()` is
  // 1 if `g()` is a constant expression; otherwise 2.
  template <auto = g()>     consteval int h()      { return 1; }
  template <typename... Ts> consteval int h(Ts...) { return 2; }

  int main() { return h(); }  // Previously returned 2; now returns 1.
  ```

### Objective-C Specific Potentially Breaking Changes

- Fixed an issue where AST consumers based on `RecursiveASTVisitor` would bypass
  the exception parameter declaration inside Objective-C `@catch` blocks. This
  could cause tooling that previously ignored the parameter declaration to now
  find valid issues. (#GH212564)

### ABI Changes in This Version

- Clang now correctly mangles ``new std::initializer_list<T>{...}``
  expressions under the Itanium C++ ABI. Previous versions emitted a duplicate
  initializer-list marker in the mangled name. (#GH232531)

- Clang now correctly mangles C++20 parenthesized aggregate initialization
  expressions. Previously, initializer arguments could be omitted from the
  mangled name, causing distinct entities to receive the same name.
  (#GH231953)

- Clang now mangles a template template parameter that was substituted through
  an alias template and is used as the base of an unresolved name, such as
  `TT<T>::value` in a non-type template parameter's type, as the substituted
  template. Previous versions emitted an ill-formed symbol with no name in that
  position. `-fclang-abi-compat=23` restores the previous behavior. (#GH88592)

- Except on PlayStation, Clang now derives the x86-64 System V AVX ABI level
for 256- and 512-bit vector arguments and returns from effective per-function
target features. Features and `arch=` CPUs that imply AVX or AVX512F are
honored, and calls use the caller's features, matching GCC. Per-function
features cannot lower the translation-unit ABI level;
`-fclang-abi-compat=23` restores the previous behavior. (#GH193298)

- On SPARC, a `_Complex` value with an integer element type is now passed and
  returned packed into the one or two integer registers it fits in, matching GCC.
  Clang previously passed such a value indirectly and returned it with one part
  per register.
  `-fclang-abi-compat=23` restores the previous behavior. (#GH212340)

- On SPARC64, a `_Complex char` or `_Complex short` is now
  right-justified in its slot in the parameter array, like every other scalar
  narrower than a slot, rather than left-justified the way a small struct is.
  `-fclang-abi-compat=23` restores the previous behavior. (#GH212340)

- On SPARC64, a union, or a struct with a packed field (which includes any
  struct declared with `__attribute__((packed))`), is now passed and returned
  in integer registers, matching GCC. So are the structs and base classes
  nested in such a struct. Clang previously passed and returned their
  floating-point fields in floating-point registers.
  `-fclang-abi-compat=23` restores the previous behavior. (#GH39500) (#GH214840)

- `-fpack-struct` without a value now packs every struct, union and class,
  as if declared with `__attribute__((packed))`, and `#pragma pack` has no
  effect, matching GCC. It was previously the same as `-fpack-struct=1`, which
  only limits the alignment of each field. This changes the layout of a field
  with an `aligned` attribute, and on SPARC64 how structs are passed. Taking
  the address of a member of such a struct now triggers
  `-Waddress-of-packed-member`, which is on by default, so builds with
  `-Werror` can break.

- On MIPS, a `_Complex` value with an integer element type is now returned packed
  into a single integer register when it fits in one, matching GCC. A `_Complex char` or
  `_Complex short`, and on N32/N64 also a `_Complex int`, is no longer returned
  with one part per register. `-fclang-abi-compat=23` restores the previous
  behavior. (#GH212109)

- On MIPS N32/N64, a `_Complex float` or `_Complex double` argument is now packed
  into integer registers, or onto the stack, once there is no longer room to give
  each of its parts a floating-point register, matching GCC. Clang previously
  always passed the parts separately. `-fclang-abi-compat=23` restores the previous
  behavior. (#GH212109)

- On MIPS N32/N64, an `__int128` now correctly start in an even-numbered register
  or 16-byte aligned stack slot, matching GCC.

- On 64-bit PowerPC ELFv1, a union argument that wraps a single floating-point
  or vector value, or a struct that wraps such a union, is now passed in
  general-purpose registers rather than in a floating-point or vector register,
  matching GCC. ELFv2 is unchanged. `-fclang-abi-compat=23` restores the
  previous behavior.

- Except on PlayStation, on x86-64 System V a non-zero-width unnamed bit-field
  now classifies the eightbytes it occupies as INTEGER, like a named bit-field,
  matching GCC. Aggregates where this changes the classification may be passed
  or returned differently -- a struct holding a run of `__int128` bit-fields,
  for example, now travels in the two integer registers the ABI assigns it.
  This also fixes a crash when such a struct was passed or returned.
  `-fclang-abi-compat=23` restores the previous behavior. (#GH202205)

- On 32-bit x86, Clang now matches GCC when classifying arguments for the
  `regparm` calling convention. Floating-point types other than `float` and
  `double` no longer consume general-purpose register slots, complex values
  are passed on the stack without consuming register slots, and unions are no
  longer classified according to a single member. `-fclang-abi-compat=23`
  restores the previous behavior. (#GH227130)

- `_Atomic(T)` is now never less aligned than `T`, matching GCC. Previously an
  over-aligned `T`, such as an `int` typedef declared with
  `__attribute__((aligned(8)))`, lost its alignment under `_Atomic`, which
  affects the layout of structures with such members. In the Microsoft record
  layout, an `_Atomic` member of such a typedef now also resists `#pragma pack`
  like the typedef itself. (#GH111295)

- Clang now considers matrix types in its isHomogeneousAggregate() handling,
  which can lead to differences in how structures containing matrix types are
  classified for ABI purposes. The previous exclusion of matrix types appears
  to have been accidental. Matrix types now follow the same rules as arrays
  for homogeneous aggregate classification.
  `-fclang-abi-compat=23` restores the previous behavior. (#GH218799)

- On 32-bit PowerPC SVR4 targets, `_Complex` arguments and return values are
  now passed in general-purpose registers, as GCC does, instead of through a
  pointer to a copy. This fixes calls between Clang- and GCC-compiled code,
  such as calls to `csqrtf` in libm.
  `-fclang-abi-compat=23` restores the previous behavior. (#GH56023)

- On Windows targets using the Microsoft record layout, `#pragma pack` no longer
  reduces the alignment of fields of vector type (e.g. `__m128`) or of x87
  80-bit `long double` (with `-mlong-double-80`), including when such fields
  are nested in structs or arrays. This matches MSVC and fixes misaligned
  accesses to these fields. `__attribute__((packed))` on the field or the
  enclosing record still reduces the alignment. (#GH208256)

- Fixed RTTI name for internal-linkage types lacking '*', fixed breaking
  type_info::operator== and dynamic_cast with libstdc++. Fixed libc++ NonUnique
  implementation incorrectly comparing internal-linkage types equal via strcmp.
  (#GH34255)

- On 32-bit Arm Windows, the C++ throw information (`ThrowInfo`,
  `CatchableTypeArray` and `CatchableType`) is now image-relative, as the MSVC
  runtime expects.

- On Windows targets using Microsoft C++ ABI, fixed returning a class with
  a deleted template constructor which should be returned in a register.
  This affects the ABI of `std::strong_ordering` in some versions of the
  Microsoft STL. (#GH237188)

- On MSP430, `wint_t` is now `unsigned int`, matching msp430-gcc.

- On 32-bit x86 excluding Darwin and Playstation and 64-bit x86 excluding
  Darwin, Playstation and Windows, small integer arguments are now passed in
  a way that is compatible with both the platform ABI and old Clang versions,
  by extending them in the caller, but not assuming extension in the callee.
  On affected targets, the behavior can be controlled using the new
  `-msmall-int-abi-compat` option:

  * `-msmall-int-abi-compat=platform`: Compatible with platform ABI (and thus
    other compilers such as GCC), but not with old Clang-built objects. Does
    not extend in the caller and does not assume extension in the callee.
  * `-msmall-int-abi-compat=clang-23`: Compatible with old Clang objects, but
    potentially not the platform ABI. Extends in the caller and assumes
    extension in the callee.
  * `-msmall-int-abi-compat=both` (default): Compatible with both the platform
    ABI and old Clang-built objects. Extends in the caller and does not assume
    extension in the callee.

  The default has the widest compatibility, but the other options can be used
  to generate more efficient code, if compatibility with either the platform
  ABI or old Clang-built objects is not necessary. (#GH236450)

- On Windows targets using the Microsoft C++ ABI, fixed the `this` adjustment
  of vtordispex thunks when the class of the final overrider is not at offset
  zero inside the virtual base that contains it. The overrider was called with
  a wrong `this` pointer. The mangled names of the affected thunks change.
  (#GH205392)

- In CUDA and HIP, the device now mangles a language address space, such as
  `__attribute__((opencl_global))`, by its name, like the host does. Before,
  the device mangled it by its number, so the host registered such a kernel
  with a name that the device didn't have. This changes the device names of
  functions and variables that have such an address space in their types, e.g.
  `_Z6kernelPU3AS1i` becomes `_Z6kernelPU8CLglobali`. A numeric address space,
  `__attribute__((address_space(N)))`, is still mangled by its number, and
  `-Xclang -faddress-space-map-mangling=yes` in the device compilation keeps
  the old names.

- Clang now correctly mangles `__real__` and `__imag__` operators in template
  definitions. Previously these operators were simply dropped from the mangled
  expressions. This is technically an ABI break, however the specific
  requirements needed to encounter this change are extremely unlikely to exist
  in any real world code.

### AST Dumping Potentially Breaking Changes

- The AST printer (`-ast-print`) now prints a floating-point literal as the
  shortest decimal form that round-trips to the same value. For example,
  `3.14` printed as `3.1400000000000001` before and prints as `3.14` now.

### Clang Frontend Potentially Breaking Changes

- Templight support has been removed.

- `-fstack-clash-protection` has been enabled implicitly by default for android
  target triples (except 32b arm targets). Can be disabled via
  `-fno-stack-clash-protection`.

- Clang no longer searches all subdirectories of header search paths
  for module maps by default when resolving a module import. The previous
  behavior can be restored with `-fmodulemap-allow-subdirectory-search`,
  which will be removed in a future release.

- Clang now prefers GCC installation directories with a matching libstdc++
  include directory. If multiple versions of GCC are installed for the same
  target triple within a library directory, Clang now selects the one with the
  largest version for which a libstdc++ include directory exists. If there is
  no such installation, the one with the largest version is selected as before.
  Use `--gcc-install-dir=` to select a specific installation if necessary.
  `-Wgcc-install-dir-libstdcxx` is deprecated and will be removed in a future
  version of Clang.

### Clang Python Bindings Potentially Breaking Changes

- `CompletionChunkKind` instance's `__str__` representation has been adapted to be consistent with other enums in the library.
  The representation now follows the `CompletionChunkKind.VARIANT_NAME` scheme instead of `VariantName`.

- Remove the deprecated `SPELLING_CACHE` alias.
  All usage should be migrated to use `CompletionChunk.SPELLING_CACHE` instead.
  Note that this uses `CompletionChunkKind` enumeration as keys, instead of integer values.

- Remove the deprecated `CompletionChunk.isKind...` methods.
  Existing uses should be adapted to directly compare equality of the `CompletionChunk` kind with the corresponding `CompletionChunkKind` variant.

  Affected methods: `isKindOptional`, `isKindTypedText`, `isKindPlaceHolder`,
  `isKindInformative` and `isKindResultType`.

- `CompletionString.availability` now returns instances of `AvailabilityKind`.
  As a result, the `__str__` representation of its return values changed.
  Like other libclang enums, it now follows the `CompletionChunkKind.VARIANT_NAME` scheme instead of `VariantName`.

- Change the behavior of the deprecated `CodeCompletionResults.results` property.
  It is used as an implementation detail now and should not be accessed directly.
  Existing uses of it should be changed to use `CodeCompletionResults` directly:
  it nows supports `__len__` and `__getitem__`, so it can be used the same as `CodeCompletionResults.results` previously.

- `Cursor` instance's `enum_value` method now returns 1 instead of -1 for `true` bool enumeration values

### OpenCL Potentially Breaking Changes

## What's New in Clang {{env.config.release}}?

- The experimental ClangIR code generator is now built into Clang by default, so
`-fclangir` can be used without any additional CMake options. While ClangIR will
work for many workloads in some narrow configurations (ie, Itanium only), it
should prove useful for MLIR experimentation in Clang. This does however have a
measureable and significant impact on the build-time of clang itself. It can be
disabled with the CMake option `-DCLANG_ENABLE_CIR=OFF`. See [the CIR
documentation](CIR/index.md) for more information regarding ClangIR's status and design.

### C++ Language Changes
- Clang now supports friend declarations with a dependent nested name specifier. (#GH104057)

- ``auto()`` casts are accepted as an extension pre-C++23.

- Fixed a regression where Clang incorrectly considered a concept satisfied
  when a private member access appeared in a nested concept-id argument.
  (#GH246008)

#### C++2d Feature Support

- Clang now supports [P3658R1](https://wg21.link/p3658r1) (Adjust identifier
  following new Unicode recommendations), applied as a DR to all C++ language
  modes.

- Clang now supports [P3670R4](https://wg21.link/p3670r4) (Pack indexing for
  template names), which allows a pack of templates to be indexed, as in
  `TT...[0]<int>`. Like pack indexing of types and expressions, this is
  available in all C++ language modes as an extension, controlled by
  `-Wc++2d-extensions` and `-Wpre-c++2d-compat`, and `__cpp_pack_indexing` is
  bumped to `202606L`.

- Clang now supports [P3668R4](https://wg21.link/p3668r4) (Defaulting postfix
  increment and decrement operations), which allows the postfix `operator++(int)`
  and `operator--(int)` to be explicitly defaulted.
  This is available in all C++ language modes as an extension, controlled
  by `-Wc++2d-extensions` and `-Wpre-c++2d-compat`.

- Clang now has partial support for [P3568R4](https://wg21.link/p3568r4)
  (`break label;` and `continue label;`). Relaxations on label semantics are not
  implemented yet, but `break` and `continue` statements can accept labels.
  This is available in all C++ language modes as an extension, controlled
  by `-Wc++2d-extensions` and `-Wpre-c++2d-compat`.

- Clang now has partial support for [P0085R5](https://wg21.link/p0085r5) (`0o`
  and `0O` prefixes for octal literals). Literals such as `0o17` are no longer
  diagnosed as an extension in C++2d mode. They remain available in all earlier
  C++ language modes as an extension, controlled by `-Wc++2d-extensions` and
  `-Wpre-c++2d-compat-pedantic`. `-Woctal-prefix-extension` is still accepted,
  but no longer has any effect. Octal literals (other than `0`) without a `0o`
  or `0O` prefix, such as `007`, are not diagnosed as deprecated yet, but will
  be in a future version of Clang.

#### C++2c Feature Support

- `#embed` ([P1967R14](https://wg21.link/P1967R14)) is no longer diagnosed as
  an extension in C++26 mode. In earlier C++ language modes, the directive is
  now diagnosed as a C++26 extension under `-Wc++26-extensions` (previously it
  was diagnosed as a Clang extension under `-Wc23-extensions`), and a new
  `-Wpre-c++26-compat` warning is available in C++26 mode. The
  `__cpp_pp_embed` feature-test macro is now defined.

- Added `__builtin_type_order` for compatibility with GCC as part of the
  implementation of [P2830R10](https://www.open-std.org/jtc1/sc22/wg21/docs/papers/2025/p2830r10.html) (Constexpr Type Ordering).

- Clang now supports [P3533R2](https://www.open-std.org/jtc1/sc22/wg21/docs/papers/2025/p3533r2.html) (constexpr virtual inheritance).

- Implemented the language part of [P3475R2](https://wg21.link/P3475R2) (Defang
  and deprecate `memory_order::consume`) by removing support for the
  `[[carries_dependency]]` attribute.

#### C++23 Feature Support

#### C++20 Feature Support

- Now clang-scan-deps in P1689 format can find the dependencies described in
  module map file. See the documents of standard C++ modules for details.

#### C++17 Feature Support

#### Resolutions to C++ Defect Reports

- Clang now falls back to alignment-aware allocation functions for
  non-overaligned types, implementing [CWG2282](https://wg21.link/cwg2282).

- Clang now converts floating-point values to boolean first when converting
  them to an enumeration type with a fixed `bool` underlying type. This
  resolves [CWG1094](https://wg21.link/cwg1094).

- Implemented [CWG2900](https://wg21.link/cwg2900), removing an ambiguity
  when partial ordering constant template parameters declared
  with placeholder types.

### C Language Changes

#### C2y Feature Support

- Clang now supports C2y's new syntax for `if` and `switch` statements with
  initializer and condition variables, as specified in
  [N3356](https://www.open-std.org/jtc1/sc22/wg14/www/docs/n3356.htm)_. For
  example:

```c
  if (bool x = true; x) {
    // ...
  }

  if (bool x = true) {
    // ...
  }

  // attribute list on declarations are also supported
  switch ([[maybe_unused]] int x = 1) {
  default:
    // ...
  }

  if (bool x [[maybe_unused]] = true; x) {
    // ...
  }
```

- Implemented the C2y `<stdbit.h>` endian-aware 8-bit load functions
  `stdc_load8_{le,be}{u,s}{8,16,32,64}` and their aligned counterparts
  `stdc_load8_aligned_{le,be}{u,s}{8,16,32,64}` with constexpr evaluation
  support. These functions read N/8 bytes from a `const unsigned char *`
  and assemble them into an integer using little-endian or big-endian
  byte order.

- Clang now diagnoses the use of the same identifier with both internal and
  external linkage within a translation unit, as made ill-formed by
  [N3410](https://www.open-std.org/jtc1/sc22/wg14/www/docs/n3410.pdf).
  This is also diagnosed in older C language modes as the behavior was
  undefined prior to C2y. (#GH54215)

- `break label;` and `continue label;` are available in older C languages modes
  in addition to C2y, controlled by `-Wc2y-extensions` and `-Wpre-c2y-compat`.

#### C23 Feature Support

### Objective-C Language Changes

### Non-comprehensive list of changes in this release

- Clang tools now resolve tool names without a path in compilation databases
  through `PATH`.

- A relative `directory` in a JSON compilation database is now resolved against the directory containing the compilation database file.

- On musl targets, the driver now links ``libssp_nonshared.a`` when stack
  protection is enabled and the library is present in the toolchain library
  paths, matching what musl distributions configure GCC to do.

- Clang now allows GNU computed `goto` extension in `constexpr` functions, matching the relaxed
  `constexpr` function body rules introduced in C++23.

- Added support for the `__builtin_strlcat` and `__builtin_strlcpy` builtins.

- Added `__builtin_sort_pack` to sort a pack of types using the same
  order as `__builtin_type_order`.

- Clang no longer crashes on unknown command-line argument when
  `-fdiagnostics-format=sarif` is passed
  (#GH233241).

- Updates Unicode Names data to Unicode 18.0 (from Unicode 18.0 Beta).

- Precompiled headers and modules no longer list hidden friends of implicit
  class template instantiations in their namespace's lookup table. These
  friends are found through the class instead, which makes argument-dependent
  lookup of commonly used names, such as `operator==` or `swap`, faster in
  translation units that import large modules.

- `clang-scan-deps` now reports the directories whose listing a module depends
  on, such as umbrella directories, via `directory-deps` in its
  `experimental-full` output. When the listing of one of these directories or
  their subdirectories changes, for example because a header was added, build
  systems can pass the reported directory to `-invalidated-path=` in the next
  incremental scan so that the modules depending on it are rebuilt. Changes can
  be detected by watching the directories or by comparing their modification
  times.

- Clang now uses more precise type information for virtual calls on targets
  using the Itanium C++ ABI, taking the static type of the object in the call
  expression into account where possible. This can improve devirtualization
  when `-fwhole-program-vtables` or `-fdevirtualize-speculatively` is used.

- Reduced BMIs no longer contain the implicit instantiations of templates from
  the global module fragment that only the module unit's own code needs, such
  as instantiations used only by the bodies of non-inline functions. Importers
  that need one instantiate it themselves. This makes reduced BMIs smaller and
  usually makes translation units that import them faster to compile. Modules can
  instantiate commonly used specializations for their importers; see
  {doc}`StandardCPlusPlusModules`. The previous behavior can be restored with
  `-Xclang -fno-modules-elide-unused-gmf-instantiations`.

- Added `#pragma clang fp accuracy(N)` to allow floating-point division and
  square root within a scope to be computed with up to `N` ULP of error. This
  is emitted as `!fpmath` metadata. Support can be tested with
  `__has_extension(pragma_clang_fp_accuracy)`.

### New Compiler Flags

- Added `--[no-]offload-embed-virtual-arch` for device offloading, which
  controls whether the virtual architecture code is embedded alongside native
  code compiled for a real architecture. It is on by default for SYCL. For
  CUDA, it is off by default and works like `--[no-]cuda-include-ptx=all`, and
  `-Xarch_<arch>` can be used to set it for one GPU, like
  `--[no-]cuda-include-ptx=<arch>`. As with `--cuda-include-ptx=`, PTX is only
  included without `-fgpu-rdc`.

- Added `-fpch-base-dir-is-cwd` to serialize precompiled header input paths
  relative to the current working directory. Paths resolve against the
  consumer's working directory when loading the PCH, allowing a build tree
  to be moved without rewriting paths. Paths outside the working directory
  remain absolute. This option cannot be combined with `--relocatable-pch`.

- New option `-fimplicit-modules-validation-key=<key>` makes an implicitly
  built module out of date when it is validated with different keys than it was
  built with. When targeting Darwin, the driver adds a key for the SDK's
  `SystemVersion.plist`, so implicitly built modules are rebuilt when the SDK
  is updated in place.

- New option `-fmodules-validate-directory-dependencies` makes an implicitly
  built module out of date when a header is added to a directory it enumerated,
  such as an umbrella directory or the directory of an umbrella header, after it
  was built. Off by default.

- New option `-fdefined-pointer-subtraction` added to preserve stable semantics
  when subtracting pointers to unrelated objects.

- Added `--print-cxx-stdlib` and `--print-cxx-stdlib-include-dirs` to print
  the C++ standard library selected by the driver and the include directories
  added for it.

- Added `-mscs-reg=<reg>` on Hexagon to select which callee-saved register
  (`r16`-`r27`, default `r18`) holds the shadow call stack pointer under
  `-fsanitize=shadow-call-stack`. The selected register must also be reserved
  with the matching `-ffixed-<reg>`.

- Added `-fmodules-ignore-search-path=<path>`, the search-path counterpart to
  `-fmodules-ignore-macro=<macro>`: the path is dropped from the context hash of
  every module and physically removed from every module build, and kept only for
  the translation unit itself. This lets builds that differ only in a search
  path share one module cache, and is only sound when no module needs the path
  -- a lookup that would have resolved through an ignored path simply fails.

- Added support for `-fkeep-inline-functions` in Clang. This option forces
  inline function definitions that are available in the current translation
  unit to be emitted into the object file, even when they are inlined into all
  callers or are otherwise unused.

- Added a new `-ast-dump-filter-path` option to filter AST dump output
  based on the source file path of declarations. The filter uses glob-style
  matching on the presumed source location (accounting for macro expansions
  and `#line` directives). (#GH194210)

- Added the AArch64 option `-mharden-pac-ret=load-return-address` to harden
  return address signing against PACMAN attacks. The option requires return
  address signing to be enabled and emits a load from the return address before
  returning, reducing the cache side channel used to guess pointer
  authentication codes. See
  {doc}`Return Address Authentication Hardening <ReturnAddressAuthenticationHardening>`
  for more information.

- Added experimental `-fmodules-driver` option to enable explicit module
  builds using C++20 named modules or Clang modules, managed by the Clang
  driver. This also supports the C++ standard library modules.

- Added `-Rmodules-driver` option to emit remarks for `-fmodules-driver`,
  such as the build graph with module dependencies as a DOT graph.

- Added `-fpass-plugin-arg=<plugin>,<arg>`, which passes `<arg>` to the pass
  plugin named `<plugin>`, as `opt -plugin-arg=<plugin>,<arg>` does. It reaches
  plugins loaded with `-fpass-plugin=` and statically linked ones such as Polly.

### Deprecated Compiler Flags

### Modified Compiler Flags

- All options of the `-fzero-call-used-regs` compiler flag are now allowed on RISC-V.

- `-ftrivial-auto-var-init=` now initializes variables whose declaration is
  bypassed by a `goto` or `switch`, which were previously left uninitialized.
  The initialization is emitted at each bypassing jump. See the
  `-ftrivial-auto-var-init=` entry in the User's Manual for the details,
  including where C deliberately departs from C 6.2.4p6.

- `--config` files now support trailing `#` comments after an option, in
  addition to whole-line comments. Mid-line comment-denoting `#`s must be
  separated from surrounding arguments by whitespace. Quoted arguments can no
  longer be split across multiple lines using a backslash.

- `clang-dxc -spirv` without `-fspv-extension` now enables the SPIR-V
  extensions that DXC implements, as `-fspv-extension=DXC` does, instead of all
  extensions. `-fspv-extension=all` restores the previous behavior.

- `-fdevirtualize-speculatively` can now also be used to enable speculative
  devirtualization when using LTO.

- `-fmacro-prefix-map` (and thus `-ffile-prefix-map`) is now also applied to
  the LLVM module's source file name, which previously leaked unmapped paths
  into LTO bitcode and IR PGO instrumentation. As IR PGO incorporates the
  source file name into the names of functions with internal linkage, profiles
  collected with these flags by older compilers may no longer match such
  functions.

- `-ffile-prefix-map` is now also applied to the source file paths recorded in
  the BMIs of C++20 named modules. This lets BMIs built in different build
  directories be bit-identical. Map the build directory to `.` to have the
  recorded paths resolved against the importer's working directory. Header
  units, precompiled headers and Clang modules (built from a module map) are
  not affected.

### Removed Compiler Flags

### Attribute Changes in Clang

- Clang now supports `[[gnu::structural_type]]`
  (and `__attribute__((structural_type))`), which exempt a class from the C++20
  requirement that every base and non-static data member of a structural type
  is public. Other structural-type rules are unchanged. This is the compiler
  support for [P3861R1](https://wg21.link/p3861r1).

- Clang now properly propagates attributes on class and variable templates to their redeclarations, which will result in redeclarations not interfering with diagnostics. (#GH209812)

- Clang now recognizes the `[[gnu::flag_enum]]` attribute and treats it equivalent to `[[clang::flag_enum]]`

- Clang now accepts `_single_inheritance` under `-fms-compatibility` as an alias for `__single_inheritance`; `_multiple_inheritance` and `_virtual_inheritance` were already correctly supported as aliases.

- Fixed a bug with handling a `nonnull` attribute with an invalid argument
  index such that it would inadvertently apply the attribute with no arguments,
  causing all function parameters of pointer type to be considered nonnull. (#GH228670)

- Added `[[clang::unsafe_buffer_usage_in_container]]` (and equivalent spelling
  `[[clang::unsafe_buffer_usage("container")]]`) to allow two-parameter container
  and view constructors and factory functions to opt in to
  `-Wunsafe-buffer-usage-in-container` diagnostics.

- The thread safety attribute `lock_returned` (`RETURN_CAPABILITY`) can now be
  applied to function pointers, like the other thread safety function
  attributes:

  ```c
  struct Ops {
    struct Mutex *(*lock_of)(struct Dev *d) RETURN_CAPABILITY(&d->lock);
  };
  ```

- Under `-fexperimental-late-parse-attributes`, the thread safety capability
  attributes (`requires_capability`, `acquire_capability`,
  `release_capability`, `assert_capability`, `try_acquire_capability`,
  `locks_excluded` and `lock_returned`) are now late parsed, as `guarded_by`
  and `pt_guarded_by` already were, so a requirement may name a member declared
  later in the same record:

  ```c++
  struct Cache {
    void (*read)(void) REQUIRES(mu);   // 'mu' declared below
    Mutex mu;
  };
  ```

  and a requirement on a parameter may name another parameter of the same
  prototype, declared later:

  ```c++
  int kref_put_lock(struct kref *kref,
                    void (*release)(struct kref *) RELEASE(lock),
                    spinlock_t *lock);
  ```

  A requirement naming a parameter of the pointee, such as
  `void (*unlock)(struct BDev *bdev) UNLOCK_FUNCTION(bdev->lock)`, keeps
  working. Without the flag, both forward references remain errors in C, but C++
  accepts them.

- Thread safety attributes that name a member, as `mu` or `&mu`, now resolve it
  on the right object in more cases. This fixes false warnings, but may also
  newly warn where only another object's capability is held:

  - On a function pointer field, the name refers to the object the field is
    called through: with `void (*read)(void) REQUIRES(mu);`, calling
    `dev->read()` requires `dev->mu`.

  - On a member of a nested struct or union, named or anonymous, the name may
    refer to the enclosing object: with
    `struct Dst { unsigned len GUARDED_BY(lock); } dst;` after `Mutex lock;`,
    `s->dst.len` requires `s->lock`. This is reported as `dst->Scratch::lock`
    when no enclosing object is reachable.

  - On a parameter of a C++ member function, the name refers to `this`: with
    `void run(void (*cb)() REQUIRES(mu));`, calling `cb` requires `this->mu`.

  - `&mu` no longer matches the `mu` of any object in C, where it now refers to
    the same object as `mu`, nor in C++ where there is no `this`, as on a static
    member function or a friend, where no capability matches it. The pointer to
    member `&S::mu` in C++ still matches the `mu` of any object.

### Improvements to Clang's diagnostics

- The `translation unit is too large for Clang to process: ran out of source
  locations` error now reports a source location and the per-file
  source-location usage breakdown when the address space is exhausted by macro
  expansion, matching the existing behavior for included files.

- Errors for invalid element types during instantiation of an `ext_vector_type`
  now include a source location, including in alias templates. (#GH229300)

- Fixed `-Wheader-guard` warnings pointing at `if` instead of the macro name
  in `#if !defined(...)` header guards.

- Fixed a false-positive `-Wimplicit-fallthrough` warning when
  consecutive switch labels share a body and are annotated with
  attributes like `[[unlikely]]`. (#GH230802)

- Fixed missing `-Wuninitialized-explicit-init` warnings for C file-scope
  tentative definitions of structure types which contain a field marked with
  the `require_explicit_initialization` attribute. (#GH232483)

- Fixed spurious `-Wimplicit-void-ptr-cast` warnings in C for parenthesized
  null pointer macros such as `(NULL)`. (#GH171874)

- `-Wfortify-source` now diagnoses destination buffer-size mismatches in calls to
  `read`, `pread`, `pread64`, `readlink`, `readlinkat`, and `getcwd` when the buffer
  size and byte count are statically known. It also diagnoses source buffer
  over-reads in `write`, `pwrite`, and `pwrite64`.

- `-Wfortify-source` now diagnoses when `strlcat`, `__builtin_strlcat`, `strlcpy`, or
  `__builtin_strlcpy` is called with a size argument larger than the destination buffer.

- `-Wfortify-source` now diagnoses when `recv` or `recvfrom` is called with a
  size argument larger than the destination buffer, or when `send` or `sendto`
  is called with a size argument larger than the source buffer.

- `-Wfortify-source` now diagnoses when `poll`, `ppoll`, or `ppoll64` is called
  with a descriptor count whose total size exceeds the `fds` array size.

- `-Wfortify-source` now diagnoses when `vsprintf`, `__builtin_vsprintf`,
  `__builtin___vsprintf_chk`, or `__builtin_sprintf` is called with a format
  string whose output exceeds the destination buffer size.

- `-Wfortify-source` now diagnoses when `memccpy`, `memset_explicit`, or
  `explicit_bzero` is called with a size argument larger than the destination
  buffer.

- `-Wfortify-source` now diagnoses calls to `fread_unlocked`,
  `fwrite_unlocked`, and `fgets_unlocked` when the requested size exceeds the
  corresponding buffer (or is negative for `fgets_unlocked`).

- The `cannot overload a member function` diagnostic now describes the previous
  declaration first, matching the order in which the declarations appear in the
  source. (#GH219803)

- More consistent rendering of Unicode characters in diagnostic messages.

- Fixed `-Wunused-parameter` to diagnose coroutine parameters that are only
  considered during allocation function lookup or promise object
  initialization, while not diagnosing parameters passed to the selected
  allocation function or promise constructor. (#GH217501)

- The `wb` and `uwb` `_BitInt` literal suffixes are no longer diagnosed by default
  before C23. They stay in `-Wc23-extensions` and are still reported under
  `-pedantic` or when that group is enabled explicitly, matching how the `_BitInt`
  type itself is already handled.

- `-Wuninitialized` no longer warns about an uninitialized variable passed to
  `__builtin_classify_type`, `__builtin_constant_p`,
  `__builtin_infer_alloc_token` or `__builtin_os_log_format_buffer_size`,
  none of which depends on its arguments' values.

- Fixed bug in `-Wdocumentation` so that it correctly handles explicit
  function template instantiations (#64087).

- When a `constexpr` range-based for loop variable cannot be initialized by a
  constant expression, Clang now emits a single note identifying the read of
  the loop's implicit `__begin` variable, instead of a generic note about
  reading a non-constexpr variable followed by a `declared here` note.
  (#GH211926)

- Fixed concept template parameters not being recognized in `-Wdocumentation`
  when mentioned in tparam comments. (#GH64087)

- `-Wunused-but-set-variable` now diagnoses file-scope variables with
  internal linkage (`static` storage class) that are assigned but never used.
  This new coverage is added under the subgroup `-Wunused-but-set-global`,
  allowing it to be disabled independently with `-Wno-unused-but-set-global`.
  (#GH148361)

- Added `-Wlifetime-safety` to enable lifetime safety analysis,
  a CFG-based intra-procedural analysis that detects use-after-free and related
  temporal safety bugs. See the
  [RFC](https://discourse.llvm.org/t/rfc-intra-procedural-lifetime-analysis-in-clang/86291)
  for more details. By design, this warning is enabled in `-Weverything`. To disable
  the analysis, use `-Wno-lifetime-safety` or `-fno-lifetime-safety`.

- Added `-Wlifetime-safety-suggestions` to enable lifetime annotation suggestions.
  This provides suggestions for function parameters that
  should be marked `[[clang::lifetimebound]]` based on lifetime analysis. For
  example, for the following function:

  ```c++
  int* p(int *in) { return in; }
  ```

  Clang will suggest:

  ```c++
  warning: parameter in intra-TU function should be marked [[clang::lifetimebound]]
  int* p(int *in) { return in; }
         ^~~~~~~
                 [[clang::lifetimebound]]
  note: param returned here
  int* p(int *in) { return in; }
                           ^~
  ```

- Added `-Wlifetime-safety-noescape` to detect misuse of `[[clang::noescape]]`
  annotation where the parameter escapes through return. For example:

  ```c++
  int* p(int *in [[clang::noescape]]) { return in; }
  ```

  Clang will warn:

  ```c++
  warning: parameter is marked [[clang::noescape]] but escapes
  int* p(int *in [[clang::noescape]]) { return in; }
         ^~~~~~~
  note: returned here
  int* p(int *in [[clang::noescape]]) { return in; }
                                               ^~
  ```

- Added `-Wlifetime-safety-capture-by-violation` to detect a parameter that the
  body captures by the enclosing object, by global storage, or by another
  reference parameter, while none of its
  `[[clang::lifetime_capture_by]]` attributes names that entity or `unknown`.
  For example:

  ```c++
  struct Cap { const int *p; };
  struct S {
    const int *field;
    // warning: 'x' is captured by this object but is not marked
    // [[clang::lifetime_capture_by_this]]
    void store(Cap &c, const int &x [[clang::lifetime_capture_by(c)]]) {
      field = &x;
    }
  };

  // warning: 's' is captured by 'v' but is not marked
  // [[clang::lifetime_capture_by(v)]]
  void add(std::vector<std::string_view> &v, std::vector<std::string_view> &w,
           std::string_view s [[clang::lifetime_capture_by(w)]]) {
    v.push_back(s);
  }
  ```

- Added `-Wlifetime-safety-dangling-field` to detect dangling field references
  when stack memory escapes to class fields. This is part of `-Wlifetime-safety`
  and detects cases where local variables or parameters are stored in fields but
  outlive their scope. For example:

  ```c++
  struct DanglingView {
    std::string_view view;
    DanglingView(std::string s) : view(s) {}  // warning: address of stack memory escapes to a field
  };
  ```

- Added `-Wlifetime-safety-experimental` to group experimental lifetime safety
  warnings. It is not part of `-Wlifetime-safety-all`. It contains:

  - `-Wlifetime-safety-experimental-invalidation`, renamed from
    `-Wlifetime-safety-invalidation` and no longer enabled by
    `-Wlifetime-safety` or `-Wlifetime-safety-strict`.
  - `-Wlifetime-safety-experimental-field-origin-escape`, which warns when a
    member function returns a value derived from a pointer, reference, or view
    field rather than from `*this`.
  - `-Wlifetime-safety-experimental-destructor-use`, which warns when an object
    whose non-trivial destructor may read a borrow is destroyed after the
    storage it borrows from.

- Lifetime safety analysis is now enabled for C by default. The `-fexperimental-lifetime-safety-c`
  flag is renamed to `-flifetime-safety-c`. Use `-fno-lifetime-safety-c` to disable it.

- Clang now infers `[[clang::lifetime_capture_by(this)]]` for standard library
  container `emplace` methods (`emplace`, `emplace_after`, `emplace_back`,
  `emplace_front`, `emplace_hint`, `try_emplace`) and `insert_or_assign` when
  storing `[[gsl::Pointer]]` elements, keys, or mapped values.

- Improved `-Wassign-enum` performance by caching enum enumerator values. (#GH176454)

- Fixed a false negative in `-Warray-bounds` where the warning was suppressed
  when accessing a member function on a past-the-end array element.
  (#GH179128)

- Added a missing space to the FixIt for the `implicit-int` group of diagnostics and
  made sure that only one such diagnostic and FixIt is emitted per declaration group. (#GH179354)

- Fixed the Fix-It insertion point for `expected ';' after alias declaration`
  when parsing alias declarations involving a token-split `>>` sequence
  (for example, `using A = X<int>>;`). (#GH184425)

- Fixed incorrect `implicitly deleted` diagnostic for explicitly deleted
  candidate function. (#GH185693)

- The `-Wloop-analysis` warning has been extended to catch more cases of
  variable modification inside lambda expressions (#GH132038).

- Clang now emits `-Wsizeof-pointer-memaccess` when snprintf/vsnprintf use the sizeof
  the destination buffer(dynamically allocated) in the len parameter(#GH162366)

- Added `-Wmodule-map-path-outside-directory` (off by default) to warn on
  header and umbrella directory paths that use `..` to refer outside the module
  directory in module maps found via implicit search
  (`-fimplicit-module-maps`). This does not affect module maps specified
  explicitly via `-fmodule-map-file=`.

- Honour `[[maybe_unused]]` attribute on private fields.
  `-Wunused-private-field` no longer emits a warning for annotated private
  fields.

- Improved `-Wgnu-zero-variadic-macro-arguments` to suggest using
  `__VA_OPT__` if the current language version supports it(#GH188624)

- Clang now emits an error when implicitly casting a complex type to a built-in vector type. (#GH186805)

- Added `-Wnonportable-include-path-separator` (off by default) to catch
  #include directives that use backslashes as a path separator. The warning
  includes a FixIt to change all the backslashes to forward slashes, so that the
  code can automatically be made portable to other host platforms that don't
  support backslashes.

- Clang now explains why template deduction fails for explicit template arguments.

- No longer emitting a `-Wpre-c2y-compat` or extension diagnostic about use
  of octal literals with a `0o` prefix, and no longer emitting a
  `-Wdeprecated-octal-literals` diagnostic for use of octal literals without
  a `0o` prefix, when the literal is expanded from a macro defined in a
  system header. (#GH192389)

- Improved error recovery for missing semicolons after class members. Clang now avoids
  skipping subsequent valid declarations when their previous decl is missing semicolon.

- Removed the body of lambdas from some diagnostic messages.

- Fixed false positive host-device mismatch errors in discarded `if constexpr` branches for CUDA/HIP;
  such calls are now correctly skipped.

- Clang now errors when a function declaration aliases a variable or vice versa. (#GH195550)

- Added `-Wattribute-alias` to diagnose type mismatches between an alias and its aliased function. (#GH195550)

- The diagnostics around `__block` now explain why a variable cannot be marked `__block`. (#GH197213)

- Extended `-Wnonportable-include-path` to warn about trailing whitespace and dots in `#include` paths. (#GH190610)

- Clang now emits error when attribute is missing closing `]]` followed by `;;`. (#GH187223)

- Clang now rejects inline asm constraints and clobbers that contain an
  embedded null character, instead of silently truncating them. (#GH173900)

- Added `-Wstringop-overread` to warn when `memcpy`, `memmove`, `memcmp`,
  and related builtins read more bytes than the source buffer size (#GH83728).

- Diagnostics for the C++11 range-based for statement now report the correct
  iterator type in notes for invalid iterator types.

- `-Wfortify-source` now diagnoses calls to `fread`, `fwrite`, and `fgets`
  when the requested size exceeds the corresponding buffer. (#GH204337)

- `-Wfortify-source` now warns when the constant-evaluated argument to
  `umask` has bits set outside `0777`. Those bits are silently discarded
  by the kernel, so setting them is almost always a typo (matching the
  bionic libc `diagnose_if` check).

- Improved how Unicode characters are displayed in diagnostic messages.

- Clang no longer retains source comments in the AST when nothing will read them
  back. Comments are now collected only when they may be consumed (e.g. with
  ``-fparse-all-comments``, when ``-Wdocumentation`` is enabled, when emitting a
  PCH/module, or during code completion), reducing memory overhead for typical
  compilations.

- `-Wtautological-pointer-compare` and `-Wpointer-bool-conversion` now
  diagnose a reference to a function (e.g. of type `void (&)()`) compared
  against or converted to a null pointer, the same as a bare function name.
  (#GH46362)

- Clang now attempts to print enumerator names rather than C-style cast expressions
  in more diagnostics.

- `-Wunsafe-buffer-usage` now warns about unsafe two-parameter constructors of
  `std::string_view` (pointer and size), consistent with the existing warning for `std::span`.

- `-Wno-unsafe-buffer-usage-in-static-sized-array` now also suppresses warnings
  for pointer arithmetic on statically-sized arrays when the offset is a
  non-negative constant within the array bounds.

- `-Wunsafe-buffer-usage-in-container` now warns on unsafe calls to
  two-parameter constructors and factory functions annotated with
  `[[clang::unsafe_buffer_usage_in_container]]` or
  `[[clang::unsafe_buffer_usage("container")]]`. For these annotated functions,
  the safe `(.data(), .size())` and `(.begin(), .end())` argument checks use
  duck typing rather than a hardcoded type list, suppressing false positives
  when both methods are called on the same user-defined container object.

- `-Wc++98-compat` now diagnoses explicit conversion functions in C++20 and
  later, matching the behavior in C++11 through C++17. (#GH161689)

- Fixed incorrect diagnostics for nested template parameter lists containing ``>>>`` when parsing in CUDA mode.
- Added `-Wcounter-extension` as a diagnostic group under `-Wc2y-extensions` to
  control `__COUNTER__` being diagnosed as an extension. This allows `-pedantic`
  users to disable the diagnostic with `-Wno-counter-extension` without having
  to disable all pedantic diagnostics. (#GH196557)

- Clang now diagnoses more details when a constraint evaluates to false.

- `-Wpointer-arith` no longer reports subtraction of pointers to a variably
  modified type, such as `int[n]`, as a subtraction of pointers to a type of
  zero size, unless the size is provably zero: a zero-sized base element or a
  dimension that is a zero integer constant, as in `struct Empty vla[n]` or
  `int vla[n][0]`. (#GH28328)

- Fixed a missing `-Wconstant-conversion` diagnostic for signed `char` arrays.

- Clang now diagnoses passing wrong vector type as a mask to `__builtin_shufflevector`. (#GH218132)

- `-Wdelete-abstract-non-virtual-dtor` and `-Wdelete-non-abstract-non-virtual-dtor`
  no longer warn when the selected deallocation function is a destroying
  `operator delete`, since such a delete expression never invokes the
  destructor. (#GH65524)

- Suggest missing `typename` prefixes to dependent packs within template arguments. (#GH75248)

- Fixed a false-positive `-Wshadow` warning when a variable in an
  inline-defined friend function shares the name of a non-static class
  member variable. (#GH221190)

- Clang now diagnoses matrix logical operations are only supported for HLSL. (#GH222381)

- Improve the input size mismatch diagnostic when calling `__builtin_shufflevector` with valid
  vector element types but different sizes. (#GH221791)

- Suggests the correct location for an attribute written before the `using`
  keyword of an alias-declaration. (#GH155787)

- Improve Clang diagnoses when unary `__imag` operator with non-complex type operand is used as lvalue. (#GH222383)

- Added `-Wredundant-defer` to diagnose redundant uses of the `_Defer`
  keyword, such as when deferring the last statement of a block; when
  used as the body of a conditional; or when it immediately precedes
  a `break`/`continue` statement or a `return` with no argument.

- Clang now diagnoses arrays whose size is deduced from an initializer list when they exceed the maximum object size

- Added `-Wunsafe-buffer-usage-main-argv` as a diagnostic group under
  `-Wunsafe-buffer-usage` to control warnings on `main`'s `argv` parameter,
  allowing users to suppress them with `-Wno-unsafe-buffer-usage-main-argv`.

- `-Wno-unsafe-buffer-usage-in-libc-call` no longer turns off
  `-Wunsafe-buffer-usage-in-format-attr-call`, and
  `-Wunsafe-buffer-usage-in-format-attr-call` now works when it is the only
  Safe Buffers warning enabled.

- Added one diagnostic group per family of libc functions under
  `-Wunsafe-buffer-usage-in-libc-call`, named by the suffixes
  `-numeric-conversion`, `-string-manipulation`, `-string-examination`,
  `-memory`, `-io`, `-printf` and `-scanf`. For example,
  `-Wno-unsafe-buffer-usage-in-libc-call-string-examination` silences `strlen`
  while `memcpy` is still diagnosed. (#GH127849)

- Fixed the `no-` prefix being dropped when diagnosing an unknown
  `-Wno-error=` or `-Wno-fatal-errors=` warning option. Clang now preserves
  the no- prefix in the diagnostic and spelling suggestion.
  (#GH227392)
- Clang will now no longer assert or miscompile on a constructor that has more than 65535 base and member initializers. (#GH219366)

- `-Wunsequenced` now diagnoses unsequenced volatile accesses. This can be
  disabled separately with `-Wno-unsequenced-volatile`.

- `-Wunsafe-buffer-usage-in-libc-call-memory` no longer warns on
  `memset(&x, val, sizeof(T))` (and `std::addressof(x)`) when `x` has the same
  canonical unqualified type as `T` (ignoring top-level qualifiers, references,
  and array element qualifiers).

- `-Wpredefined-identifier-outside-function` no longer warns about `__func__`,
  `__FUNCTION__` or `__PRETTY_FUNCTION__` outside a function when it is in an
  unevaluated operand, such as glibc's `assert` in `decltype` at namespace
  scope.

- `-Wunused-but-set-global` can now be silenced with the `used` attribute.

- Add a missing immediate-escalation diagnostic note.

- Keyword compatibility warnings such as `-Wc++-keyword` and `-Wc++20-compat`
  no longer fire on assembly and Objective-C files. (#GH252081) (#GH142775)

- Template diffing no longer drops qualifiers on template arguments written
  through a typedef or alias, which made messages show identical types such as
  `'S3<S2<...>>'` and `'S3<S2<...>>'`. (#GH180046)

- Clang now points to the backslash that continues a function-like macro
  definition when a directive such as `#include` on the next line triggers
  a stringization error. (#GH97482)

- Fixed diagnostic source ranges for empty delimited escape sequences and
  incomplete named universal character names.

- Non-viable candidates for a call without an object argument, such as
  `S::f(...)` naming static member functions, are now ordered by the quality of
  their argument conversions, as candidates for free functions already were.

- Clang now diagnoses calls to the Microsoft SEH builtin
  `__abnormal_termination` (and its `_abnormal_termination` spelling) outside
  of a `__finally` block instead of crashing during code generation. The
  builtin is now also available in Borland mode. (#GH213060)

- Fixed false-positive `-Wfunction-effects` warnings for calls to `consteval`
  functions and for calls in constant expressions, `static_assert` conditions,
  and initializers of `constexpr` variables.

- CFG-based warnings, such as `-Winfinite-recursion`, `-Wuninitialized` and
  `-Wunreachable-code`, no longer treat the operand of `noexcept` as executed.

- CFG-based warnings no longer destroy temporaries in unevaluated operands,
  such as those of `sizeof`, `alignof`, `typeid`, `_Generic` and
  `__builtin_choose_expr`. A `[[noreturn]]` destructor there hid
  `-Wreturn-type` warnings.

- Clang now diagnoses passing non-vector value type as third parameter in
  `__builtin_masked_scatter`.

### Improvements to Clang's time-trace

### Improvements to Coverage Mapping

### Bug Fixes in This Version

- Fixed an assertion failure when parsing an `asm` label followed by a
  parenthesized expression list in C. (#GH122120)
- Fixed a bug in C++11 and later where token pasting (`##`) producing a
  character or string literal with a reserved `ud-suffix` (not starting with
  `_`) was rejected as an invalid preprocessing token. (#GH132535)
- Fixed a bug where token pasting (`##`) producing an invalid universal
  character name (such as `\u0000`), invalid raw string literal, or other
  unknown token was not diagnosed as an invalid preprocessing token.
  (#GH97741), (#GH132535)
- Fixed incorrect diagnostic line numbers for `#line 0` at the end of a file
  and for very large `#line` values. (#GH211535)
- Fixed a bug in `#pragma include_alias` where filenames containing escaped
  newlines or trigraphs could be corrupted. (#GH196478)
- Fixed a bug where `-E -dM` stopped dumping macro definitions early in
  `-traditional-cpp` and `assembler-with-cpp` modes. (#GH200085)
- Fixed an assertion failure when a token followed an `#embed` parameter whose
  expression evaluated `defined`, such as `#embed <f> limit(defined(x)),`.
  (#GH212075)
- Fixed an assertion failure while recovering from invalid `__has_embed` parameters at the end of a preprocessing directive. (#GH236416)
- Fixed incorrect handling of C++ import preprocessing token when a digraph character after import. (#GH190693)
- Fixed a crash when emitting RTTI for a `dllexport` class, or the fundamental type descriptors for `__cxxabiv1::__fundamental_type_info`, under `-fvisibility=hidden`. (#GH207963)
- Fixed an assertion failure when passing a wide string literal to `__builtin_nan`. (#GH212108)
- Fixed an assertion failure when accessing an `_Atomic` object whose value type is more aligned than it is
  wide, such as an `int` typedef declared with `__attribute__((aligned(8)))`. (#GH111295)
- Fixed an assertion failure when converting between an x87 `long double` vector and another vector type of the same size. (#GH173254), (#GH63548)
- Fixed a constraint comparison bug in partial ordering. (#GH182671)
- Fixed a null-dereference bug for concept template parameters.
- Fixed a rejected-valid case that used an explicit object parameter in an out-of-line definition of a nested class member. (#GH136472)
- Fixed an assertion on omp taskloop transparent (#GH197162)
- Fixed a bug where `__func__`, `__PRETTY_FUNCTION__` and `__FUNCTION__` were not resolving to the proper function when inside a lambda return type (#GH211811)
- Fixed USR generation for declarations whose signature mentions a class-type
  non-type template parameter. (#GH212351)
- Fixed an assertion caused by Microsoft integer literals exceeding the maximum value. (#GH212504)
- Fixed an assertion failure when `#pragma omp atomic compare` used an equality comparison on a `long double` on x86-64, whose 80-bit value is stored in 16 bytes. The padding bytes no longer take part in the comparison. The atomic operation now uses the alignment of `x` instead of assuming the natural alignment of its type, so `atomic compare` on an `x` whose alignment is smaller than the size of the access, such as a packed member or a `double` on 32-bit x86, may now need libatomic. (#GH140080)
- Fixed `#pragma omp atomic compare capture` with an equality comparison storing `e` instead of `d` into `v` when `v = x` follows the update, and storing -1 into a signed `r`. `#pragma omp atomic compare` on a `volatile` `x` now emits volatile atomic accesses.
- Fixed an assertion failure when a value of a Unicode character type (`char8_t`, `char16_t`, `char32_t`) was implicitly splatted to a vector of the same element type, e.g. when comparing an `ext_vector_type` of `char32_t` with one of its elements. (#GH202317)
- Fixed a crash when checking scalar type with excess braces. (#GH69213), (#GH137845), (#GH198767), (#GH207566), (#GH106180)
- Fixed an assertion failure when a global variable in a non-default address space, such as one declared with `__seg_gs`, is mapped into an OpenMP `target` region. (#GH140069)
- Fixed an assertion crash when instantiating a nested requirement with an invalid constraint. (#GH213575)
- Clang now defines the GCC-compatible predefined macro `__SIG_ATOMIC_TYPE__`. (#GH213895)
- Fixed a crash when the last statement of a GNU statement expression is a declaration that declares nothing. (#GH215454)
- Fixed IEEE f128 complex mul/div using the IBM f128 libcalls on powerpc. (#GH216820)
- Fixed an ICE that occurred when a structured binding pack is expanded outside the lambda where it was declared. (#GH214160)
- Fixed a crash when a statement expression in the initializer of a new-expression starts with a loop or a label. (#GH175427)
- Fixed a crash in an implicit assignment operator when a `noreturn` member or base `operator=` is followed by trivially copyable members. (#GH111612)
- Fixed a crash when a block in a default member initializer captures `this` and the class is aggregate-initialized outside of its member functions. (#GH229323)
- Fixed a bug where a stray closing curley brace in an OpenMP/OpenACC pragma could cause pragma parsing issues when inside of a member function. (#GH214195)
- Fixed a bug where preprocessor directives following comments were not correctly recognized when using -C. (#GH48361)
- Fixed a bug where `clang -E -x assembler-with-cpp` added a space before
  comments starting with `#` in column one, breaking Kconfig lines such as
  `# CONFIG_FOO is not set`. (#GH78778)
- Fixed a crash when declaring a member template within a local class inside an OpenMP region. (#GH216052)
- Fixed a crash when a variably modified type whose size is evaluated in an enclosing function was used in a local class or a block. Such uses are now diagnosed, and a lambda now captures the size of such a type. (#GH55686)
- Fixed a crash when an OpenMP `copyprivate` clause names a non-static data member that is not private in the
  enclosing context, which is now diagnosed, a data member inside a member function template, or a structured
  binding. (#GH217893)
- Fixed a crash when template argument substitution fails in the type of an OpenMP `declare reduction` or
  `declare mapper` directive. (#GH223366)
- Fixed an assertion failure when a variable implicitly mapped by an OpenMP `target` directive has a class type
  (such as `std::map`) whose mapper lookup instantiates a class template specialization. (#GH154704)
- Fixed a crash when a C compound literal appears in a variable length array bound; array bounds are now full-expressions, so a temporary with a constexpr destructor can also appear in a constant array bound. (#GH237441)
- Fixed a bug where repeated #imports of modular headers in non-modular compilation were translated to #pragma clang module import. (#GH216924)
- Fixed an assertion when `#pragma omp declare simd` or `#pragma omp declare variant` is followed by another OpenMP declarative directive containing a qualified identifier. (#GH217204)
- Fixed crashes on an OpenMP `target` region inside a lambda or block at namespace scope, including when the region used a global reference; such a region in a lambda is now also emitted for the offloading device. (#GH223397, #GH136652)
- Fixed a crash when an `asm` label names the register for a global variable of incomplete type. (#GH219746)
- Fixed a crash when a local register variable bound to a pseudo or status register by an `asm` label,
  such as `register long double t __asm("17");` (the flags register), was used as an inline asm operand.
  Such declarations are now rejected, matching GCC. (#GH225033)
- Fixed a crash on `break` out of a `for` loop whose init-statement declares a variable in C89 mode (a Clang
  extension), which happened at `-O1` and above or when the variable had a `cleanup` attribute. (#GH170243)
- Fixed an ICE hat occurred when using `__imag int/float` as lvalue in assignment. (#GH119498)
- Fixed a C23 rejects-valid where `auto T x;` (with `T` a typedef-name) was rejected as a missing initializer. (#GH164930)
- Fixed an assertion failure in `-Wsign-compare` when a negated or complemented vector of unsigned integers was compared against a signed constant. (#GH203575)
- Fixed a crash when comparing vectors of `_BitInt` wider than 128 bits. (#GH200665)
- Fixed an assertion failure when a constant statement expression that declares a variable is used as a bound of an OpenMP loop. A statement expression in a bound of a non-rectangular loop is now diagnosed. (#GH153987)
- Fixed a crash, and on some targets a miscompile, when a variable captured by copy in an OpenMP region
  compiled with debug information has a type that the target ABI does not pass as a single value of that
  type, such as `_Complex int` on PowerPC64 (two registers) and SystemZ (indirectly) or `_BitInt(33)` on
  x86-64 (widened to 64 bits). (#GH147288)
- Fixed a bug where a bit-field accessed as the result of a statement expression
  (e.g. `({ s.b; })`) was not subject to integer promotion, unlike an ordinary
  bit-field access. (#GH221542)
- Fixed a crash when a C++ bit-field is declared 32768 or more bits wide. (#GH119207)
- Fixed an assertion failure and bogus warnings when a `scanf` format string
  ends with a field width such as `%*2`; it is now diagnosed as an incomplete
  format specifier instead of reading past the end of the literal. (#GH227616)
- No longer crashing due to follow-on diagnostics when there is an invalid operand in a logical operator involving a vector operand. (#GH227588)
- Fixed assertion failures caused by stale linkage information when an extern variable or function declaration is merged with a preceding static declaration. (#GH204759, #GH204754)
- Fixed a crash due to typo correction mishandling custom keywords `_virtual_inheritance` and `_multiple_inheritance` in `-fms-compatibility` mode. (#GH228003)
- Clang no longer treats a file-scope `thread_local` declaration without an initializer as a tentative definition in C23 mode. As specified by C23 6.9.3, such a declaration is a definition, so declaring the same variable more that once is now diagnosed as a redefinition. (#GH217636)
- Fixed acceptance of redefinition of a struct with different bit-field width in C23 mode. (#GH232748)
- Fixed an assertion failure on use of an uninitialized token in dependency directives lexing in clang-scan-deps.
- Fixed auto type inference being rejected when the initializer is a bit-field. (#GH226280)
- Fixed failed assertion when creating a compound literal with erroneous initializer at file scope. (#GH229888)
- Fixed an assertion failure when compiling an OpenMP `target` region for a CPU offload target with debug info enabled. (#GH188535)
- Fixed conversion from `float` to `bool` in `__builtin_convertvector`. (#GH228649)
- Fixed `-print-dependency-directives-minimized-source` output for object-like macros starting with '(' so that it is not incorrectly turned into a function-like macro.
- Fixed an exponential time-increase bug when collecting argument dependent lookup candidates when the same type is used several times at each level.
- Fixed conversion to a C23 enumeration with an underlying type of `bool`, which truncated the value instead of converting it like `bool` (e.g. `(enum E : bool)2` was 0 instead of 1). This also affected compound assignment and increment. (#GH241289)
- Fixed `#embed` of a missing file not being diagnosed if `-MD` is used. (#GH247359)
- Fixed `__has_embed` return value with `limit` greater than the file size. (#GH247344)
- Fixed a C2y rejects-valid where only a single `label:` per loop can be used with `break label;`. (#GH246505)
- Fixed `-ffile-prefix-map` and `-fmacro-prefix-map` to use the last destination when the same source prefix is specified more than once, matching GCC. (#GH157721)
- Fixed an assertion failure when parsing an invalid or incomplete `decltype(...)` during code completion or signature help. (#GH150727, #GH200470)
- Fixed implicit modules not being rebuilt after changes to `#embed` files.
- Fixed `clang-scan-deps` not reporting dependencies from `#embed` and `__has_embed`.
- Fixed an assertion when encountering malformed `struct` and `enum` declarations with missing closing braces. (#GH118061)
- Clang now normalize `\r\n` to `\n` during `-E` to avoid emitting `\r\r\n`. (#GH122070)
- Fixed a crash in function template partial ordering during constructor signature help in a class template with a pack. (#GH226788)
- `__has_include`, `__has_include_next` and `__has_embed` no longer look up the
  file in an operand of a `#if` expression whose value is not used, such as the
  right-hand side of `0 &&`, matching GCC. A file that is never used no longer
  ends up in the dependency output. (#GH120891)
- Fixed a rejected `#pragma clang fp` leaving the rest of the pragma to be
  parsed as code when it came from a macro expansion.
- Macros used in `#pragma clang fp` are now expanded in `-E` output.
  Previously the output could fail to compile.
- Fixed `#pragma push_macro` and `#pragma pop_macro` losing macros imported from
  a module. (#GH255107)

#### Bug Fixes to Compiler Builtins

- Fixed `__arithmetic_fence` incorrectly rejecting sizeless SVE vectors of
  floating-point elements. (#GH223145)
- Masked vector memory builtins now reject pointer arguments such as `void *`
  and `int **` whose pointee types are not valid extended-vector element
  types. (#GH246852)

- Dropped invalid ``constexpr`` specifier from ``__builtin_assume_separate_storage``, which is not supported in constexpr evaluation. (#GH225335)
- Fixed a crash when classifying a call to a builtin with dependent arguments,
  such as when the call is used as an `auto` non-type template argument.
- Fixed an assertion failure when diagnosing a constant evaluation failure
  inside a member function call synthesized by ``__builtin_invoke``. (#GH185241)
- Fixed a crash in ``__builtin_dump_struct`` when ``-Werror`` promotes
  format warnings to errors. (#GH211943)
- Fixed a crash when `__builtin_dump_struct` is used on an invalid record, such
  as one with a field of incomplete type. (#GH251967)
- Fixed a crash when `__atomic_always_lock_free` or `__atomic_is_lock_free` is
  called with a size of zero. (#GH170139, #GH120082)
- Fixed wrong code generation in `__builtin_clear_padding` wherein the wrong
  bits of the following types were cleared: `_BitInt`, struct bitfields, and
  packed boolean vectors. (#GH215809), (#GH216063), (#GH224033)
- Fixed an assertion failure when `__builtin_vectorelements` is applied to a
  reference to a vector type; `vec_step` (in C++ for OpenCL) and
  `__builtin_ptrauth_type_discriminator` similarly no longer accept reference
  types that their evaluation silently mishandled. (#GH216997)
- Fix a crash when using `__builtin_assume_aligned` with dynamic allocations
  during constant evaluation. (#GH173767)
- Fixed a crash on an invalid pointer argument to `__builtin_assume_aligned`. (#GH194289)
- Fixed a crash when constant-evaluating `__builtin_align_up`, `__builtin_align_down`,
  or `__builtin_is_aligned` with pointers without an underlying object. Null pointers
  are handled as aligned values, while other base-less pointers are rejected during constant
  evaluation.
- Fixed an assertion failure when `__builtin_object_size` or
  `__builtin_dynamic_object_size` is called with an out-of-range type argument
  during constant evaluation. (#GH225041)
- Fixed an assertion failure when constant-evaluating `__builtin_object_size`
  or `__builtin_dynamic_object_size` with a type argument that is not an
  integer constant expression. (#GH231108)
- Fixed a crash on BPF targets when `__builtin_preserve_field_info` is
  applied to a field of a record marked `preserve_static_offset`.
- `__reference_constructs_from_temporary` and `__reference_converts_from_temporary`
  now no longer drop cv-qualification from array types when they are the second
  arguments. (#GH198580)

- `__has_unique_object_representations` now returns `true` for `_Atomic` types
  whose object representation is identical to that of their value type, such
  as `_Atomic(int)`. Atomic types whose size is rounded up to a power of two
  (adding padding bits) continue to report `false`. This also fixes a false
  positive in the `bugprone-suspicious-memory-comparison` clang-tidy check.
- `__make_unsigned(unsigned _BitInt(1))` is now valid.

#### Bug Fixes to Attribute Support

- Fixed rejection of standard attributes following GNU attributes on
  declarations inside namespaces. (#GH240537)

- Fixed a crash when using a zero-argument call to an undeclared
  `__CFStringMakeConstantString` as a format string. (#GH225034)

- Fixed an assertion failure when parsing malformed GNU `__attribute__`
  syntax followed by a parenthesized expression list in C code. (#GH225045)

- Clang now diagnoses incompatible `weak` and `ifunc` attributes, including
  weak linkage introduced through redeclarations or `#pragma weak`. (#GH220923)

- Fixed crash (assertion) when the `alloc_align` attribute was applied to a declaration whose type has a `FunctionProtoType` but which is not itself a `FunctionDecl`, such as a function-pointer variable. (#GH122058)

- Fixed a crash on `bool` vectors declared with `ext_vector_type` and more than
  2^23 elements; `ext_vector_type` and `vector_size` now both reject vectors
  with more than 2^23 elements or larger than 2^28 bytes. (#GH165458)

- Fixed an assertion failure when an unscoped enumeration type was used as
  the element type of a vector declared with `ext_vector_type`. Clang now
  diagnoses such element types as invalid. (#GH225037)

- The `counted_by`/`counted_by_or_null` diagnostic that rejects a pointer whose
  pointee is a struct with a flexible array member (e.g.
  ``struct with_fam * __sized_by(size) ptr;``) was incorrectly also applied to
  the `sized_by`/`sized_by_or_null` attributes. Because `sized_by` and
  `sized_by_or_null` describe the size in bytes rather than a count of elements,
  they are now correctly accepted on such pointers.

- Fixed a crash when an `address_space` attribute with a dependent argument was
  written after the declarator-id, where it appertains to the declared entity
  rather than to a declarator chunk. (#GH196982, #GH111463)

- Fixed an assertion failure when the `alias` attribute was applied to an
  `extern` variable with an initializer. Static data members declared with
  `alias` are now correctly diagnosed as definitions when followed by an
  out-of-line definition. (#GH204762)

- Fixed an assertion failure when generating code for an x86 function with the
  `interrupt` attribute whose first parameter uses a typedef for a pointer
  type. (#GH204756)

#### Bug Fixes to C++ Support
- Clang now recovers from invalid single pointer declarators in structured
  bindings (such as ``auto *[x, y] = s;``) by removing the pointer declarator.
  This allows type deduction to proceed and avoids redundant follow-up
  diagnostics. (#GH222605)

- Instantiate constexpr functions as needed before they are evaluated. (#GH73232) (#GH35052) (#GH100897)

- Fixed a concept bug where dependent NTTP types were not built into parameter mapping. (#GH246501)

- Fixed lambdas with specifiers or attributes after the capture list being
  misparsed as function declarations in direct-initialization contexts under
  `-fms-extensions` or in HLSL mode.

- Fixed a crash on partial variable template specializations when part of which are
  imported from modules. (#GH244974)

- Fixed the destruction timing of temporaries created by default member
  initializers during aggregate initialization. Such an initializer is part of
  the full-expression containing the aggregate initialization. (#GH85601)

- Fixed false-positive module ODR diagnostics when a type is found through a
  using-declaration in one definition and directly in another. ODR hashing also
  now distinguishes differently qualified uses of types found through
  using-declarations. (#GH78850)
- Fixed an assertion when diagnosing module ODR violations for enum underlying
  types found through using-declarations with the same name but different types.

- Fixed a false type mismatch when a typedef naming an anonymous enumeration
  was used through a C++20 named module and its defining header was subsequently
  included. (#GH213299)

- Fixed an issue where `__typeof__` incorrectly rejected cv-qualified function types.

- Fixed an assertion failure when `#embed` was used in the braced initializer
  of an array new-expression, or of an array whose elements are of class type.
  (#GH128985)

- Fixed list-initialization from `#embed` passing only the first embedded
  element to a constructor, reference, scalar or `auto` deduction. (#GH222796)

- Fixed a bug where top-level CV qualifiers (such as ``const``) were dropped from pointers modified by Microsoft pointer attributes (like ``__ptr32`` and ``__ptr64``) and WebAssembly's ``__funcref``.

- Fixed a bug where we accepted ``__super`` being qualified by a scope specifier, causing codegen to assertion fail elsewhere. (#GH212988)
- Fixed an assertion when typo correction replaced or dropped the qualifier of
  a name such as `foo::S<int>` while the parser was deciding whether a
  parenthesized construct like `(void(foo::S<int>))` is a type-id or an
  expression. (#GH221890)
- Fixed an issue where we tried to compare invalid NTTPs for variable declarations, which ended up in hitting an assertion with a constrained non-plain-auto NTTP, which we don't quite implement yet. (#GH208658)

- Fixed a crash when a using-declaration naming an unresolvable member of a
  dependent base was shadowed by an invalid using-declaration. (#GH209427)

- Fixed a stack overflow when parsing deeply nested template arguments such
  as ``S<S<S<...>>>``. Parsing now goes through the existing stack guard, which
  continues on a fresh stack instead of crashing when the parser's stack is
  nearly exhausted. (#GH224114)

- Fixed a CTAD bug when combining with concepts. (#GH124715)

- Fixed some crashes where lambdas appear in expansion statements. (#GH211501), (#GH226738)

- Fixed a regression where an internal-linkage function (e.g. a `static` or
  anonymous-namespace helper) declared in the global module fragment of the
  current translation unit was removed from the overload set when the calling
  template was instantiated after the global module fragment was closed,
  producing a spurious "no matching function" error with no candidate notes.
  (#GH210822)

- Fixed a crash when module directive export module foo not following a
  semicolon and there are no rest pp-tokens in current module file. (#GH187771)

- Fixed concept evaluation bugs where some declarations were not added to
  the current instantiation scope. (#GH198052)

- Fixed a crash when a lambda parameter pack was given a default argument that
  is a pack expansion referencing an enclosing function's parameter pack (e.g.
  `[](Types... = args...) {}`). Clang now diagnoses the illegal default
  argument instead of asserting. (#GH210714)

- Fixed a crash on invalid code where a ``decltype`` not followed by ``(`` was
  parsed where a nested-name-specifier could appear (e.g. ``int decltype = 0;``).
  Clang now diagnoses the error instead of asserting. (#GH211207)

- Fixed a spurious unused function warning when using `operator<=>` within an anonymous namespace. (#GH125233)

- Fixed a regression where the rewritten comparison operator was not instantiated properly. (#GH104720)

- Fixed a crash when a defaulted comparison operator of a union with no variant members was called. (#GH140368)

- Fixed an assertion failure when a parenthesized structured binding declarator
  was followed by a function declarator and body (e.g. ``([a, b])() {}``).
  (#GH218144, #GH193687)

- Fixed a crash when computing the implicit deletion of a defaulted comparison
  operator required an access check that ran while an enclosing declaration
  was still being parsed. (#GH210692)

- Fixed an assertion when a call to a class object was resolved through a
  conversion function to a function pointer that was introduced into the class
  by a using-declaration (e.g. `using Base::operator auto;`). Such a conversion
  function is now also diagnosed if it is deleted. (#GH189146)

- A workaround that was introduced to fix an issue with the `<format>` header present in some versions of
  libstdc++15 has been extended to support preprocessed input. Previously, splitting the preprocessing and
  compilation step would result in the fix not being applied. (#GH160314)

- Fixed a bogus "deduced type depends on itself" error when a variable template
  specialization with a deduced type was first referenced in `decltype`. (#GH214477)

- A defaulted copy or move assignment operator for a union was left with an
  empty body and copied nothing when the operator was actually called, for
  example through a pointer to member. Clang now synthesizes a whole-object
  copy so the union's object representation is copied, matching the defaulted
  union copy constructor.

- Fixed an assertion failure when emitting code that uses C++26 `constexpr`
  structured bindings. (#GH253589)

- Compute value dependence correctly for structured bindings. This mostly
  affect C++26 constexpr structured bindings and expansion statements, but
  also affects some uses of plain structured bindings. (#GH211930)

- Fixed an assertion when instantiating the body of a C++26 expansion
  statement after a fatal error had occurred. (#GH214917)

- Fixed an assertion when an invalid statement appeared in a ``switch``
  statement nested inside a C++26 expansion statement. (#GH210575)

- Fixed an assertion when a C++26 expansion statement (`template for`) followed a
  range-based `for` loop with a malformed `std::initializer_list`. (#GH245102)

- Fixed an assertion when a ``matrix_type`` with constant dimensions and a
  dependent element type was instantiated with an invalid element type.
  (#GH202744)

- Fixed friend declarations sometimes making non-visible default arguments
  incorrectly visible to default argument redefinition checks across modules.

- Fixed handling of SFINAE failures for expressions which depend on in-class
  member initializers of templates which are not yet parsed. An example is
  using ``__is_constructible`` on a nested class template inside the definition
  of the containing class. (#GH215166)

- Fixed a crash issue when a value dependent recovery init appeared in constant
  evaluation context in default constant evaluator.

- Fixed crashes when parsing lambdas containing errors. (#GH175173), (#GH150733), and (#GH170185)

- Fixed a bug where Clang incorrectly required `promise.return_value()` for a
  dependent `co_return` operand that inits to `void`, instead of using
  `promise.return_void()`. (#GH218368)

- Fixed merging of lambdas across modules in the case where neither lambda is
  imported from an AST file. (#GH214560)

- Fixed a bug where qualifiers (such as `volatile`) were dropped during
  derived-to-base conversions for pointer (`->`) and qualified (`Base::`)
  member accesses. (#GH245523)

- Fixed a crash when a non-type template parameter of reference type is bound
  to a subobject and is used in a context that requires an implicit conversion.
  (#GH215900)

- Fixed an assertion when mangling an abbreviated function template whose
  return type has an ABI tag. (#GH204178)

- Fixed an assertion during template argument deduction where a function parameter pack is referenced by other types in the function type. (#GH28877), (#GH213760)

- Fixed a regression where deprecation warnings were omitted for synthesized
  deduction guide. (#GH160543)

- Fixed an assertion when a redeclaration of a function template or an out-of-line
  definition of a member of a class template added a default argument to a
  parameter that follows a parameter pack (e.g.
  `template <typename... T> S::S(T..., int = 10) {}`).  (#GH216211)
- Fixed an assertion failure when instantiating a late-parsed function template defined in an earlier translation unit with -fdelayed-template-parsing. (#GH217073)

- Allow redeclaration lookup to consider conversion function templates, allowing
  Clang to match an in-class specialization such as `template<> operator int()`
  against a prior conversion function template `template<class T> operator T()`.
  (#GH218261)

- Fixed an assertion when an ill-formed qualified member function definition
  inside a union caused the union to be treated as a polymorphic class.
  (#GH213854)

- Fixed a crash, a miscompile and a rejected-valid case when instantiating a
  constructor whose mem-initializer used parenthesized aggregate initialization,
  e.g. ``: agg({1, 2})`` or ``: arr(1, 2)``. (#GH176161, #GH189005, #GH213284)

- Fixed an assertion when a type-trait keyword that had already been made
  available as an identifier (e.g. `struct __make_unsigned`) was seen again
  in a token that was lexed and cached before the first occurrence was parsed.
  (#GH214128)
- Fixed a crash when a coroutine keyword appeared inside a mem-initializer on a
  function that is not a constructor. (#GH194298)
- Fixed an assertion when list-initializing an array of unknown bound from an empty
  initializer list whose element type is an uninstantiated class template
  specialization or an incomplete class. (#GH217883)

- Fixed an assertion when a defaulted comparison operator was synthesized for a
  class with an invalid non-static data member, such as one qualified with an
  address space. (#GH194605)

- Fixed deduction of the template parameters appearing in the type of a
  constant template parameter of reference type. (#GH40328)

- Template template parameters of the form `template <X &> class` no longer reject
  template template arguments with the same parameters.

- Fixed an assertion when matching a template template argument against a
  template template parameter whose constant template parameter is declared
  as `auto &&`.

- Fixed an issue where an explicit specialization of a constexpr variable would
  result in a link error. (#GH219796)

- Fixed ambiguous overload where two non-static member functions with
  different signatures could be incorrectly considered equivalent. (#GH224499)

- Fixed an assertion failure when explicitly instantiating a nested member with
  an ill-formed template argument. Clang now checks for a failed declaration
  lookup before asserting that the name is not dependent, avoiding an assertion
  after an earlier diagnostic has caused the declaration to be unavailable. (#GH220525)

- Fixed a crash in constant evaluation when a new-expression selects a
  user-declared allocation function that takes std::nothrow_t by value. Such
  a new-expression is now correctly rejected in a constant expression because
  it does not select a replaceable global allocation function. (#GH212211)

- Fixed `__attribute__((used))` and `-fkeep-inline-functions` being
  incorrectly ignored for complete constructors and destructors (C1/D1 variants)
  when `-mconstructor-aliases` is active. C1/D1 variants were previously
  replaced with their base variants (C2/D2) in the IR before retention could
  take effect, causing them to be dropped from llvm.used and omitted from
  the object file. (#GH226572)

- Fixed an assertion failure when the initializer of a variable template
  specialization with a deduced type is instantiated from inside a lambda in
  the initializer of another specialization of the same variable template.
  (#GH134148)

- Fixed an assertion failure in partial ordering of function templates whose
  parameters use pack-indexed template template parameters (`TT...[N]<int>`)
  with different template parameter lists. (#GH228870)

- Fixed a use-after-free when parsing a non-type template parameter with a
  constrained placeholder type (such as `C auto`) whose default argument
  contains a lambda. (#GH230539)

- Fixed a bug where Clang failed to resolve a reference to an overloaded
  conversion function when one of the overloads was non-template. (#GH230682)

- Fixed a crash when classifying a dependent call whose callee has already
  been substituted to a value of non-callable type. (#GH218323)

- Fixed an issue where Clang would allow invoking consteval functions outside
  of a manifestly constant evaluated context. (#GH183415, #GH169139)

- The conversion functions of a lambda whose call operator is an immediate
  function are now immediate functions, as proposed by CWG2656. (#GH235353)

- A pack-index-specifier (`T...[N]`) is now treated as a non-deduced context,
  per C++26 [temp.deduct.type]. This fixes a crash when matching an explicit
  instantiation, explicit specialization, or call against a function template
  whose parameter type uses pack indexing, and makes such valid matches
  succeed instead of being rejected. (#GH232220)

- Improved concept subsumption checking performance. (#GH248700)

- Fixed missing destructor cleanups and incorrect initialization for lambda
  init-captures in default member initializers used during aggregate
  initialization. (#GH196469)

- Fixed incorrect evaluation of compound requirements when a return-type
  requirement contains a lambda with constrained template parameters.

- Fixed a bug where Clang could ignore lambda constraints in return-type
  requirements.

- Fixed crashes with lambdas in default arguments and `noexcept` specifiers of
  functions with `auto` parameters. (#GH48768, #GH232874, #GH233102)

- Fixed a crash when the operand of `__builtin_addressof` is an overload set.
  A function template specialization such as `f<int>` is now resolved like the
  argument of `std::addressof`, and an unresolvable overload set is diagnosed.
  (#GH77928)

- Fixed bugs where Clang could apply an incorrectly high alignment to a vptr
  load within a virtual function thunk. (#GH242501)

- Fixed a crash when template substitution produces an invalid controlling type
  for `_Generic`. (#GH242122)

- Fixed equivalent redeclarations of templates being rejected as redefinitions
  or ambiguous overloads when they refer to the same variable template, once
  directly and once through a using-declaration. (#GH249390)

- The in-class initialization of a static data member is now treated as
  manifestly constant-evaluated when appropriate. (#GH157092)

- Correctly serialize immediate functions in modules.

- Fixed incorrect manglings and redefinition errors when a non-type template
  parameter of pointer or reference type is substituted with a pointer or
  reference to a subobject.

- Fixed a spurious "inline declaration of X follows non-inline definition"
  error when a function template or variable is declared without `inline` in
  one imported module and defined `inline` in another, and its headers are
  then included textually. Whether the error appeared depended on the import
  order. (#GH252028)

- Clang now diagnoses uses of a function template specialization that becomes
  an immediate function once its template is defined.
  
- Clang no longer rejects immediate-escalating expressions in constexpr member
  functions of class templates.

- Fixed a crash when `__make_signed` or `__make_unsigned` is applied to an enumeration type 
  that is still incomplete. (#GH255964)

- Fixed a crash when `co_await` is used with an awaiter whose `await_ready` is consteval. (#GH255935)

#### Bug Fixes to AST Handling

- `Expr::HasSideEffects` no longer crashes on a result-dependent `_Generic`
  selection, such as one whose controlling expression contains errors.
  (#GH245254)

- Fixed a non-deterministic ordering of unused local typedefs that made
  serialized PCH/AST files and `-Wunused-local-typedef` diagnostics
  non-reproducible across runs. (#GH209639)

- Fixed temporaries in a default argument being destroyed too late when the
  default argument was instantiated in one module or PCH and used from another.
  (#GH68702)

- `FunctionDecl::getReturnTypeSourceRange()` now returns correct source
  location of a trailing return type. (#GH162649)

- Added missed information to the AST node representing the member function
  when calling a explicit object member function. (#GH218829)

- Fixed a crash when encountering C2y labeled `break`/`continue` statements
  in a statement expression within a `switch` condition. (#GH184060)

- Fixed a crash when attaching documentation comments (for example under
  `-Wdocumentation` or `-fparse-all-comments`) to a declaration group that spans
  multiple files, such as when a declaration uses a macro defined in an
  included header.

- Fixed incorrect comparisons between `ObjCProtocolLoc` nodes stored in a
  `DynTypedNode`. This subsequently fixes incorrect nodes found by
  `ASTContext::getParents()` for an `ObjCProtocolLoc`.

#### Miscellaneous Bug Fixes

- Fixed `clang-cl` optimization options such as `/O1`, `/O2`, and
  `/Ox` being ignored when compiling HIP device code or using a non-MSVC
  host toolchain. Macro definitions using `#` as the value separator and
  `/permissive` options are also translated consistently for host and device
  compilation.

#### Miscellaneous Clang Crashes Fixed

- Fixed a crash during code generation when builtin templates such as
  `__type_pack_element` or `__make_integer_seq` were used as template
  template arguments of emitted entities. (#GH232739)

- Fixed crashes when `_Pragma` is used inside another pragma. (#GH225035)
- Fixed a crash when processing Microsoft `__pragma(mark ...)` directives. (#GH246801)
- Fixed a crash in preprocessor conditionals containing `_Pragma`.
- Fixed a crash when recovering from a trailing comma in a vectorization width
  hint, such as `#pragma clang loop vectorize_width(4, )`.
- Fixed a crash when Microsoft extensions were enabled and an unterminated
  `__identifier` expression reached the end of a preprocessing directive or
  source file. (#GH222310)
- Fixed a crash in CTAD for type alias templates when the aggregate deduction guide could not be resolved. (#GH206994)
- Fixed a crash when instantiating an invalid dependent friend destructor declaration in a class template. (#GH210234)
- Fixed an assertion failure when the dynamic initializer of a global variable
  takes the address of a file-scope compound literal whose initializer is only
  constant under constant-evaluation rules, such as `__builtin_constant_p` of a
  non-constant expression. The elements of a file-scope compound literal are now
  evaluated once in Sema and the results are stored in the AST. (#GH212106)
- Fixed an assertion failure in `-extract-api` when a documentation comment
  contains invalid UTF-8. (#GH212393)
- Fixed a crash in codegen on 32-bit targets caused by a struct too large to
  represent in `size_t`. The `err_struct_too_large` check now scales the
  threshold to the target's `size_t` width instead of using a fixed
  threshold of `1 << 60` regardless of the target.
- Fixed a crash when generating fake uses for parameters of bodyless destructors with `-fextend-variable-liveness`.
- Fixed a crash when filling in the ``TypeLoc`` for an ``AttributedType``
  that was inherited from a different declarator, for example when
  ``__typeof__`` resolves to the type of another, already-processed
  declaration. (#GH217489)
- Fixed a crash on nested assembler dialect alternatives (`{a{b}}`) in an inline
  asm string. (#GH204773)
- Fixed a crash when the constant evaluator default-constructed or copied a
  very large array, such as a local ``T s[0xFFFFFFFF][0]`` of an empty class
  ``T``. Such evaluations now fail once the element count exceeds the
  ``-fconstexpr-steps`` limit, as they already did for ``new``. (#GH173728)
- Fixed an assertion failure when instantiating a block that captures
  `this` via a member access through a dependent base class.
- Fixed an assertion failure when diagnosing a constant expression that
  accesses a vector element through a past-the-end or null pointer. (#GH220256)
- Fixed `DiagnoseUnguardedAvailability::TraverseIfStmt` dereferencing a nullptr
  on `if consteval {}`. (#GH220004)
- Fixed an assertion when the `dim` argument to an OpenACC `gang` clause
  evaluated to a value not representable by a signed integer, such as an
  unsigned wrap around. (#GH221418)
- Fixed an assertion failure when a method or function definition follows an
  Objective-C `@implementation` that was ended by a nested `@interface`,
  `@protocol` or `@implementation` before its `@end`. (#GH209503)
- Fixed use-after-free with annotate attribute on a C++ class method with a this-adjusting thunk.
- Fixed an assertion failure in the Itanium mangler when a template template
  parameter substituted through an alias template is used as the base of an
  unresolved name, such as `TT<T>::value` in a non-type template parameter's
  type. (#GH88592)
- Fixed an assertion failure that caused clangd to crash on preprocessor
  directives that contain an undefined identifier and end inside an unfinished
  subexpression, e.g. due to unclosed parenthesis. (#GH226555)
- Fixed an assertion when emitting base destructor as alias on targets (such
  as AVR) which have different address spaces for code and data. (#GH236285)
- Fixed an assertion failure in the Itanium mangler when a CUDA or HIP kernel
  is used as a template argument, or is named in an expression in a function
  template signature.

### OpenACC Specific Changes

### OpenCL Specific Changes

- Extensions ``cl_khr_extended_bit_ops``, ``cl_khr_integer_dot_product``,
  ``cl_khr_subgroup_extended_types``, ``cl_khr_subgroup_rotate``,
  ``cl_khr_subgroup_shuffle``, and ``cl_khr_subgroup_shuffle_relative`` are
  promoted to core features in OpenCL C 3.1. A target claiming OpenCL C 3.1
  conformance without supporting one of these features is now diagnosed.

### Target Specific Changes

#### AMDGPU Support

- Deprecated the following builtins in favor of `__builtin_amdgcn_ballot_w32` or
  `__builtin_amdgcn_ballot_w64`:
  - `__builtin_amdgcn_uicmp`
  - `__builtin_amdgcn_uicmpl`
  - `__builtin_amdgcn_sicmpl`
  - `__builtin_amdgcn_fcmp`
  - `__builtin_amdgcn_fcmpf`

- Removed support for the `r600` target (TeraScale GPUs), including the
  `__R600__` predefined macro and the `__builtin_r600_*` builtins.

#### BPF Support

- Added `-mcpu=v5` and the `__BPF_FEATURE_HMUL` predefined macro for unsigned
  and signed high-half multiply instructions.

#### DirectX Support

- `clang-dxc` and HLSL support are now enabled by default, following the
  promotion of the DirectX backend to an official LLVM target.

#### Hexagon Support

- The HMX extensions (Hexagon Matrix eXtensions) are now supported, up to
  the version 85. HMX is used to accelerate machine learning workloads by
  implementing matrix multiplication and convolution operations. HMX can
  be programmed using builtins/intrinsics/inline assembly blocks.
  HMX is enabled with the `-mhmx` command line option or the `+hmx` feature.

#### NVPTX Support

#### X86 Support

- Support `AVX10_V2_AUX` ISA (`-mavx10v2aux`).
- Support `AVX10_V1_AUX` ISA (`-mavx10v1aux`).
- Support ACE FP16/FP32 outer product ISAs (`-maceopfp16`, `-maceopfp32`).
- Support `AVX10.3` ISA (`-mavx10.3`), including the `VPINTERLEAVE`
  intrinsics.
- Support `AVX10_VPMLDSABFLYDQ` ISA (`-mavx10vpmldsabflydq`).
- `__FLT_EVAL_METHOD__` is now 0 instead of 2 when SSE is disabled and float
  and double are not evaluated in x87 registers: when x87 is also disabled, for
  example with `-mno-sse -mno-x87`, `-mgeneral-regs-only` or `-march=lakemont`,
  matching GCC, or when the `soft-float` target feature is set. `-msoft-float`
  does not set that feature on x86 and still gives 2. `-ffp-eval-method=source`
  no longer warns in these configurations. (#GH198405)
- `_directstoreu_u64` now takes an `unsigned long long` value instead of
  `unsigned long`, matching GCC and the Intel Intrinsics Guide. Previously the
  upper 32 bits of the value were dropped on targets where `long` is 32-bit,
  such as 64-bit Windows, and constant arguments could crash the backend.
- The mask argument of `_mm_mask_sqrt_sh` and `_mm_maskz_sqrt_sh` is now
  `__mmask8` instead of `__mmask32`, matching GCC and the Intel Intrinsics
  Guide.
- `-march=razorlake` is now supported.

#### Arm and AArch64 Support

- Added support for the following Arm processors (command-line identifiers in
  parentheses):

  - C2-Pro (`c2-pro`).
  - C2-Ultra (`c2-ultra`).
  - Neoverse N4 (`neoverse-n4`).

- Assembler/disassembler support has been added for Armv9.8-A (2026)
  architecture extensions.

- Added support for pointer authentication discrimination of C++ virtual table
  pointers stored in VTTs via the `-fptrauth-vtt-vtable-pointer-discrimination`
  option.

- Added support for the `aarch64-unknown-uefi` target triple. Like
  `x86_64-unknown-uefi`, it follows the Microsoft ABI conventions (LLP64,
  Microsoft C++ ABI, `char *` based `va_list`) and links with `lld-link`.

- `__ARM_SIZEOF_WCHAR_T` now matches the size of `wchar_t`. It was 4 on Arm and
  AArch64 Windows, where `wchar_t` is 2 bytes.

#### Android Support

- Enabled PAC and BTI by default for AArch64 Android targets.

#### Windows Support

- `clang-cl` now supports `/std:c++23` in accordance with the release of MSVC
  Build Tools version 14.52. `/std:c++23preview` is now an alias of `/std:c++23`.

- Clang now accepts ``_except`` as an alias for ``__except`` in SEH handler
  position when ``-fms-compatibility`` is enabled, matching the existing
  ``_try``, ``_finally``, and ``_leave`` aliases. ``_except`` remains an ordinary
  identifier outside that context.

- More MSVC intrinsics are now available on 32-bit Arm, such as
  `_CountLeadingZeros`, `_InterlockedAdd` and `_MulHigh`.

- Fixed ``setjmp`` on 32-bit Arm passing the frame pointer, rather than the
  stack pointer as it was on entry to the function, as the frame value the CRT
  stores in the ``jmp_buf``. Clang now uses ``llvm.sponentry`` there, as it
  already did on AArch64.

- `_ReadBarrier`, `_WriteBarrier` and `_ReadWriteBarrier` are now available on
  32-bit Arm, as on x86 and AArch64.

- Fixed a bug where Clang did not match the MSVC ABI on Arm64 when an
  over-aligned base class is followed by another base class. MSVC on Arm64 (but
  not Arm64EC or x64) reuses the tail padding of the over-aligned base for the
  subsequent base; Clang now does the same.
  ([#210174](https://github.com/llvm/llvm-project/issues/210174))

- `_AddressOfReturnAddress` is now available on 32-bit Arm.

- Fixed ``/hotpatch`` with LTO, where objects were not marked as hotpatchable,
  so ``/FUNCTIONPADMIN`` didn't pad their functions.

- `__attribute__((pcs("aapcs-vfp")))` is now accepted without a warning on
  32-bit Arm Windows, where it is the default calling convention.

- The `__interface` tag specifier now implicitly applies `__declspec(novtable)`
  to the declaration, which matches the documented behavior of the keyword. #GH232046

- Clang now matches MSVC behavior regarding the handling of duplicate header
  search paths when run via the `clang-cl` driver (by default) or with the
  `-fheader-search=microsoft` option otherwise. Historically, Clang has
  mimicked GCC behavior in which user search paths are ordered before system
  search paths, user search paths that duplicate a (later) system search
  path are ignored, and search paths that duplicate an earlier search path of
  the same user/system kind are ignored. This ordering is not compatible with
  the ordering that MSVC uses when paths are duplicated across `/I` options
  and the `INCLUDE` environment variable.

  The order that MSVC uses and that Clang now replicates when the
  `-fheader-search=microsoft` option is enabled follows.

  - Paths specified by the `/I` and `/external:I` options are processed in
    the order that they appear. Paths specified by `/I` that duplicate a path
    specified by `/external:I` are ignored regardless of the order of the
    options. Paths specified by `/I` that duplicate a path from a prior `/I`
    option are ignored. Paths specified by `/external:I` that duplicate a
    path from a later `/external:I` option are ignored.

  - Paths specified by `/external:env` are processed in the order that they
    appear. Paths that duplicate a path from a `/I` or `/external:I` option
    are ignored regardless of the order of the options. Paths that duplicate a
    path from a prior `/external:env` option or an earlier path from the same
    `/external:env` option are ignored.

  - Paths specified by the `INCLUDE` environment variable are processed in
    the order they appear. Paths that duplicate a path from a `/I`,
    `/external:I`, or `/external:env` option are ignored. Paths that
    duplicate an earlier path in the `INCLUDE` environment variable are
    ignored.

  - Paths specified by the `EXTERNAL_INCLUDE` environment variable are
    processed in the order they appear. Paths that duplicate a path from a
    `/I`, `/external:I`, or `/external:env` option are ignored. Paths that
    duplicate a path from the `INCLUDE` environment variable are ignored.
    Paths that duplicate an earlier path in the `EXTERNAL_INCLUDE`
    environment variable are ignored.

  Support for the `INCLUDE` and `EXTERNAL_INCLUDE` environment variables is
  only provided when using the `clang-cl` driver.

  The `-fheader-search=gcc` option can be used to opt in to GCC duplicate
  header search path handling (which remains the default behavior for the GCC
  compatible drivers).

#### LoongArch Support

- `loongarch32-*-none-elf` and `loongarch64-*-none-elf` targets now use the
  bare-metal toolchain, like other bare-metal targets. The linker is run
  directly instead of through `gcc`, and host include directories are no
  longer searched.

#### RISC-V Support

- Added CodeGen support for the ACLIC v0.20 `preemptible` and `push-pop`
  interrupt attribute kinds.

- Fixed a bug where the `interrupt` attribute did not accept `machine` together
  with both `SiFive-CLIC-preemptible` and `SiFive-CLIC-stack-swap`.

- Added a new warning when the same interrupt type is specified more than
  once in a RISC-V `interrupt` attribute.

- SiFive CLIC preemptible interrupt handlers now support frame pointers.

- Added `-march=native` for better compatibility with ARM, AArch64, and X86. This
  option will be treated like `-mcpu=native` if `-mcpu` is not present. If
  `-mcpu` is present, the ISA will be selected from the host CPU and the tune
  CPU will be selected from `-mcpu`.

- The handling of __int128 arguments with the LP64E ABI now matches gcc.

#### CUDA/HIP Language Changes

- HIP compilations now search `include/hipccl` and `include/libhipcxx` in the selected
  ROCm installation when those directories exist. This allows headers such
  as `<cuda/std/atomic>` to be found in either layout. Use `-nogpuinc` to omit
  these SDK search paths.

- Clang now rejects RTTI operations (`typeid` and `dynamic_cast`) in HIP and
  CUDA device code. Previously these were silently ignored, potentially causing
  link-time failures. `dynamic_cast<void*>` is still allowed because it does not
  use RTTI.

- On FreeBSD, `--hip-link` and links with HIP inputs now add the HIP runtime
  library (`libamdhip64.so`) as on Linux, so `-lamdhip64` no longer has to be
  passed by hand. Similarly, `-fsycl` now adds the SYCL runtime library
  (`libLLVMSYCL.so`).

#### CUDA Support

- `--[no-]offload-embed-virtual-arch` now also controls PTX, behaving like
  `--[no-]cuda-include-ptx=all`.

- Fixed argument-dependent lookup for CUDA and HIP kernel launches, including
  calls to kernels declared as hidden friends. (#GH45327)

- Fixed missing diagnostics for wrong-side functions reached through constructor
  and member initializers, as well as inherited constructors. (#GH118415)

- Fixed a CUDA miscompile caused by lambdas in reopened namespaces receiving
  the same mangled name. (#GH231096)

- Added `--cuda-emit-nvcc-abi` to emit the NVCC-compatible host registration ABI
  (`__cudaRegisterLinkedBinary`).

- Removed the `-Wcuda-compat` warning about a parenthesized argument to
  `#pragma unroll` in CUDA and HIP. The warning matched `nvcc` before CUDA 8.0,
  when the unroll factor had to be a literal; CUDA 8.0 added support for
  integral constant expressions, and both `#pragma unroll N` and
  `#pragma unroll (N)` are now documented and generate identical code. The
  warning is therefore obsolete.

- Fixed CUDA built-in variables such as `threadIdx` and `blockDim` being incorrectly treated as having side effects in assumptions. (#GH181340)

- Clang now provides device-side definitions of `__cxa_pure_virtual()` and
  `__cxa_deleted_virtual()`; previously, any (potential) call to a pure/deleted
  virtual function that could not be optimised out would cause the program to
  fail to assemble. This is now fixed. (#GH49183) (#GH67533)

- External CUDA kernel declarations now use the correct calling convention. (#GH118212)

- Fixed `__dp4a`, `__dp2a_lo` and `__dp2a_hi` producing unresolved extern
  functions with CUDA 13.4 and newer. Added `__nvvm_idp4a_*` and
  `__nvvm_idp2a_*` builtins. (#GH233434)

- CUDA compilations now add the `include/cccl` directory of the selected CUDA
  installation to the header search path when it exists. From CUDA 13.0 on,
  libcu++, CUB and Thrust are in that directory, and toolkit headers such as
  `cooperative_groups.h` include them. The `-nogpuinc` option disables this
  path together with the other CUDA include paths.

#### AIX Support

#### NetBSD Support

#### WebAssembly Support

- Added `__builtin_wasm_memory_copy` and `__builtin_wasm_memory_fill` builtins
  for the WebAssembly `memory.copy` and `memory.fill` bulk memory instructions.

- Fixed a "function signature mismatch" trap at program exit when destroying a
  temporary that is bound to a reference with static or thread storage
  duration. (#GH45221)

#### AVR Support

#### SystemZ Support

### DWARF Support in Clang

### Floating Point Support in Clang

- Added support for the `__builtin_iseqsig` builtin, which GCC also provides,
  for implementing the C23 `iseqsig` macro. It compares its arguments for
  equality like `==`, but is a signaling comparison: it raises the "invalid"
  floating-point exception if either argument is a NaN. Like GCC's, it never
  sets `errno`, so it implements the macro only when `errno` need not be set
  for a domain error (`math_errhandling & MATH_ERRNO` is zero, as with
  `-fno-math-errno`).

### Fixed Point Support in Clang

### AST Matchers

### clang-format

- Add `RegroupByDirectory` value to `IncludeBlocks` to group includes by
  category priority and top-level directory.
- Add `SpacesInBlockComments` option to control spacing after `/*` and
  before `*/` in ordinary block comments.
- Add `AfterRequiresExpression` sub-option of `BraceWrapping` to wrap the
  body of requires expressions. It is enabled by the `Allman`, `Whitesmiths`,
  and `GNU` styles of `BreakBeforeBraces`.
- Add `AtEndOfBlock` sub-option of `KeepEmptyLines` to control the number of
  empty lines kept at end of blocks.
- `QualifierOrder` now supports `typedef`, `consteval`, `constinit`,
  `thread_local`, `extern`, `mutable`, `signed`, `unsigned`, `long`, `short`,
  and `explicit` declaration specifiers.
- Extend `IndentAccessModifiers` with `AfterFirstAccessModifier` to indent
  members before the first explicit access modifier by one level. Existing
  configuration values `true` and `false` remain supported.
- Recognize `.mts` and `.cts` files as TypeScript, including in
  `git-clang-format` and `clang-format-diff.py`. The latter also now includes
  `.mjs` and `.cjs` files by default.
- Add `NonAnonymous` option to `NamespaceIndentation` to indent declarations inside
  named namespaces while leaving anonymous namespaces unindented.
- Recognize `.cu` files as source files by default when determining
  the main header during include sorting.

### libclang

- visit identifier initializers in lambda capture as VarDecl instead of VariableRef. Warning: this changes behaviour.
- add unary operator handling to `clang_getCursorSpelling()`.
- `clang_getCursorReferenced()` now resolves references to members of
  dependent types, such as `this->size()` in a class template deriving from
  `A<T>`, using the same heuristics as clangd. This also affects
  `clang_getCursorDefinition()` and `clang_findReferencesInFile()`.
- `clang_getCursorSpelling()` now returns the member's name for such a
  reference, and `clang_getCursorLocation()` returns the location of the name
  rather than the start of the expression, even when the reference can't be
  resolved.

### Code Completion

- Parameters declared with a `decltype` are now presented as the type the
  `decltype` resolves to, e.g. `set_x(int val)` rather than
  `set_x(decltype(x) val)`. This affects the completion strings produced by
  libclang as well as those used by clangd.

- Members inherited from a dependent base class that is named through an alias
  template are suggested by code completion when relevant.

### Static Analyzer

% comment:
% This is for the Static Analyzer.
% Subsections (using `####`), in this order, only when they have content:
%   - New checkers and features
%   - Crash and bug fixes
%   - Improvements
%   - Moved checkers
%   - Removed checkers
%   - Diagnostic changes

#### New checkers and features

- Introduced the `core.StackUseAfterScope` checker to detect uses of pointers to local variables after their scope has ended, including passing such dangling pointers to functions. See the {ref}`documentation <core-stackuseafterscope>`. (#GH31291, #GH56823, #GH209278, #GH211045, #GH211552, #GH211818, #GH215409, #GH216688, #GH233889)
- The `unix.Stream` checker now reports alternating reads and writes on a stream without an intervening flush or positioning call (SEI-CERT FIO39-C). See the {ref}`documentation <unix-stream>`. (#GH229134)
- `[[clang::suppress("checker.Name")]]` now suppresses only reports from the named checker or checker package (for example `"core"` or `"core.NullDereference"`). Previously, string arguments were ignored and had no effect. Code that already passes a string that happens to match a Static Analyzer checker name will now have those reports suppressed. Bare `[[clang::suppress]]` and `[[gsl::suppress]]` are unchanged. See the [documentation](AttributeReference.md#suppress). (#GH247788)
- Added the {ref}`unitybuild-file-extensions <analyzer-option-unitybuild-file-extensions>` analyzer config option to opt in to analyzing functions from files `#include`d into unity (jumbo) build TUs. It takes semicolon-separated extensions with leading dots, for example `-analyzer-config 'unitybuild-file-extensions=.cpp;.cc'`. It is empty by default, preserving the previous behavior. (#GH242339)
- The `ownership_takes` and `ownership_holds` attributes can now name the implicit C++ `this` parameter. With `-analyzer-config unix.DynamicMemoryModeling:Optimistic=true`, the {ref}`unix.Malloc <unix-malloc>` checker models them, catching use-after-free and double-free bugs of objects released by their own methods. See the [documentation](AttributeReference.md#ownership-holds-ownership-returns-ownership-takes-clang-static-analyzer). (#GH251709, #GH251710)

#### Crash and bug fixes

- Fixed crashes when a macro whose value the analyzer reads, such as `EOF` or `O_NONBLOCK`, is defined as empty or as an integer that does not fit into `int64_t`. (#GH246164)
- Fixed a crash when analyzing a call to `pthread_mutex_lock` or `pthread_mutex_trylock` on a path guarded by contradictory bitwise conditions, such as `if ((x & 137) == 2 && ((x & 137) & 8))`. (#GH210912)
- Fixed a crash when analyzing code that accesses elements of matrix types (declared with `__attribute__((matrix_type(...)))`), such as `m[0][0]`. (#GH237351)
- Fixed a crash when analyzing code that converts a pointer to `std::nullptr_t`, for example with `__builtin_bit_cast(std::nullptr_t, ptr)`. (#GH251993)
- Fixed a crash when destroying a multidimensional array of objects whose inner dimension is declared through a `typedef` or `using` alias, such as `typedef T Row[2]; Row arr[2];`. (#GH221220)
- Fixed a crash in `unix.StdCLibraryFunctions` when the code defines `ssize_t` as a floating-point or other non-integer type. (#GH209436)
- Fixed a crash in `core.BitwiseShift` when shifting by an amount the analyzer knows to be at least 2^63, for example `x >> t` after a check like `if (t < 18000000000000000000ULL) return;`. (#GH218867)
- Fixed a crash in the `unix.cstring` checkers when the code declares its own function named `memset` whose parameters differ from the standard one, for example with a reference as its last parameter. (#GH228865)
- Fixed a crash in `optin.performance.Padding` on a lambda inside the `noexcept` specifier of a function with an `auto` parameter, such as `void f(auto &&fn) noexcept(noexcept([_ = fn] {}))`. (#GH232874)
- Fixed a crash in the alpha iterator checkers when incrementing or decrementing an iterator whose position the analyzer knows exactly. (#GH232622)
- Fixed a crash in `optin.mpi.MPI-Checker` when `MPI_Wait` is called on a request in a recursive function, or on a path the analyzer explores more than once. (#GH64647)
- Fixed crashes when writing reports with `-analyzer-output=sarif` or `-analyzer-output=html`, for bug paths ending inside a macro expansion or involving implicit copy constructors, such as `auto [a] = arr;` on an array of structs. A SARIF crash aborted writing the whole file. (#GH214462, #GH214463)
- Fixed several crashes of the unsupported Z3 constraint manager (`-analyzer-constraints=unsupported-z3`) on code using `_BitInt(N)` or `_Atomic` integers, and a bug that dropped constraints that were still needed. (#GH210525, #GH212050, #GH215240, #GH253371)
- Fixed false positive memory leak reports of `cplusplus.NewDeleteLeaks` when an object that owns heap memory initializes a lambda capture, an array element or an aggregate member, such as `[c = std::make_shared<int>(10)] {}` or `std::array<std::shared_ptr<T>, 2> a{make(), make()};`. The latter became common with libc++ 23.1. (#GH55219, #GH219810)
- Fixed a false negative where the value of an expression containing both `&&` and `||`, such as `bool c = (b && b || b && b);`, was forgotten too early, so for example a later division by zero was not reported. (#GH227349)
- The analyzer now evaluates several constructs in the correct order: lambda init-captures in their declaration order, the right-hand side of compound assignments (such as `+=`) before the left-hand side, the begin iterator of range-based `for` loops before the end iterator, and the ends of lifetimes in the reverse order of declarations. (#GH211877, #GH212115, #GH233806, #GH233815)
- Fixed a bug where a call to an unknown function could leave some memory regions with their old values instead of invalidating them, for example a local variable captured by reference in a lambda passed to the call. Which regions were affected depended on the memory layout, so the results could differ between runs. (#GH255602)
- Fixed a false negative where the analyzer lost paths after a condition it could not reason about, such as checking whether a pointer points into a local array with `p >= mem && p < mem + sizeof(mem)`, so bugs on the remaining paths were missed. (#GH255210)
- Fixed a false positive in `core.NullDereference` for reversed ("Yoda") null checks like `nullptr == &p->field`. (#GH206798)
- Fixed a false negative in `core.builtin.BuiltinFunctions` for `__builtin_*_overflow` when an operand is wider than twice the result type. (#GH214553)
- Fixed a false positive in `security.ArrayBound` when indexing arrays of zero-sized elements. (#GH218712)
- Fixed a false positive in `unix.StdCLibraryFunctions` for `mmap` with `MAP_ANON` and a Mach VM tag on Darwin; the `fd` argument of `mmap` is no longer constrained on Darwin. (#GH219568)
- `unix.StdCLibraryFunctions` now matches C library functions regardless of `restrict` qualifiers. This fixes false negatives with C libraries that omit them, such as the MSVC UCRT `fopen`. (#GH236747, #GH238383)
- Fixed a false positive in `alpha.deadcode.UnreachableCode` in CTU mode when the analysis budget is exhausted. (#GH219225)
- Fixed a false negative for lambdas with explicit object parameters (`this auto self`), where captured variables were not resolved, so for example `core.DivideZero` did not report. (#GH218708)
- Fixed a false negative in `deadcode.DeadStores` when the assigned variable is parenthesized, like `(value) = input;`. (#GH227176)
- Fixed a false positive in the `deadcode.DeadStores` checker where dead stores to the placeholder variable `_` were reported. (#GH250237)
- Fixed a false negative in `optin.cplusplus.UninitializedObject` where reports were suppressed for objects constructed in later loop iterations. (#GH244849)
- Fixed false negatives in `unix.BlockInCriticalSection` for `mtx_timedlock`, which was recognized with the wrong number of arguments. (#GH237154)
- Fixed a false positive in `unix.BlockInCriticalSection` that treated `std::weak_ptr::lock` as locking a mutex. (#GH233953)
- Fixed a regression in the `alpha.unix.PthreadLock` checker, introduced in Clang 11, where a zero return value of the XNU try-lock functions (`lck_mtx_try_lock`, `lck_rw_try_lock_exclusive` and `lck_rw_try_lock_shared`) was treated as a successful acquisition instead of a non-zero one. (#GH246175)
- Fixed a false positive in `optin.mpi.MPI-Checker` for nonblocking collectives it did not recognize. (#GH208107)
- Fixed the prefix increment and decrement of iterators whose operators are free functions in the alpha iterator checkers. (#GH240764)
- Fixed predefined library functions containing `_` (such as `objc_read_weak`) falsely matching unrelated C library functions (such as `read`). The C23 `memset_explicit` is now modeled explicitly by the `unix.cstring` checkers. (#GH244425)
- Fixed the off-by-default {ref}`aggressive-binary-operation-simplification <analyzer-option-aggressive-binary-operation-simplification>` analyzer config option wrongly cancelling out symbols in additions (for example folding `x + x` to `0`), and made it respect the symbol complexity limit. (#GH237160, #GH227367)
- The analyzer no longer evaluates the operand of `noexcept` and no longer drops paths through it. (#GH254770)

#### Improvements

- The analyzer is faster and uses less memory. On a random sample of 20 LLVM and Clang source files, analyzed with the default checkers of `clang --analyze` on an Apple M2 Max, analysis takes 25% less time and 7% less peak memory on average (geometric mean; 9-40% less time and 2-14% less memory per file), with unchanged results. (#GH244626, #GH244655, #GH244659, #GH244748, #GH244771, #GH244841, #GH244843, #GH244845, #GH244848, #GH244849, #GH244863, #GH244865, #GH244866, #GH245070, #GH245071, #GH245166, #GH245167, #GH245630, #GH245674, #GH245795, #GH245798, #GH246072, #GH246313, #GH246433, #GH246441, #GH246446, #GH246458)
- Bug report construction is faster, because equivalent bug report visitors are now deduplicated. (#GH249927)
- Fixed a rare source of nondeterminism: the analyzer could explore the same code differently between runs of the same `clang` binary, depending on the memory layout (for example with different memory allocator settings). (#GH255603)
- The CFG lifetime-end elements are now enabled by default, so the analyzer models the end of an object's lifetime without explicitly passing `-analyzer-config cfg-lifetime=true`. See the {ref}`documentation <analyzer-option-cfg-lifetime>`. (#GH228228)
- Calls to `final` virtual methods, or to virtual methods of `final` classes, are now inlined without also splitting a path for an unknown override. (#GH222960)
- Function addresses in constant initializers are now modeled, so calls through `const` function pointers can be resolved and inlined. (#GH216983)
- The `unix.cstring` checkers now model `strchr`, `strrchr`, `strchrnul`, `memchr`, `strstr` and `strpbrk`, and evaluate them precisely when all arguments are constants. (#GH203260, #GH209905, #GH213281)
- The `security.ArrayBound` checker now also reports potential underflows with tainted offsets. See the {ref}`documentation <security-arraybound>`. (#GH216077)
- The `security.ArrayBound` checker now suppresses reports on the idiomatic past-the-end pointer expression `&array[size]` only when `size` is known to equal the element count. Previously, it was also suppressed when `size` could be either negative or the element count. (#GH214540)
- The lock-order-reversal check in `alpha.unix.PthreadLock` is now disabled by default. It can be re-enabled with the `alpha.unix.PthreadLock:WarnOnLockOrderReversal` checker option. See the {ref}`documentation <alpha-unix-pthreadlock>`. (#GH202452)
- The reports of `core.NullPointerArithm` no longer stop the analysis on the path. (#GH246710)
- The heuristics implemented in `CallEvent::argumentsMayEscape` (for example, a pointer-to-const passed together with a callback, or to `pthread_setspecific` or `funopen`) no longer affect invalidation (discarding knowledge about a pointee that may have been overwritten) and only affect the checkers that check dynamic memory use (e.g. `unix.Malloc` or `cplusplus.NewDelete`). (#GH222438)
- The `alpha.core.UseAfterLifetimeEnd` checker is now documented, no longer reports false positives during destruction or for stack frames that are no longer live, and its reports explain which `[[clang::lifetimebound]]` parameter the value is bound to. See the {ref}`documentation <alpha-core-useafterlifetimeend>`. (#GH207052, #GH210801, #GH212158, #GH213779, #GH215651, #GH215905, #GH218272)
- Checker callbacks now run in a more regular order, which may affect out-of-tree checkers: `check::EndFunction` callbacks are chained like other callbacks instead of each forking a path; `PostStmt<CXXDeleteExpr>` now runs after the delete is modeled; `PostStmt` of unary and binary operators now sees the effect of eager assumptions; and `PreStmt<DeclStmt>`/`PostStmt<DeclStmt>` are now invoked for more `DeclStmt`s. (#GH220970, #GH215828, #GH239123, #GH250134)
- `CheckerContext::addTransition` and the node creation functions got more consistent in how they choose the predecessor state and how they report failures, returning null instead of a sink for infeasible states. (#GH218472, #GH218970, #GH234123, #GH241415)
- About 100 NFC changes simplified and modernized the engine and the checkers. Most notably, the `NodeBuilder` machinery was removed in favor of creating exploded nodes directly, sink and error nodes are now created through `CheckerContext::addSink`, and the bounds checking logic of `security.ArrayBound` became a reusable library. Others reduced header dependencies and adopted the LLVM range helpers.
- `cplusplus.NewDelete` and related checkers now model `__builtin_operator_new` and `__builtin_operator_delete`, through which libc++ and libstdc++ allocators allocate. This matters when standard containers are inlined, e.g. with `-analyzer-config c++-container-inlining=true`.

#### Moved checkers

- The `alpha.cplusplus.UseAfterLifetimeEnd` checker was renamed to `alpha.core.UseAfterLifetimeEnd`. See the {ref}`documentation <alpha-core-useafterlifetimeend>`. (#GH216739)

#### Removed checkers

- The `alpha.unix.SimpleStream` demo checker was removed. The {ref}`unix.Stream <unix-stream>` checker covers its functionality. (#GH238415)

#### Diagnostic changes

- For self-assignments during initialization (`T v = v;`), `core.uninitialized.Assign` will not report them as uninitialized accesses (except C++ reference types), and the checks will be delayed until the first accesses of these variables; `deadcode.DeadStores` will not report them as dead stores. (#GH187530)
- The diagnostics of the Clang Static Analyzer no longer have two spaces after a sentence ending, and the diagnostics that contained multiple sentences got turned into single sentences using `;`. The RFC for these changes can be found [here](https://discourse.llvm.org/t/rfc-standardization-of-reports-sentence-spacing/92428). (#GH228777, #GH236804, #GH237410)
- `core.CallAndMessage` now explains why an uninitialized argument is a problem. (#GH211038)
- `core.uninitialized.Assign` now names the field in default and implicit assignment operators. (#GH208173)
- Path notes now print the literals of comparisons with the signedness of the compared value, so an unsigned variable is no longer described as being equal to `-1`. (#GH219136)
- The notes of `optin.cplusplus.UninitializedObject` are now emitted in source order, instead of a nondeterministic one. (#GH214208)
- The bug types of the `unix.cstring` checkers got more descriptive names, which may change the bug type field of plist and SARIF outputs; the categories are unchanged. (#GH219699)
- `security.ArrayBound` now describes a symbolic memory region that was later deduced to be on the heap as "the region" instead of "the heap area" in its warnings. (#GH213991)

(release-notes-sanitizers)=

### Sanitizers

- Sanitizer Special Case Lists (`-fsanitize-ignorelist`) and warning
  suppression mappings (`--warning-suppression-mappings`) now recognize version
  6 of the Special Case List format (indicated by `#!special-case-list-v6`),
  which disallows entries without a preceding section header instead of placing
  them in the implicit `[*]` section.
- Added the `typefunchash` and `typefunchashpointersplit` token assignment
  modes for `-fsanitize=alloc-token`, selected with
  `-Xclang -falloc-token-mode=<mode>`. These modes derive token IDs from both
  the allocated type and the name of the function containing the allocation.
- Fixed `-fsanitize-cfi-icall-experimental-normalize-integers` to only
  normalize `cfi-icall` and `kcfi` function type metadata, leaving C++ class
  vtable, member-pointer, and `-fexperimental-call-graph-section` metadata
  canonical so whole-program devirtualization works reliably. (#GH242466)

### Python Binding Changes

- Fixed a crash (`SIGFPE`) when traversing an AST via the visitor callbacks
  (e.g. `Cursor.get_children`) on s390x. The callbacks now return a full
  register word so the return value is correctly extended, working around a
  `ctypes` bug (https://github.com/python/cpython/issues/156933) that left the
  high bytes of the return register uninitialized.
- Add support for retrieving unary operator information through `Cursor.unary_operator()`.

### OpenMP Support

- Fixed a device compilation assertion failure when compiling OpenMP `target`
  regions for an offload target with `-fopenmp-enable-irbuilder`, caused by
  duplicate host offload metadata. (#GH242591)
- `atomic` constructs in target device code now use device scope instead of
  system scope, matching the OpenMP 6.0 default when no `memscope` clause is
  given.
- Added the `ompx_fast_fp_atomics` (alias `ompx_unsafe_fp_atomics`) and
  `ompx_safe_fp_atomics` hints for the `atomic` construct. They override
  `-f[no-]atomic-ignore-denormal-mode` (`-m[no-]unsafe-fp-atomics`) for a
  single construct.
- An OpenMP `atomic` construct no longer emits a call to `__kmpc_flush` after
  the atomic operation. The lowering of the atomic operation in LLVM already
  specifies the memory ordering, so the explicit flush is redundant. Code that
  inadvertently relied on the `seq_cst` ordering given by `__kmpc_flush` may
  need revision. The flush after a `seq_cst` atomic construct is kept for
  `-fopenmp-version=45` and lower.
- The `atomic update` construct now uses acquire-release ordering from OpenMP
  5.1 on rather than `release`, with `requires atomic_default_mem_order(acq_rel)`.
- Fixed an OpenMP `requires` directive read from a PCH or module losing its effect on
  semantic checks, which caused spurious `reverse_offload` errors.
- Fixed a crash on `cancel taskgroup` inside a `masked taskloop` directive. (#GH154552)
- Added parsing and semantic analysis for the OpenMP 6.0 `taskgraph`
  directive. Code generation is not supported yet.
- Added the OpenMP 6.1 `#pragma omp flatten` loop transformation and the
  `depth` clause. Flatten combines perfectly nested canonical loops into one
  loop. `depth(k)` selects how many outermost loops to combine (default 2).
- Fixed a crash when the statement of an OpenMP `atomic` directive contains an
  invalid expression, such as `0--;`. (#GH107979)
- Fixed a crash on a task reduction of an array whose `declare reduction` has
  no `initializer` clause. (#GH141228)
- Canonicalize intra-tiles in loop tiling. `#pragma omp tile` still emits a
  min-bounded inner loop, which vectorizes well. When a parent directive such as
  `for collapse(n)` needs a constant per-tile trip count, Clang rereads a
  droppable hint and treats that inner loop as rectangular, with an overshoot
  guard only if the last tile can be partial.

  Not yet supported (diagnosed, left as follow-up):

  - `collapse` through stacked `#pragma omp tile` (the inner floor is not a
    collapsed counter).
  - A loop transformation (`tile`, `unroll`, `interchange`, ...) that consumes
    another tile's intra-tile loop.

- The `acquire`, `release` and `acq_rel` clauses of the `flush` directive now
  take effect, and the OpenMP 6.0 `memscope` clause is supported on `flush` and
  `atomic`. On the host, a flush other than a seq_cst flush at device scope needs
  an OpenMP runtime from this release.
- Added parsing and semantic support for `dims` modifier in `num_teams`,
  `thread_limit` and `num_threads` clauses for OpenMP 6.1 or later.
- Array shaping expressions can now be the base of array sections in the `to`
  and `from` clauses of `target update`. (#GH136294)
- Map-type-modifying modifiers applied to a list item with a user-defined mapper
  are now propagated onto the maps the mapper expands to.
- Mapping of expressions with base-pointers through a user-defined mapper (e.g.
  `map(s.p[0:n])`) now conforms to OpenMP's conditional pointer-attachment,
  matching the behavior of such maps outside a mapper.
- Fixed a crash when the `safelen` and `simdlen` clauses of an OpenMP directive
  have arguments of different integer types. (#GH108367)
- Fixed a crash when the init or increment of an OpenMP loop uses a braced
  list, such as `int i = {0}`. (#GH202562)
- Fixed a crash when a `map`, `to` or `from` clause item uses a binary operator
  other than pointer arithmetic, such as `s->*mp`. (#GH151542)
- The `holds` clause on the `assume` directive now lowers side-effect-free
  conditions to `llvm.assume`, enabling downstream optimizations. Previously
  the clause was parsed but its condition was discarded without effect.
- Fixed a crash when the loop variable or a loop bound of an OpenMP loop has a
  `_BitInt` type wider than any standard integer type. (#GH140074)
- Fixed a crash when a C++ range-based `for` loop is counted by `ordered(n)`
  but not by `collapse`. (#GH199449)
- Fixed a crash when a non-static data member appears in a `lastprivate` clause
  inside a member function template of a non-template class. (#GH144302)
- Fixed a crash on an OpenMP directive inside the trailing return type of a
  lambda. (#GH210261)
- Fixed a crash when a `linear` clause with the `uval` modifier names a
  reference without an initializer, such as a reference parameter. (#GH108166)
- Loop-transforming constructs such as `tile` and `unroll` are now allowed
  inside a `simd` region for OpenMP 6.0 or later, which classifies them as
  simdizable.
- The `loop` construct without a `bind` clause or with `bind(thread)` is now
  allowed inside a `simd` region for OpenMP 5.0 or later, as the OpenMP
  specification permits.
- Constructs nested inside a loop-transforming construct are now checked
  against the restrictions of an enclosing `simd` region or of a loop with an
  `order(concurrent)` clause. Previously, such constructs (e.g. `parallel`
  inside `tile` inside `simd`, or `critical` inside `tile` inside a loop with
  `order(concurrent)`) were incorrectly accepted.
- Fixed a crash when a `tile` or `stripe` `sizes` argument has type `bool` or
  `_BitInt`. (#GH229039)

- Added support for capturing structured bindings in OpenMP regions
  (a C++20 extension; warned as an extension in C++17). Individual bindings
  form aggregate decompositions(structs, classes, and arrays) can now be used
  in data-sharing clauses (``private``, ``firstprivate``, ``lastprivate``,
  ``shared``, ``linear``) and ``map`` clauses for target directives.
  Tuple-like bindings (types using the tuple protocol with ``get<N>()``,
  such as ``std::pair`` or ``std::tuple``) are not yet supported and
  will produce a compilation error. Reduction clauses with structured bindings
  are not yet supported.
  When the original variable is explicitly mapped in a target region
  but only bindings from it are used (not the original variable itself),
  modifications to the bindings will not be reflected in the original variable.
  To ensure correct behavior, either use the original variable directly in the
  target region or map the bindings explicitly instead.
- Fixed a crash when a variable with `#pragma omp allocate` is declared in unreachable code; jumping into its scope is now an error. (#GH140336)

- Fixed `-fopenmp` and `-fopenmp-simd` host compilations dropping diagnostics when no
  offload target was configured, which accepted `try`/`throw` with exceptions disabled
  and let an invalid inline asm constraint crash CodeGen. (#GH147515)

- Added support for the combined `#pragma omp target loop` construct, which
  previously crashed the compiler. It is lowered like `#pragma omp target simd`.

- Fixed variables shared by an enclosing region (e.g. `parallel`) being
  captured by copy when a nested construct has `default(firstprivate)` or
  `default(private)`, which could silently lose writes such as the result of
  a reduction on the nested construct.
- Fixed a crash when analyzing an OpenMP `ordered` directive with a `depend` or
  `doacross` clause inside a loop whose `ordered` clause argument has a
  bit-width other than 32 bits (such as `int` on 16-bit targets or `long long`).
  (#GH235971)

- Optimization remarks for a loop associated with an OpenMP loop directive now
  point at the loop instead of the `#pragma omp` line.
- Fixed a crash on a call to a function whose `declare variant` names a
  variant with an invalid declaration.
- On a target device, a `declare variant` with `adjust_args` using
  `need_device_ptr` or `need_device_addr` is no longer used to replace a call,
  as required by OpenMP 6.0.
- Added parsing and semantic analysis support for the optional
  `do_not_synchronize` argument of the OpenMP 6.0 `nogroup` clause. Code
  generation does not support the argument yet and reports an error.

### SYCL Support

- On a `spirv32-unknown-unknown` or `spirv64-unknown-unknown` offload target,
  `--offload-arch` and `--no-offload-arch` must now name an Intel GPU or CPU, an
  IGCA target or `generic`. Any other value, e.g. a misspelled `xe-pcv`, is an
  error rather than a device job for a device that does not exist.
- Added `--[no-]offload-embed-virtual-arch`. With
  `--no-offload-embed-virtual-arch`, a SYCL device image compiled ahead of time
  for Intel GPUs does not keep the virtual architecture code (SPIR-V) for
  just-in-time compilation. To apply it to one IGCA target only, use
  `-Xarch_<IGCA target>`, e.g.
  `-Xarch_igca_40r --no-offload-embed-virtual-arch`; it then applies to all
  Intel GPUs of that IGCA target. Don't use `--no-offload-embed-virtual-arch`
  if the program sets specialization constants to non-default values.
- SYCL now supports non-relocatable device code with `-fno-gpu-rdc`. The device
  code of each translation unit is finalized at compile time and embedded into
  the host object file, so no device code linking is done when the object file is
  linked. Device code can only call functions defined in the
  same translation unit in this mode. Only a single SYCL offload target is
  supported currently.

#### Improvements

### Clang IR Improvements

- Clang builds now build ClangIR support by default. Clang IR is expected to work with most Linux/X86-64 workloads. Normal builds are unchanged, however those who wish to test out the experimental `-fclangir` flag can now do so with a Clang build.


## Additional Information

A wide variety of additional information is available on the [Clang web
page](https://clang.llvm.org/). The web page contains versions of the
API documentation which are up-to-date with the Git version of
the source code. You can access versions of these documents specific to
this release by going into the "`clang/docs/`" directory in the Clang
tree.

If you have any questions or comments about Clang, please feel free to
contact us on the [Discourse forums (Clang Frontend category)](https://discourse.llvm.org/c/clang/6).
