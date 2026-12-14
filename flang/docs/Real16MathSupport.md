<!--===- docs/Real16MathSupport.md

   Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
   See https://llvm.org/LICENSE.txt for license information.
   SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

-->

# Flang support for REAL(16) math intrinsics

To support most `REAL(16)` (i.e. 128-bit float) math intrinsics Flang relies
on third-party libraries providing the implementation.

`-DFLANG_RUNTIME_F128_MATH_LIB=libquadmath` CMake option can be used
when building Flang-RT to provide math entry points in `libflang_rt.quadmath`
that have unresolved references to GCC `libquadmath` library.
The Flang driver automatically links `libflang_rt.quadmath`. On Linux, excluding
Android, it also adds `-lquadmath` if it finds the library in a `-L` directory
or, for a native target, in the toolchain's library paths. Static linking
requires a static library. For other targets or search locations, programs that
need the library must be linked with `-lquadmath` explicitly. The `libquadmath`
library installation into a Flang distribution is not automatic.

`libflang_rt.quadmath` is built even without a math provider, but then
contains no math entry points. For MSVC targets, the sources are instead
included in `flang_rt.runtime` and no separate quadmath archive is built.

Testing shows that `libquadmath` versions before GCC-9.3.0 have
accuracy issues, so it is recommended to distribute the Flang
package with later versions of `libquadmath`.

Care must be taken by the distributors of a Flang package built
with `REAL(16)` support via `libquadmath` because of its licensing
under the GNU Library General Public License. Moreover, static linking
of `libquadmath` to the Flang users' programs may imply some
restrictions/requirements. This document is not intended to give
any legal advice on distributing such a Flang compiler.

Flang-RT targeting systems with `LDBL_MANT_DIG == 113`
may provide `REAL(16)` math support without a `libquadmath`
dependency, using standard `libm` APIs for the `long double`
data type. It is not recommended to use the above CMake option
for building Flang-RT for such targets.

Flang considers `REAL(16)` available when the LLVM backend reports that the
target's 128-bit floating-point type is legal, or provides libcall names for
addition, subtraction, multiplication, and division. This check is independent
of the availability of libraries implementing `REAL(16)` math intrinsics.
Libcall names do not guarantee that the corresponding implementations exist.
When the target backend is not available, Flang leaves `REAL(16)` and
`COMPLEX(16)` enabled for frontend and LLVM IR output without verifying target
support.

Flang-RT assumes `REAL(16)` support for AArch64 and x86-64 targets, using the
Fortran compiler target, the cross-compilation system processor, or the runtimes
target triple in that order. When cross-compiling without a compiler target or
system processor, it does not assume the host triple is the target. For
`fakeflang`, it also assumes support if a math provider is selected or the
native target's C `long double` has 113 significand bits. Otherwise, it checks
the Fortran compiler. An explicit `FORTRAN_SUPPORTS_REAL16` setting takes
precedence. These assumptions do not guarantee math library support.
When using an existing build, remove any obsolete `FORTRAN_SUPPORTS_REAL16`
setting from the runtimes CMake cache before reconfiguring.

As a result, `REAL(16)` variables and arithmetic operations may be accepted
even when no library support for `REAL(16)` math intrinsics is available.
In such cases, references to math intrinsic functions can result in linker
errors rather than frontend diagnostics. For example:

```
FIRModule:(.text+0x97): undefined reference to `_FortranASinF128'
```

In such configurations, basic arithmetic operations such as addition,
subtraction, multiplication, and division may still work if they are
supported by the LLVM backend, while math intrinsics such as `SIN`, `COS`, `EXP`,
and `LOG` will require additional runtime library support.

This distinction can affect programs that use `SELECTED_REAL_KIND` to
determine whether `REAL(16)` is available. For example:

```Fortran
function test(x)
  integer, parameter :: k = merge(16, 4, selected_real_kind(p=33) .eq. 16)
  real(kind=k) :: x
  test = sin(x)
end function
```

When `SELECTED_REAL_KIND(p=33)` is evaluated during constant folding, it may
produce `16` if `REAL(16)` type support is available, even when the
corresponding math intrinsic library support is unavailable. In such cases
the program may compile successfully but fail to link because the required
`REAL(16)` math intrinsic implementations cannot be found.
