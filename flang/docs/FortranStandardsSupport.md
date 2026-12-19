<!--===- docs/FortranStandardsSupport.md

   Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
   See https://llvm.org/LICENSE.txt for license information.
   SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

-->

# Flang Fortran Standards Support


This document summarizes Fortran standards support in Flang. The information is only provided as a guideline. The
TODOs/Not Yet Implemented messages emitted by the compiler for unimplemented features should be treated as authoritative.

The standards support information is provided as a table with three columns that are self explanatory.
The Status column uses the letters **Y**, **P**, **N** for the implementation status:
- **Y** : Yes. When the implementation is complete
- **P** : Partial. When the implementation is incomplete for a few cases
- **N** : No. When the implementation is absent

There is no distinction made between support in the Parser/Semantics and the MLIR or Lowering stages.

Note: The two major missing features in Flang at present are coarrays and parameterized derived types (PDTs) with length type parameters.

Note: While the `-std=` flag accepts `f2018`, `f2023`, and `f2028` as
arguments, these standard flags are not strict, and do not disable any
features.  These standard flags will, on a best-effort basis, issue warnings
when features not in the specified standard are used.  For example, the first
implemented difference between the standard flags is that `-std=f2018` will
disable warnings about `SYSTEM_CLOCK` argument restrictions. These restrictions
were introduced in F2023 and are not present in F2018.  These warnings are on
by default and there are other ways to disable them other than using
`-std=f2018`.  (Namely, `-Wno-system-clock-strict` will disable the only the
warnings for violations of the `SYSTEM_CLOCK` argument restrictions.)
Note: While the `-std=` flag accepts `f2018`, `f2023`, and `f2028` as
arguments, these standard flags are not strict, and do not disable any
features.  These standard flags will, on a best-effort basis, issue warnings
when features not in the specified standard are used.

For example, `-std=f2018` will
disable warnings about `SYSTEM_CLOCK` argument restrictions. These restrictions
were introduced in F2023 and are not present in F2018.  

Note that these warnings can be disabled in other ways, i.e. without resorting
to the `-std=` option. For example, `-Wno-system-clock-strict` can be used to
disable only the warnings for violations of the `SYSTEM_CLOCK` argument
restrictions described above.
## Fortran 2023
See [document](F202X.md) for a brief discussion about the new features in Fortran 2023. The following table summarizes the
status of all important Fortran 2023 features. The table entries are based on the document [The new features in Fortran 2023](https://wg5-fortran.org/N2201-N2250/N2212.pdf).

| Feature                                                    | Status | Comments                                                |
|------------------------------------------------------------|--------|---------------------------------------------------------|
| Allow longer statement lines and overall statement length  | Y      | |
| Automatic allocation of lengths of character variables     | N      | |
| The specifiers typeof and classof                          | Y      | |
| Conditional expressions and arguments                      | P      | Conditional arguments are only supported for scalars of numeric or logical type that are not POINTER, ALLOCATABLE, or coindexed. They are not yet supported in references to some intrinsic functions (for example INT, or MAX with arguments of different kinds), as an operand of an OpenMP ATOMIC UPDATE operation, and, inside WHERE, with a reference to a non-elemental function in a consequent |
| More use of boz constants                                  | P      | All usages other than enum are supported |
| Intrinsics for extracting tokens from a string             | Y      | |
| Intrinsics for Trig functions that work in degrees         | Y      | |
| Intrinsics for Trig functions that work in half revolutions| Y      | |
| Changes to system_clock                                    | Y      | |
| Changes for conformance with the new IEEE standard         | Y      | |
| Additional named constants to specify kinds                | Y      | |
| Extensions for c_f_pointer intrinsic                       | Y      | |
| Procedures for converting between fortran and c strings    | N      | |
| The at edit descriptor                                     | N      | |
| Control over leading zeros in output of real values        | Y      | |
| Extensions for Namelist                                    | N      | |
| Allow an object of a type with a coarray ultimate component to be an array or allocatable | N | Multi-image/Coarray feature |
| Put with Notify                                            | N      | Multi-image/Coarray feature |
| Error conditions in collectives                            | P      | Experimental support via [PRIF](ParallelMultiImageFortranRuntime.md) |
| Simple procedures                                          | N      | |
| Using integer arrays to specify subscripts                 | N      | |
| Using integer arrays to specify rank and bound of an array | P      | Explicit-shape declarations only; assumed-shape declarations, ALLOCATE (C947) and pointer assignment (C1020) with array bounds are not supported |
| Using an integer constant to specify rank                  | Y      | |
| Reduction specifier for do concurrent                      | P      | |
| Enumerations                                               | P      | New non-interoperable ENUMERATION TYPE supported, named interoperable enum types not yet supported |

## Fortran 2018
All features except those listed in the following table are supported. Almost all of the unsupported features are related to
the multi-image execution. The table entries are based on the document [The new features in Fortran 2018](https://wg5-fortran.org/N2151-N2200/ISO-IECJTC1-SC22-WG5_N2161_The_New_Features_of_Fortran_2018.pdf).

| Feature                                                    | Status | Comments                                                |
|------------------------------------------------------------|--------|---------------------------------------------------------|
| Asynchronous communication                                 | P      | Syntax is accepted |
| Collective subroutines                                     | P      | Experimental support via [PRIF](ParallelMultiImageFortranRuntime.md), missing co_reduce |
| Intrinsic function coshape                                 | P      | Experimental support via [PRIF](ParallelMultiImageFortranRuntime.md) |
| Form team statement                                        | P      | Experimental support via [PRIF](ParallelMultiImageFortranRuntime.md) |
| Change team construct                                      | P      | Experimental support via [PRIF](ParallelMultiImageFortranRuntime.md), missing coarray association |
| Sync team statement                                        | P      | Experimental support via [PRIF](ParallelMultiImageFortranRuntime.md) |
| Intrinsic functions get_team and team_number               | P      | Experimental support via [PRIF](ParallelMultiImageFortranRuntime.md) |
| Team arguments to other intrinsics                         | P      | Experimental support via [PRIF](ParallelMultiImageFortranRuntime.md) |
| Coarrays allocated in teams                                | N      | Multi-image/Coarray feature |
| Critical construct                                         | N      | Multi-image/Coarray feature |
| Events                                                     | P      | Experimental support via [PRIF](ParallelMultiImageFortranRuntime.md) |
| Intrinsic move_alloc extensions                            | P      | Multi-image/Coarray feature |
| Detecting failed and stopped images                        | N      | Multi-image/Coarray feature |
| New and enhanced atomic subroutines                        | N      | Multi-image/Coarray feature |
| Image failure and stat= specifiers                         | P      | Multi-image/Coarray feature. stat_failed_image is added |

## Fortran 2008
All features except those listed in the following table are supported.

| Feature                                                    | Status | Comments                                                |
|------------------------------------------------------------|--------|---------------------------------------------------------|
| do concurrent                                              | Y      | See [Do Concurrent Conversion To OpenMP](DoConcurrentConversionToOpenMP.md) for implementation details.|
| Internal procedure as an actual argument or pointer target | Y      | The default implementation requires an executable stack; `-fsafe-trampoline` uses a runtime-managed pool on supported targets. See [FAQ](FAQ.md#why-do-i-get-a-warning-or-an-error-about-an-executable-stack) and [design documentation](InternalProcedureTrampolines.md) |
| Intrinsic functions this_image, num_images                 | P      | Experimental support via [PRIF](ParallelMultiImageFortranRuntime.md) |
| Sync all, sync images, sync memory statements              | P      | Experimental support via [PRIF](ParallelMultiImageFortranRuntime.md) |
| Non-allocatable save coarrays of intrinsic type            | P      | Experimental support via [PRIF](ParallelMultiImageFortranRuntime.md) |
| Other coarray data objects                                 | N      | Multi-image/Coarray feature |
| Intrinsic functions image_index, ucobound, lcobound        | P      | Experimental support via [PRIF](ParallelMultiImageFortranRuntime.md) |
| Image selectors (coindexed access)                         | N      | Multi-image/Coarray feature |
| Atomic subroutines                                         | N      | Multi-image/Coarray feature |
| Lock and unlock statements                                 | N      | Multi-image/Coarray feature |

## Fortran 2003
All features except those listed in the following table are supported.

| Feature                                                    | Status | Comments                                                |
|------------------------------------------------------------|--------|---------------------------------------------------------|
| Parameterized Derived Types                                | P      | PDT with length type parameters is not supported. See [Proposal](ParameterizedDerivedTypes.md) |
| Assignment to allocatable                                  | P      | Assignment to whole allocatable in FORALL is not implemented       |
| Asynchronous input/output                                  | P      | IO will happen synchronously                            |
| MIN/MAX extensions for CHARACTER                           | P      | Some variants are not supported                         |

## Fortran 95
All features are supported.

## Fortran 90
All features are supported.

## FORTRAN 77
All features are supported.
