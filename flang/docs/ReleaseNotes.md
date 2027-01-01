<!-- If you want to modify sections/contents permanently, you should modify both
ReleaseNotes.md and ReleaseNotesTemplate.txt. -->

# Flang {{version}} {{in_progress}}Release Notes

::::{only} PreRelease
:::{warning}
These are in-progress notes for the upcoming LLVM {{version}} release.
Release notes for previous releases can be found on [the Download
Page](https://releases.llvm.org/download.html).
:::
::::

## Introduction

This document contains the release notes for the Flang Fortran frontend,
part of the LLVM Compiler Infrastructure, release {{version}}. Here we
describe the status of Flang in some detail, including major
improvements from the previous release and new feature work. For the
general LLVM release notes, see [the LLVM
documentation](https://llvm.org/docs/ReleaseNotes.html). All LLVM
releases may be downloaded from the [LLVM releases web
site](https://llvm.org/releases/).

Note that if you are reading this file from a Git checkout, this
document applies to the *next* release, not the current one. To see the
release notes for a specific release, please see the [releases
page](https://llvm.org/releases/).

## Major New Features

## Bug Fixes

- Fixed `fir::getTypeSizeAndAlignment` returning the wrong allocation size for
  **packed `fir::RecordType`s** (produced by the AIX lowering of `BIND(C)`
  derived types, or declared directly in textual FIR). Fields in a packed
  record are placed back-to-back using each component's allocation size
  (`alignTo(storeSize, ABIalign)`), not its raw store size, and the record's
  ABI alignment is 1. For example, a packed `{i32, f64}` on x86-64 now
  correctly reports 12 bytes instead of 16.
  ([#220377](https://github.com/llvm/llvm-project/pull/220377))

- Fixed `fir::getTypeSizeAndAlignment` omitting **tail padding** from unpacked
  derived types. The returned size is now rounded up to the record's own ABI
  alignment, matching the allocation extent used by array element strides, CUDA
  shared-memory layout, and stack/heap allocation placement. For example,
  `{i32, i8}` (store size 5 bytes, align 4) now correctly reports 8 bytes
  instead of 5.
  ([#220377](https://github.com/llvm/llvm-project/pull/220377))

- Fixed a **`BIND(C)` / `VALUE` argument-passing ABI bug** on SystemZ:
  derived types whose allocation size fits in a GPR were incorrectly passed
  indirectly (by reference) instead of as an integer register value, because
  `getTypeSizeAndAlignment` was returning the unpadded store size rather than
  the allocation size. For example, `{i32, i8}` (allocation size 8 bytes) is
  now correctly passed as `i64`, and `{i16, i8}` (4 bytes) as `i32`, matching
  the C ABI.
  Fortran programs with `BIND(C)` `VALUE` derived-type arguments of these shapes
  that interoperate with C were already producing incorrect results; programs
  compiled entirely in Fortran that relied on the old (incorrect) convention
  must be recompiled.
  ([#220377](https://github.com/llvm/llvm-project/pull/220377))

- Fixed a **`BIND(C)` / `VALUE` argument-passing ABI bug** on PPC64le:
  derived types were classified using the unpadded store size rather than the
  allocation size, producing the wrong number of GPR slots. The argument was
  already passed by value; only the slot count was wrong. For example,
  `{f128, i8}` (allocation size 32 bytes) is now correctly passed as
  `[4 x i64]` instead of `[3 x i64]`, matching the C ABI.
  Fortran programs with `BIND(C)` `VALUE` derived-type arguments of these shapes
  that interoperate with C were already producing incorrect results; programs
  compiled entirely in Fortran that relied on the old (incorrect) convention
  must be recompiled.
  ([#220377](https://github.com/llvm/llvm-project/pull/220377))

- Fixed the `TRANSFER` intrinsic inline path to compare sizes using
  `getTypeSizeAndAlignment` (which includes tail padding for `RecordType`,
  matching the allocation extent used by `STORAGE_SIZE` and the runtime
  `TRANSFER` path). For `RecordType` sources, the inline path now copies
  the record data via `fir.copy` into result-aligned storage when the source
  alignment is less than the result alignment, preserving both internal and
  tail padding bytes and satisfying the F2023 16.9.212 requirement that the
  result's physical representation be identical to the source's when both have
  the same length.
  ([#220377](https://github.com/llvm/llvm-project/pull/220377))

- Fixed `selected_real_kind` and `ieee_selected_real_kind` to return the kind
  with the smallest decimal precision when more than one enabled REAL kind
  satisfies the request, as required by F'2023 16.9.183. Flang previously
  returned the first qualifying kind in kind-number order. For example, with
  both IEEE half precision (kind 2, precision 3) and bfloat16 (kind 3,
  precision 2) enabled, `selected_real_kind(1)` now returns 3 instead of 2.
  Programs and module files that depend on the old result must be recompiled.
  ([#248855](https://github.com/llvm/llvm-project/pull/248855))

- Fixed the `CHDIR` extension, which did not pass the length of `NAME` to the
  runtime. Fortran character values have no NUL terminator, so `chdir()` could
  read past the end of the value and fail. As in gfortran, trailing blanks in
  `NAME` are now ignored, and on failure `STATUS` is the system `errno` value
  (previously `-1`).
  The runtime entry point `_FortranAChdir` now takes additional arguments
  (nameLength, sourceFile, line) so objects that call `CHDIR` and were
  compiled by an older Flang must be recompiled before they are linked with the
  new runtime.
  ([#252138](https://github.com/llvm/llvm-project/pull/252138))

## Non-comprehensive list of changes in this release

- An OpenMP `atomic` construct no longer emits a call to `__kmpc_flush` after
  the atomic operation; the memory ordering of the operation already provides
  the flushes that the construct implies.

- Flang now emits call-site optimization hints for OpenMP `ASSUME NO_OPENMP`.
  These hints are not emitted for dynamically dispatched type-bound calls.

- Added support for the OpenMP implementation-defined extension sentinels
  (OpenMP 5.2, section 3.1): `!$omx`, `c$omx` and `*$omx` in fixed source form
  and `!$ompx` in free source form. These sentinels are recognized like their
  `omp` counterparts when OpenMP is enabled.
  
- Change source path in -Rpass remarks (e.g., -Rpass=loop-vectorize) from a
  (mostly) full path to clang's behavior which is to use the source filename
  as specified on the command line (except that ./foo.f90 removes the ./
  prefix).

- Fortran-standard-compliant reassociation within individual `REAL` and
  `COMPLEX` sum expressions is now enabled by default at all optimization
  levels. This may change exact floating-point results. Flang users can
  restore left-to-right evaluation with `-fno-fp-sum-reassociation`.

- The legacy array-value operations (`fir.array_load`, `fir.array_fetch`,
  `fir.array_update`, `fir.array_modify`, `fir.array_access`,
  `fir.array_amend`, `fir.array_merge_store`) have been removed from FIR,
  together with the `array-value-copy` pass that legalized them and its
  `-mmlir -disable-avc` option. Nothing in flang has produced these
  operations since the legacy (non-HLFIR) expression lowering was deleted.
  Downstream projects that still construct them must migrate to HLFIR (or
  their own legalization) before rebasing. `fir.array_coor` is unrelated
  and remains supported.

- Added support for compressed DWARF debug sections. Flang now supports
  compressing DWARF debug info in ELF object files using zlib or zstd,
  reducing debug information size in compiled binaries.

- The debug information no longer asks for a name table by default, matching
  clang. Use `-gpubnames` to get the table back. As in clang, `-gsplit-dwarf`
  implies `-ggnu-pubnames`.

- The FIR loop invariant code motion pass (`flang-licm`) is now enabled by
  default at optimization levels above `-O0`. It can be turned off with
  `-mmlir -disable-fir-licm`. The `-mmlir -enable-fir-licm` option that
  previously opted into the pass has been removed.

- Named constants (`PARAMETER`) now appear in the debug information, so a
  debugger can print them by name. A constant is described only in the
  compilation unit that defines it: one declared in a module is described
  where that module is compiled, and one declared in a procedure is local to
  that unit. Constants of an intrinsic module such as `iso_fortran_env` are
  not described yet, because no compilation unit defines them.

- A reference with a constant subscript that is out of range is now accepted with
  a warning instead of being rejected with an error. A subscript is required to be
  within its bounds only when the reference is executed (F'2023 9.5.3.1 paragraph
  2), and that cannot be determined in general, so programs that keep such a
  reference in a branch or procedure that never runs are no longer rejected. The
  same applies to array section endpoints, but not to cosubscripts, which remain
  errors. Use `-fno-out-of-bounds-subscripts` to get an error again, or
  `-Wno-out-of-bounds-subscripts` to silence the warning.

- Flang now provides an opt-in warning, enabled with `-Wstat-kind`, when the
  `STAT=` variable has a decimal exponent range smaller than four (for
  example, an 8-bit integer). Fortran 2023 (9.7.4 p1) only recommends this
  range, so conforming code is flagged and the warning is disabled by
  default.

- `C_INT_FAST16_T` and `C_INT_FAST32_T` of `ISO_C_BINDING` now match the
  `int_fast16_t` and `int_fast32_t` types of the C library that Flang-RT is
  built against. For instance, they are 8 bytes on 64-bit Linux with glibc
  instead of 2 and 4 bytes.

## New Compiler Flags
- Added `-fbacktrace` and `-fno-backtrace`. A fatal runtime error, `ERROR STOP`,
  `ABORT`, or a fatal signal prints a stack trace. This is the default.
  `-fno-backtrace` disables those traces. `CALL BACKTRACE()` is not affected
  by the option. `FLANG_ERROR_BACKTRACE` overrides the option when it is
  already set. See
  [RuntimeEnvironment.md](RuntimeEnvironment.md).

- Added `-fno-out-of-bounds-subscripts`, which restores the previous behavior of
  rejecting an out-of-range constant subscript with an error. See the entry above
  for the change in default behavior.

- Added the gfortran-compatible `-ffpe-trap=` flag, which sets the initial
  floating-point exception halting mode of the main program. It takes a
  comma-separated list of `invalid`, `zero`, `overflow`, `underflow`, `inexact`,
  and the extension `denormal`, or `none` to disable halting. See the Flang
  command line reference for the supported targets and details.

- Added the gfortran-compatible `-fmax-errors=<N>` flag, which stops reporting
  diagnostics after `<N>` errors. `0` means no limit. `-Wfatal-errors` is
  equivalent to `-fmax-errors=1`. It takes precedence over `-fmax-errors`.
  When the limit is reached, including with `-Wfatal-errors`, flang now prints
  `compilation terminated: error limit of <N> reached.`

- Added `-gz` and `-gz=<format>` flags to enable compression of DWARF debug
  sections. Supported formats are `zlib`, `zstd`, and `none`.

- Added `-gpubnames` and `-ggnu-pubnames`, which ask for a name table and for
  GNU pubnames respectively, and their `-gno-pubnames` and `-gno-gnu-pubnames`
  forms.

- Added `-finit-local=<val>` to initialize automatic local
  variables that have no explicit or default initialization. Accepted values
  are `zero` and `0x<hex-byte>` (e.g. `0xAA`). The gfortran
  compatibility alias `-finit-local-zero` is equivalent to `-finit-local=zero`.
  Both modes fill every storage byte including struct padding.
  PowerPC vector locals (`vector(real(4))` etc.) are not initialized.

- Added the clang-compatible `-fdiagnostics-absolute-paths` flag, which makes
  flang print absolute paths in its parser/semantic diagnostics and optimization
  remarks instead of the (relative) path it was invoked with.

- Added `-f[no-]version-loops-for-trip-count`, enabled by default at `-O3` and
  above. It versions innermost array-section loops whose runtime bound may
  equal the array's declared leading extent, so that the common case has a
  constant trip count.

- Added `-fplt` and `-fno-plt`. `-fno-plt` makes external function
  calls use GOT indirection instead of the PLT. The driver forwards
  it for ELF x86 and AArch64. The default remains PLT.
  
- Added `-b <arg>` on AIX, which passes `-b <arg>` to the linker.

- Added `-fcompensated-sum` to enable compensated summation for the
  `SUM` intrinsic on `REAL` and `COMPLEX` arrays. This can reduce the rounding
  error that accumulates when adding array elements. The option is disabled
  by default.

- While not new, the `-std=` flag now accepts `f2023` and `f2028` in addition
  to the already accepted `f2018` flag. These standard flags are not strict,
  and do not disable any features. These standard flags will, on a best-effort
  basis, issue warnings when features not in the specified standard are used.
  The first implemented difference between the standard flags is that
  `-std=f2018` will disable warnings about `SYSTEM_CLOCK` argument
  restrictions, which were introduced in F2023 and are not present in F2018.
  (See below for more details on `SYSTEM_CLOCK` arugment restrictions.)

- Added `-f[no-]unwind-tables` and `-f[no-]asynchronous-unwind-tables`. As in
  Clang, asynchronous unwind tables are now generated by default on targets
  such as Linux on x86-64 and AArch64, so that optimized code can be unwound,
  e.g. by profilers and from signal handlers.

## Windows Support

## Fortran Language Changes in Flang
- A unit that is not preceded by `UNIT=` must now be the first item in the
  specifier list of an `OPEN`, `CLOSE`, `INQUIRE`, `BACKSPACE`, `ENDFILE`,
  `REWIND`, `FLUSH`, or `WAIT` statement, as the standard requires
  (e.g. F2023 C1204). A statement such as `OPEN(IOSTAT=ios, 10)`, which was
  accepted silently, is now an error; write `OPEN(10, IOSTAT=ios)` or
  `OPEN(IOSTAT=ios, UNIT=10)` instead. No option restores the old behavior.
  A `READ` or `WRITE` statement in which `UNIT=` is followed by a format or
  namelist group name without `FMT=` or `NML=`, such as `WRITE(UNIT=6, *)`,
  is still accepted, and now gets a portability warning under `-pedantic`
  or `-Wpositional-format-after-unit-keyword`.
- Standard intrinsic functions are now classified as `SIMPLE` (F2023 16.1 p2).
  A procedure pointer or dummy procedure whose interface is an intrinsic
  function, such as `procedure(sqrt)`, can no longer be associated with a
  procedure that is `PURE` but not `SIMPLE` (F2023 10.2.2.4 p3,
  F2023 15.5.2.10 p1). Declare the target `SIMPLE` if it satisfies the
  `SIMPLE` constraints, or give the pointer or dummy an explicit `PURE`
  interface.
- Added support for the Fortran 2023 non-interoperable `ENUMERATION TYPE`
  (F2023 7.6.2). An enumeration type is a distinct type whose values are
  ordered, named enumerators.

  Supported features:

  - declaration with `ENUMERATION TYPE` / `ENUMERATOR`, including
    `ENUMERATION TYPE, PUBLIC/PRIVATE` and use through modules (module files
    record enumeration types);
  - enumeration constructors and use as named constants;
  - relational operators (`==`, `/=`, `<`, `<=`, `>`, `>=`) between values of
    the same enumeration type, and `SELECT CASE` on enumeration values;
  - the `INT` intrinsic applied to an enumeration value, and the `HUGE`,
    `NEXT` and `PREVIOUS` intrinsics;
  - formatted I/O using the `I`, `B`, `O` and `Z` edit descriptors.

  Known Limitations:
  - unformatted I/O of enumeration types is rejected (issue 231638);
  - formatted input is not range-checked (231636);
  - NEXT/PREVIOUS with STAT= inside FORALL is not yet implemented (229873);
  - WHERE with a derived-type vector-subscript gather fails to verify (230617).

  Side effects:
  - `-fenumeration-type` and `-fno-enumeration-type` have been removed;
  - NEXT and PREVIOUS are new intrinsic functions; a reference to an external
    function with either name now requires an EXTERNAL declaration or an
    explicit interface.  A CALL to an external subroutine with either name is
    unaffected.

- Arguments to the `SYSTEM_CLOCK` intrinsic function have two new restrictions
  matching F2023 16.9.202:
  - All integer arguments must have a kind parameter no smaller than that of the
    default integer (F2023 16.9.202 p3).
  - In a single `SYSTEM_CLOCK` call, all integer arguments must have the same
    kind (F2023 16.9.202 p4).
  By default, violations of the above restrictions will issue warnings but
  otherwise the code will be accepted. `-Werror` will, of course, cause these
  warnings to become errors.  `-w`, `-std=f2018`, and `-Wno-system-clock-strict`
  warnings to become errors.  Any of `-w`, `-std=f2018`, or `-Wno-system-clock-strict`
  will disable these warnings.

## Build System Changes

- Flang libraries and tools no longer link every MLIR dialect and
  extension library; each lists the MLIR libraries it uses. `FIRSupport` no
  longer links `MLIRRegisterAllDialects` or `MLIRRegisterAllExtensions`.
  `InitFIR.h` includes only the dialect and pass headers it registers; the
  set of registered dialects and passes is unchanged. Out-of-tree code that
  relied on `InitFIR.h` including `mlir/InitAllDialects.h` or
  `mlir/Conversion/Passes.h`, or on those two libraries arriving through
  `FIRSupport`, must include and link them itself.

## New Issues Found

## Additional Information

Flang's documentation is located in the `flang/docs/` directory in the
LLVM monorepo.

If you have any questions or comments about Flang, please feel free to
contact us on the [Discourse
forums](https://discourse.llvm.org/c/subprojects/flang/33).
