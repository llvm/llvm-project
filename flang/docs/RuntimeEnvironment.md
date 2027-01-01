<!--===- docs/RuntimeEnvironment.md

   Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
   See https://llvm.org/LICENSE.txt for license information.
   SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

-->


# Environment variables of significance to Fortran execution

A few environment variables are queried by the Fortran runtime support
library.

The following environment variables can affect the behavior of
Fortran programs during execution.

## `DEFAULT_UTF8=1`

Set `DEFAULT_UTF8` to cause formatted external input to assume UTF-8
encoding on input and use UTF-8 encoding on formatted external output.

## `FORT_CONVERT`

Determines the data conversions applied to all unformatted I/O units that do
not have an explicit `CONVERT=` specifier in their `OPEN` statements.
`FORT_CONVERT` is an alias for the `FORT_CONVERT_UNIT` environment
variable without any `exception`s.

`FORT_CONVERT=mode`
* `mode: 'NATIVE' | 'LITTLE_ENDIAN' | 'BIG_ENDIAN' | 'SWAP';`
* `NATIVE`: no conversions (default)
* `LITTLE_ENDIAN`: assumes that input is little-endian; emit little-endian
output
* `BIG_ENDIAN`: assumes that input is big-endian; emit big-endian output
* `SWAP`: reverses the endianness (always convert)

## `FORT_CONVERT_UNIT`

Determines the data conversion applied to specific unformatted I/O units.
 
```
FORT_CONVERT_UNIT= mode | mode ';' exception | exception ;
mode: 'NATIVE' | 'LITTLE_ENDIAN' | 'BIG_ENDIAN' | 'SWAP';
exception: mode ':' unit_list | unit_list ;
unit_list: unit_spec | unit_list ',' unit_spec ;
unit_spec: integer | integer '-' integer ;
integer: [0-9]+ ;
```

The endianness of unformatted files is determined in the following order:
1. The host processor's native endianness.
2. The setting of the `-fconvert=<mode>` flang compiler command-line option.
3. The global setting from the `FORT_CONVERT=mode` or `FORT_CONVERT_UNIT=mode`
environment variables.  Contradictory mode settings between `FORT_CONVERT` and
`FORT_CONVERT_UNIT` result in `FORT_CONVERT_UNIT` taking priority.
4. The explicit setting of the `CONVERT=` specifier in the `OPEN` statement for
a particular unit.
5. The exception setting for an individual unit or range of units from the
`FORT_CONVERT_UNIT` environment variable.

### Examples

* If the `FORT_CONVERT`, `FORT_CONVERT_UNIT`, and `CONVERT=` specifier in the
  `OPEN` statement are all missing, no data conversion is performed for
  unformatted I/O; the host processor's native encoding is used.
* If the environment variable `FORT_CONVERT=BIG_ENDIAN` is set and no
  `CONVERT=` specifier is present in the `OPEN` statement, input is assumed to
  be big-endian, and output is emitted in big-endian format.
* On a little-endian host, if the environment variable `FORT_CONVERT=SWAP` is
  set and the `CONVERT=LITTLE_ENDIAN` specifier is present in the `OPEN`
  statement, the `OPEN` statement takes precedence: input is assumed to be
  little-endian, and output is emitted in little-endian format.
* If unit 10 is opened on a little-endian host with the environment variable
  `FORT_CONVERT=SWAP`, `FORT_CONVERT_UNIT=BIG_ENDIAN:10`, and an `OPEN`
  statement for unit 10 with the `CONVERT=LITTLE_ENDIAN` specifier, the
  `BIG_ENDIAN:10` exception from the `FORT_CONVERT_UNIT` environment variable
  takes precedence: input is assumed to be big-endian, and output is emitted
  in big-endian format.

### Notes

1. `<mode>` values specified with the runtime environment variables
   `FORT_CONVERT` or `FORT_CONVERT_UNIT` are case-insensitive.
2. `<mode>` values specified with the flang command-line option
   `-fconvert=<mode>` are case-sensitive and include:  
`mode: 'native' | 'little-endian' | 'big-endian' | 'swap';`
3. `unit_spec` supports ranges separated by a hyphen. Ranges must denote
positive unit numbers, and the starting unit (LHS) must be less than or equal
to the ending unit (RHS).
4. Unit numbers and ranges can be specified multiple times with different
`modes`, with the last (rightmost) `exception` taking priority. For example:
`FORT_CONVERT_UNIT="LITTLE_ENDIAN:10,11,15-20;BIG_ENDIAN:19"`  
The conversion for unit 19 will be `BIG_ENDIAN`.
5. If an `exception` is not prefixed with `mode:`, `mode` is assumed to be
`BIG_ENDIAN`.  For example:  
`FORT_CONVERT_UNIT="20-25;LITTLE_ENDIAN:26-27"`  
Regardless of the host processor's endianness, units 20 through 25 will be
treated as big-endian for both input and output, while units 26 and 27 will be
treated as little-endian for both input and output.


## `FLANG_ERROR_BACKTRACE`

Controls the stack trace printed for a fatal runtime error, an `ERROR STOP`
statement, the `ABORT` extension, or a fatal signal. The signals are `SIGILL`,
`SIGABRT`, `SIGFPE`, and `SIGSEGV`, and, where the system provides them,
`SIGQUIT`, `SIGBUS`, `SIGSYS`, `SIGTRAP`, `SIGXCPU`, and `SIGXFSZ`. No trace
is printed for `SIGINT`, `SIGTERM`, or a normal `STOP` statement.

`FLANG_ERROR_BACKTRACE` is ignored by the `BACKTRACE` intrinsic.
`CALL BACKTRACE()` prints a stack trace when the runtime was built with
backtrace support. Otherwise it reports that a backtrace is not supported.

The value must be `0` or `1`. `1` enables the trace and `0` disables it.
Any other value is ignored. When the variable is unset, the trace is enabled.

`-fbacktrace` is the compiler default and does not set the variable.
`-fno-backtrace` sets `FLANG_ERROR_BACKTRACE=0` only when the variable is not
already set, so a value in the environment takes precedence. The option
has an effect only when the file that contains the main program is compiled
with it. That setting then applies to the whole program, including a fatal
error in another file. Programs started with `EXECUTE_COMMAND_LINE` inherit
the variable. If the program is not started from a Fortran main program, the
option has no effect and no signal handlers are installed, so `ERROR STOP`
still prints a trace. The variable is not read when the runtime is built for
a GPU, and signal handlers are not installed there.

## `FLANG_RT_COPYOUT_MODIFIED_ONLY`

The system environment variable `FLANG_RT_COPYOUT_MODIFIED_ONLY` selects how
the runtime performs copy-out.

When the compiler passes a copy of an actual argument to a procedure
(copy-in/copy-out), the runtime scans the temporary for the first element
whose bit pattern differs from the original and copies back only from that
element through the end; when the callee never modified the copy, nothing
is stored at all. This avoids stores to the original argument when the
callee never modified the data -- in particular, stores into read-only
storage backing a non-definable actual argument.
Set the system environment variable `FLANG_RT_COPYOUT_MODIFIED_ONLY=0` to
restore the unconditional whole-object copy-out. Note that this restores
stores of unmodified data as well (including into read-only storage), so it
is an escape hatch and A/B-comparison aid, not a safer mode.

## `FLANG_RT_COPYOUT_READONLY_MODE`

An optional compatibility mode (host only; default `0` = off). When enabled,
the runtime consults the process memory map and skips a copy-out whose
destination lies in read-only memory: such a store could only rewrite
identical bytes or crash, so skipping converts the crash into a no-op for
programs that (invalidly) modified a temporary whose original is not
definable.

* `1`: trust a one-time lazy snapshot of the memory map (restricted to
  file-backed private read-only mappings); no system calls on the copy-out
  path. A mapping whose protection changes after the snapshot is not seen:
  a region that became read-only is simply not recognized (the regular
  copy-out runs, as without this feature), and a formerly read-only region
  that became writable is still skipped (the copy-out is lost). Both are
  accepted, documented behaviors of this mode.
* `2`: additionally re-confirm each snapshot hit against the current memory
  map before skipping (system calls on hits only).

Set `FLANG_RT_COPYOUT_READONLY_DIAG=1` to report the first few skipped
copy-outs on standard error.

## `FORT_CHECK_POINTER_DEALLOCATION`

Fortran requires that a pointer that appears in a `DEALLOCATE` statement
must have been allocated in an `ALLOCATE` statement with the same declared
type.
The runtime support library validates this requirement by checking the
size of the allocated data, and will fail with an error message if
the deallocated pointer is not valid.
Set `FORT_CHECK_POINTER_DEALLOCATION=0` to disable this check.

## `FORT_FMT_RECL`

Set to an integer value to specify the record length for list-directed
and `NAMELIST` output.
The default is 72.

## `NO_STOP_MESSAGE`

Set `NO_STOP_MESSAGE=1` to disable the extra information about
IEEE floating-point exception flags that the Fortran language
standard requires for `STOP` and `ERROR STOP` statements.

## `FORT_TRUNCATE_STREAM`

Set `FORT_TRUNCATE_STREAM=1` to make output to a formatted unit
with `ACCESS="STREAM"` truncate the file when the unit has been
repositioned via `POS=` to an earlier point in the file.
This behavior is analogous to the implicit writing of an ENDFILE record
when output takes place to a sequential unit after
executing a `BACKSPACE` or `REWIND` statement.
Truncation of a stream-access unit is common to several other
compilers, but it is not mentioned in the standard.

## `FORT_NO_EMPTY_ALLOCATION`

Set `FORT_NO_EMPTY_ALLOCATION=1` to cause `ALLOCATE` statements
fail when the allocated size is empty.

## `FLANG_TRAMPOLINE_POOL_SIZE`

Set `FLANG_TRAMPOLINE_POOL_SIZE` to an integer value to control the maximum
number of runtime trampoline slots available when `-fsafe-trampoline` is
enabled. Each slot consists of a small executable code stub (size varies by
target; e.g. 32 bytes on x86-64 and AArch64) backed by a writable data entry.
The default is 1024 slots, which is sufficient for typical Fortran
programs. If more internal-procedure closures are alive simultaneously than
the pool can hold, the runtime terminates with a diagnostic message that
includes the current pool capacity.

Example: `export FLANG_TRAMPOLINE_POOL_SIZE=4096`
