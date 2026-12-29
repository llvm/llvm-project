# Source-based Code Coverage


## Introduction

This document explains how to use clang's source-based code coverage feature.
It's called "source-based" because it operates on AST and preprocessor
information directly. This allows it to generate very precise coverage data.

Clang ships two other code coverage implementations:

- {doc}`SanitizerCoverage` - A low-overhead tool meant for use alongside the
  various sanitizers. It can provide up to edge-level coverage.
- gcov - A GCC-compatible coverage implementation which operates on DebugInfo.
  This is enabled by `-ftest-coverage` or `--coverage`.

From this point onwards "code coverage" will refer to the source-based kind.

## The code coverage workflow

The code coverage workflow consists of three main steps:

- Compiling with coverage enabled.
- Running the instrumented program.
- Creating coverage reports.

The next few sections work through a complete, copy-'n-paste friendly example
based on this program:

```cpp
% cat <<EOF > foo.cc
#define BAR(x) ((x) || (x))
template <typename T> void foo(T x) {
  for (unsigned I = 0; I < 10; ++I) { BAR(I); }
}
int main() {
  foo<int>(0);
  foo<float>(0);
  return 0;
}
EOF
```

## Compiling with coverage enabled

To compile code with coverage enabled, pass `-fprofile-instr-generate
-fcoverage-mapping` to the compiler:

```console
# Step 1: Compile with coverage enabled.
% clang++ -fprofile-instr-generate -fcoverage-mapping foo.cc -o foo
```

Note that linking together code with and without coverage instrumentation is
supported. Uninstrumented code simply won't be accounted for in reports.

To compile code with Modified Condition/Decision Coverage (MC/DC) enabled,
pass `-fcoverage-mcdc` in addition to the clang options specified above.
MC/DC is an advanced form of code coverage most applicable to the embedded
space.

## Running the instrumented program

The next step is to run the instrumented program. When the program exits, it
will write a **raw profile** to the path specified by the `LLVM_PROFILE_FILE`
environment variable. If that variable does not exist, the profile is written
to `default.profraw` in the current directory of the program. If
`LLVM_PROFILE_FILE` specifies a path to a non-existent directory, the missing
directory structure will be created. Additionally, the following special
**pattern strings** are rewritten:

- "%p" expands out to the process ID.
- "%h" expands out to the hostname of the machine running the program.
- "%t" expands out to the value of the `TMPDIR` environment variable. On
  Darwin, this is typically set to a temporary scratch directory.
- "%Nm" expands out to the instrumented binary's signature. When this pattern
  is specified, the runtime creates a pool of N raw profiles which are used for
  on-line profile merging. The runtime takes care of selecting a raw profile
  from the pool, locking it, and updating it before the program exits. If N is
  not specified (i.e the pattern is "%m"), it's assumed that `N = 1`. The
  merge pool specifier can only occur once per filename pattern.
- "%b" expands out to the binary ID (build ID). It can be used with "%Nm" to
  avoid binary signature collisions. To use it, the program should be compiled
  with the build ID linker option (`--build-id` for GNU ld or LLD,
  `/build-id` for lld-link on Windows). Linux, Windows, and AIX are supported.
- "%c" expands out to nothing, but enables a mode in which profile counter
  updates are continuously synced to a file. This means that if the
  instrumented program crashes, or is killed by a signal, perfect coverage
  information can still be recovered. Continuous mode does not support value
  profiling for PGO, and is only supported on Darwin at the moment. Support for
  Linux may be mostly complete but requires testing, and support for Windows
  may require more extensive changes: please get involved if you are interested
  in porting this feature.

- "%s" expands out to nothing, but enables serial console output: instead of
  writing a raw profile file, the runtime emits the raw profile, split into
  text lines in the format described in {ref}`serial-console-output`, over the
  serial console (`stderr`) when the program exits. The expanded filename
  pattern is embedded in the output as the profile name. It can also be
  combined with "%c", which makes the output continuous (see
  {ref}`continuous-serial-console-output`).

- "%d" expands out to nothing. It takes effect only together with "%c" and
  "%s", where it selects the delayed variant of continuous serial console
  output (see {ref}`continuous-serial-console-output`): the initial snapshot,
  i.e. the first complete copy of the raw profile, is written to the console
  before the program starts, instead of concurrently with it. In any other
  combination "%d" is ignored with a warning.

```console
# Step 2: Run the program.
% LLVM_PROFILE_FILE="foo.profraw" ./foo
```

Note that continuous mode is also used on Fuchsia where it's the only supported
mode, but the implementation is different. The Darwin and Linux implementation
relies on padding and the ability to map a file over the existing memory
mapping which is generally only available on POSIX systems and isn't suitable
for other platforms.

On Fuchsia, we rely on the ability to relocate counters at runtime using a
level of indirection. On every counter access, we add a bias to the counter
address. This bias is stored in `__llvm_profile_counter_bias` symbol that's
provided by the profile runtime and is initially set to zero, meaning no
relocation. The runtime can map the profile into memory at arbitrary locations,
and set bias to the offset between the original and the new counter location,
at which point every subsequent counter access will be to the new location,
which allows updating profile directly akin to the continuous mode.

The advantage of this approach is that it doesn't require any special OS support.
The disadvantage is the extra overhead due to additional instructions required
for each counter access (overhead both in terms of binary size and performance)
plus duplication of counters (i.e. one copy in the binary itself and another
copy that's mapped into memory). This implementation can be also enabled for
other platforms by passing the `-runtime-counter-relocation` option to the
backend during compilation.

For a program such as the [Lit](https://llvm.org/docs/CommandGuide/lit.html)
testing tool, which invokes other programs, it may be necessary to set
`LLVM_PROFILE_FILE` for each invocation. The pattern strings "%p" or "%Nm"
may help to avoid corruption due to concurrency. Note that "%p" is also a Lit
token and needs to be escaped as "%%p".

```console
% clang++ -fprofile-instr-generate -fcoverage-mapping -mllvm -runtime-counter-relocation foo.cc -o foo
```

## Creating coverage reports

Raw profiles must be **indexed** before they can be used to generate
coverage reports. This is done using the "merge" tool in `llvm-profdata`
(which can combine multiple raw profiles and index them at the same time):

```console
# Step 3(a): Index the raw profile.
% llvm-profdata merge -sparse foo.profraw -o foo.profdata
```

For an example of merging multiple profiles created by testing,
see the LLVM [coverage build script](https://github.com/llvm/llvm-zorg/blob/main/zorg/jenkins/jobs/jobs/llvm-coverage).

There are multiple different ways to render coverage reports. The simplest
option is to generate a line-oriented report:

```console
# Step 3(b): Create a line-oriented coverage report.
% llvm-cov show ./foo -instr-profile=foo.profdata
```

This report includes a summary view as well as dedicated sub-views for
templated functions and their instantiations. For our example program, we get
distinct views for `foo<int>(...)` and `foo<float>(...)`. If
`-show-line-counts-or-regions` is enabled, `llvm-cov` displays sub-line
region counts (even in macro expansions):

```none
    1|   20|#define BAR(x) ((x) || (x))
                           ^20     ^2
    2|    2|template <typename T> void foo(T x) {
    3|   22|  for (unsigned I = 0; I < 10; ++I) { BAR(I); }
                                   ^22     ^20  ^20^20
    4|    2|}
------------------
| void foo<int>(int):
|      2|    1|template <typename T> void foo(T x) {
|      3|   11|  for (unsigned I = 0; I < 10; ++I) { BAR(I); }
|                                     ^11     ^10  ^10^10
|      4|    1|}
------------------
| void foo<float>(int):
|      2|    1|template <typename T> void foo(T x) {
|      3|   11|  for (unsigned I = 0; I < 10; ++I) { BAR(I); }
|                                     ^11     ^10  ^10^10
|      4|    1|}
------------------
```

If `--show-branches=count` and `--show-expansions` are also enabled, the
sub-views will show detailed branch coverage information in addition to the
region counts:

```none
------------------
| void foo<float>(int):
|      2|    1|template <typename T> void foo(T x) {
|      3|   11|  for (unsigned I = 0; I < 10; ++I) { BAR(I); }
|                                     ^11     ^10  ^10^10
|  ------------------
|  |  |    1|     10|#define BAR(x) ((x) || (x))
|  |  |                             ^10     ^1
|  |  |  ------------------
|  |  |  |  Branch (1:17): [True: 9, False: 1]
|  |  |  |  Branch (1:24): [True: 0, False: 1]
|  |  |  ------------------
|  ------------------
|  |  Branch (3:23): [True: 10, False: 1]
|  ------------------
|      4|    1|}
------------------
```

If the application was instrumented for Modified Condition/Decision Coverage
(MC/DC) using the clang option `-fcoverage-mcdc`, an MC/DC subview can be
enabled using `--show-mcdc` that will show detailed MC/DC information for
each complex condition boolean expression containing at most six conditions.

To generate a file-level summary of coverage statistics instead of a
line-oriented report, try:

```console
# Step 3(c): Create a coverage summary.
% llvm-cov report ./foo -instr-profile=foo.profdata
Filename           Regions    Missed Regions     Cover   Functions  Missed Functions  Executed       Lines      Missed Lines     Cover     Branches    Missed Branches     Cover
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
/tmp/foo.cc             13                 0   100.00%           3                 0   100.00%          13                 0   100.00%           12                  2    83.33%
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
TOTAL                   13                 0   100.00%           3                 0   100.00%          13                 0   100.00%           12                  2    83.33%
```

The `llvm-cov` tool supports specifying a custom demangler, writing out
reports in a directory structure, and generating HTML reports. For the full
list of options, please refer to the [command guide](https://llvm.org/docs/CommandGuide/llvm-cov.html).

A few final notes:

- The `-sparse` flag is optional but can produce dramatically smaller
  indexed profiles. This option should not be used if the indexed profile will
  be reused for PGO.

- Raw profiles can be discarded after they are indexed. Advanced use of the
  profile runtime library allows an instrumented program to merge profiling
  information directly into an existing raw profile on disk. The details are
  out of scope.

- The `llvm-profdata` tool can be used to merge multiple raw or
  indexed profiles. To combine profiling data from multiple runs of a program,
  try e.g:

  ```console
  % llvm-profdata merge -sparse foo1.profraw foo2.profdata -o foo3.profdata
  ```

## Exporting coverage data

Coverage data can be exported into JSON using the `llvm-cov export`
sub-command. There is a comprehensive reference which defines the structure of
the exported data at a high level in the llvm-cov source code.

## Interpreting reports

There are six statistics tracked in a coverage summary:

- Function coverage is the percentage of functions which have been executed at
  least once. A function is considered to be executed if any of its
  instantiations are executed.

- Instantiation coverage is the percentage of function instantiations which
  have been executed at least once. Template functions and static inline
  functions from headers are two kinds of functions which may have multiple
  instantiations. This statistic is hidden by default in reports, but can be
  enabled via the `-show-instantiation-summary` option.

- Line coverage is the percentage of code lines which have been executed at
  least once. Only executable lines within function bodies are considered to be
  code lines.

- Region coverage is the percentage of code regions which have been executed at
  least once. A code region may span multiple lines (e.g in a large function
  body with no control flow). However, it's also possible for a single line to
  contain multiple code regions (e.g in "return x || y && z").

- Branch coverage is the percentage of "true" and "false" branches that have
  been taken at least once. Each branch is tied to individual conditions in the
  source code that may each evaluate to either "true" or "false". These
  conditions may comprise larger boolean expressions linked by boolean logical
  operators. For example, "x = (y == 2) || (z < 10)" is a boolean expression
  comprised of two individual conditions, each of which evaluates to
  either true or false, producing four total branch outcomes.

- Modified Condition/Decision Coverage (MC/DC) is the percentage of individual
  branch conditions that have been shown to independently affect the decision
  outcome of the boolean expression they comprise. This is accomplished using
  the analysis of executed control flow through the expression (i.e. test
  vectors) to show that as a condition's outcome is varied between "true" and
  false", the decision's outcome also varies between "true" and false", while
  the outcome of all other conditions is held fixed (or they are masked out as
  unevaluatable, as happens in languages whose logical operators have
  short-circuit semantics). MC/DC builds on top of branch coverage and
  requires that all code blocks and all execution paths have been tested. This
  statistic is hidden by default in reports, but it can be enabled via the
  `-show-mcdc-summary` option as long as code was also compiled using the
  clang option `-fcoverage-mcdc`.

  - Boolean expressions comprised of only one condition (and therefore
    have no logical operators) are not included in MC/DC analysis and are
    trivially deducible using branch coverage.

Of these six statistics, function coverage is usually the least granular while
branch coverage (with MC/DC) is the most granular. 100% branch coverage for a
function implies 100% region coverage for a function. The project-wide totals
for each statistic are listed in the summary.

## Format compatibility guarantees

- There are no backwards or forwards compatibility guarantees for the raw
  profile format. Raw profiles may be dependent on the specific compiler
  revision used to generate them. It's inadvisable to store raw profiles for
  long periods of time.
- Tools must retain **backwards** compatibility with indexed profile formats.
  These formats are not forwards-compatible: i.e, a tool which uses format
  version X will not be able to understand format version (X+k).
- Tools must also retain **backwards** compatibility with the format of the
  coverage mappings emitted into instrumented binaries. These formats are not
  forwards-compatible.
- The JSON coverage export format has a (major, minor, patch) version triple.
  Only a major version increment indicates a backwards-incompatible change. A
  minor version increment is for added functionality, and patch version
  increments are for bugfixes.

## Impact of llvm optimizations on coverage reports

llvm optimizations (such as inlining or CFG simplification) should have no
impact on coverage report quality. This is due to the fact that the mapping
from source regions to profile counters is immutable, and is generated before
the llvm optimizer kicks in. The optimizer can't prove that profile counter
instrumentation is safe to delete (because it's not: it affects the profile the
program emits), and so leaves it alone.

Note that this coverage feature does not rely on information that can degrade
during the course of optimization, such as debug info line tables.

## Using the profiling runtime without static initializers

By default the compiler runtime uses a static initializer to determine the
profile output path and to register a writer function. To collect profiles
without using static initializers, do this manually:

- Export an `int __llvm_profile_runtime` symbol from each instrumented shared
  library and executable. When the linker finds a definition of this symbol, it
  knows to skip loading the object which contains the profiling runtime's
  static initializer. If adding such exports is difficult in your build system,
  an alternative is to compile all instrumented code with
  `-mllvm -instrprof-runtime-hook=false`.
- Include `<profile/instr_prof_interface.h>` to declare the profiling runtime
  APIs. (If including compiler interface headers is challenging in your build
  environment, all of the functions below can instead be forward-declared
  directly, using `extern "C"` in C++ files.)
- Call `void __llvm_profile_initialize_file(void)` once from each instrumented
  executable. This function parses `LLVM_PROFILE_FILE`, sets the output path,
  and truncates any existing files at that path. To get the same behavior
  without truncating existing files, pass a filename pattern string to `void
  __llvm_profile_set_filename(const char *)`. These calls can be placed
  anywhere so long as they precede all calls to `__llvm_profile_write_file`.
  - Note: You can call `const char *__llvm_profile_get_filename(void)` to get
    the currently configured filename. This returns a `malloc`-allocated string
    that must be passed to `free()` (or a *static* `""` on allocation failure).
- Call `int __llvm_profile_write_file(void)` to write out a profile. This
  function returns 0 on success, and a non-zero value otherwise. Calling this
  function multiple times appends profile data to an existing on-disk raw
  profile.

### Using the profiling runtime without a filesystem

The profiling runtime also supports freestanding environments that lack a
filesystem. The runtime ships as a static archive that's structured to make
dependencies on a hosted environment optional, depending on what features
the client application uses.

The first step is to export `__llvm_profile_runtime`, as above, to disable
the default static initializers. Instead of calling the `*_file()` APIs
described above, use the following functions from
`<profile/instr_prof_interface.h>` to save the profile directly to a buffer
under your control:

- Call `uint64_t __llvm_profile_get_size_for_buffer(void)` to determine the
  size of the profile. You'll need to allocate a buffer of this size.
- Call `int __llvm_profile_write_buffer(char *Buffer)` to copy the current
  counters to `Buffer`, which is expected to already be allocated and big
  enough for the profile.
- Optionally, call `void __llvm_profile_reset_counters(void)` to reset the
  counters before entering a specific section to be profiled. This is only
  useful if there is some setup that should be excluded from the profile.

You can also merge raw profile data from an existing buffer into the current
process's in-memory counters:

- Call `int __llvm_profile_check_compatibility(const char *ProfileData,
  uint64_t ProfileSize)` to verify that the raw profile in `ProfileData` (of
  size `ProfileSize` bytes) was generated by the same binary and structurally
  matches the in-process counters and bitmaps. This function returns 0 on
  success, and a non-zero value otherwise.
- Call `int __llvm_profile_merge_from_buffer(const char *ProfileData, uint64_t
  ProfileSize)` to merge the raw profile in `ProfileData` into the in-process
  counters and bitmaps. **The caller is expected to have verified compatibility
  beforehand.** This function returns 0 on success, and a non-zero value if the
  profile data is invalid or corrupted.

(serial-console-output)=

## Serial console output

Some instrumented targets cannot store raw profiles on a filesystem, but do
expose a serial console (`stderr`) that a host machine can capture. On such
targets the profiling runtime can write the raw profile to the serial console
as a sequence of ASCII lines. The host can then pick these lines out of the
captured console log and reassemble them into an ordinary raw profile file,
which can then be indexed and reported on with `llvm-profdata` and
`llvm-cov` as usual.

Serial console output is enabled with the "%s" pattern string (see
[Running the instrumented program](#running-the-instrumented-program)): the runtime creates no profile file and,
when the program exits, serializes the in-memory counters into the raw profile
format and writes the result to the serial console. The expanded filename
pattern is embedded in the output as the **profile name**: "%s" itself expands
to nothing, and other pattern strings such as "%p" expand as usual. When
several instrumented programs share a console, use distinct profile names. The
name should not contain `:`, which is a field separator in the line format
below.

This mode is referred to as **one-shot** output below: the whole profile is
emitted at once, when the program exits. Combining "%s" with "%c" switches to
{ref}`continuous-serial-console-output` instead.

### Line format

The emitted data is the exact byte sequence the runtime would otherwise have
written into a raw profile file, compressed with zlib when zlib is available on
the target (see [Compression](#compression)). The data is split into chunks, which are
transmitted one per line.

For example, a run with `LLVM_PROFILE_FILE="foo%s"` whose emitted data is
4050 bytes long, on a console whose lines take up to 1000 bytes of payload,
prints:

```none
[foo:0:zlib]:789c...
[foo:3e8:zlib]:...
[foo:7d0:zlib]:...
[foo:bb8:zlib]:...
[foo:fa0:zlib]:...
```

In full, a line is `[name:offset[:zlib]]:payload`, where the bracketed part
is the line's header. A line consists of:

- `name`: the profile name, as described above.

- `offset`: the byte offset of the chunk's first byte within the emitted data
  (in the compressed stream, when the data is compressed), written in lowercase
  hexadecimal without a `0x` prefix. Within one dump, offsets start at 0 and
  strictly increase.

- `:zlib`: an optional marker, present on every line when the data is
  compressed and on none when it is not.

- `payload`: the chunk's bytes, encoded in lowercase hexadecimal, two
  characters per byte. The line ends with a single newline.

The numbers in the example are chosen so that the last chunk is shorter than
the others and the offsets are easy to check. The 4050 bytes of emitted data
take four lines of 1000 bytes of payload each and a fifth line with the
remaining 50 bytes. The offsets are hexadecimal: `3e8`, `7d0`, `bb8` and
`fa0` stand for 1000, 2000, 3000 and 4000, so every line starts right after
the previous one. The payloads are abbreviated; the `789c` at the start of
the first one is the two-byte header of the zlib stream, not a part of the
profile.

The runtime splits the data so that an entire line fits into a single console
write; the per-line limit is an implementation detail of the console driver.
The host must not rely on a particular chunk size or chunk count: the
`offset` field is authoritative.

The runtime emits each profile line with a single console write, so the runtime
never splits a profile line; other output, such as the program's own, can still
appear between profile lines, and output that does not end with a newline can
even abut the start of a profile line. The host should therefore recognize
profile lines by their bracketed header rather than by adjacency, and must not
assume that a profile line always begins a console line.

### Compression

Raw profiles compress well, and compressing them also lowers the time it takes
to emit them. The profiling runtime does not link against zlib itself: it
refers to the two zlib functions it needs, `compressBound` and `compress2`,
through weak symbols and uses them only if the instrumented binary provides
them. Linking zlib into the instrumented binary (for example with `-lz`) is
all it takes to enable compression: the runtime compresses the entire emitted
data with zlib at the default compression level before splitting it into lines,
and marks each line with `:zlib`. The hex-decoded bytes of one dump,
concatenated in offset order, form a single zlib stream (as produced by zlib's
`compress2` function) and can be inflated with any zlib implementation.

When zlib is not linked, the data is emitted uncompressed, the lines carry no
marker, and the runtime prints a note explaining that compression was not
applied. The `:zlib` marker is the only signal the host needs: a dump is
either fully compressed or fully uncompressed.

(serial-console-reconstruct)=

### Reconstructing the profile on the host

To turn a captured console log back into a raw profile:

1. Select the lines that belong to the profile: those that contain the
   `[name:` header, where `name` is the profile name (see the note above
   about console lines that begin with other output).

2. Order the lines by `offset` and concatenate the hexadecimal payloads.

3. Hex-decode the result into bytes.

4. If the lines carried the `:zlib` marker, inflate the bytes with zlib.

5. Save the bytes into a file, conventionally named after the profile name, and
   index it with `llvm-profdata`:

   ```console
   % llvm-profdata merge -sparse foo.profraw -o foo.profdata
   ```

An `offset` of 0 marks the beginning of a dump: if the profile is emitted
more than once, each dump starts over and the dumps must be reassembled
separately.

(continuous-serial-console-output)=

## Continuous serial console output

Combining the "%c" and "%s" pattern strings makes the runtime emit coverage
continuously over the serial console while the program runs. For example,
`LLVM_PROFILE_FILE="foo%s%c"` enables continuous output with `foo` as the
profile name: as in one-shot output, the expanded pattern is the profile name
embedded in every line. The output is a series of **sequences**. The first one,
the **snapshot**, is a complete copy of the raw profile; every later sequence
carries only the bytes of the profile that have changed since the previous one.
The raw profile can be rebuilt from this output at any moment, so the coverage
is not lost even if the program crashes or is killed before it exits normally.

Unlike the file-backed continuous mode enabled by "%c" alone, which syncs the
counters into a profile file on a filesystem, the console variant needs no
filesystem support and creates no profile file. At runtime initialization the
profiling runtime starts a background thread that works in passes: in each pass
it re-serializes the in-memory profile and, if the profile has changed, emits a
new sequence with the differences relative to the last sequence it successfully
wrote. The thread sleeps for a millisecond between passes. Without diffs it
keeps the thread from polling the counters in a tight loop and loading the CPU;
with diffs it limits the rate of the sequences printed to the console. On
orderly exit the runtime asks the thread to stop, and the thread runs one final
pass before exiting, which emits the changes accumulated since the previous
sequence, if any. If the program dies without a chance to run its exit
handlers, the sequences emitted up to that point remain in the console log, so
the coverage they describe is not lost. The host may capture the console while
the program runs or read the log afterwards, but it must have the complete
output from the very beginning.

### Delayed and parallel snapshot modes

By default the background thread writes the snapshot while the program is
already running ("parallel" mode). If the program exits normally, the runtime
waits for the thread to finish, so the snapshot is written in full even when
the program is short-lived. But if the program dies without running its exit
handlers, for example because it crashes or is killed, the output may stop in
the middle of the snapshot, and in that case no coverage data can be recovered,
since all later sequences only describe changes to the snapshot. Adding "%d" to
the pattern switches the writing of the snapshot to "delayed" mode: the runtime
writes the complete snapshot on the main thread before the program starts
executing, and only then starts the background thread. This trades startup
latency (the entire raw profile must be written to the console before the
program's own code starts to run) for a guaranteed snapshot. If writing the
snapshot fails, the runtime prints a warning and continues as in "parallel"
mode. "%d" without both "%s" and "%c" has no effect; the runtime ignores it
with a warning.

### Line format

Continuous output reuses the one-shot lines (see [Serial console output](#serial-console-output)),
extending the header with a sequence number and with per-sequence chunk
counters:

```none
[foo:0:con:1:1/3]:0101001000010203
[foo:8:con:1:2/3]:0405060708090a0b
[foo:10:con:1:3/3]:0c0d0e0f
[foo:0:con:2:1/2]:0101040244550101
[foo:8:con:2:2/2]:0c02ccdd
```

In full, a continuous line is `[name:offset:con:seq:i/n[:zlib]]:payload`, and
it consists of:

- `name`: the profile name, as in one-shot output.

- `offset`: the byte offset of the chunk's first byte within the data of its
  sequence, encoded as in one-shot output. Unlike in one-shot output, where one
  dump covers the whole profile and has a single set of offsets, every sequence
  is counted from 0 on its own, which is why the example has two lines with an
  offset of 0.

- `con`: a tag that marks the line as part of the continuous output. Within
  one program run the formats do not mix: in continuous mode every profile line
  carries `:con:`, and in one-shot output none does.

- `seq`: the sequence number, written in decimal. Sequence numbers start at
  1, and the snapshot is sequence 1.

- `i/n`: `i` is the 1-based index of this line's chunk within the sequence,
  and `n` is the number of chunks in the sequence, both written in decimal.

- `:zlib`: an optional marker, with the same meaning as in one-shot output.

- `payload`: the chunk's bytes, encoded as in one-shot output.

The example shows the output for the 16-byte profile of the example in
[Patch records](#patch-records) below, without zlib linked, on a console that accepts only
eight bytes of payload per line, so that the split into chunks is easy to see.
The offsets are hexadecimal: the third line of the snapshot starts at `10`,
right after the 16 payload bytes of the first two. Sequence 1 is the snapshot,
a single patch record: `01 01 00 10` says that the record's `offset` and
`size` fields take one byte each and that the record covers 16 profile bytes
starting at offset 0, and the remaining 16 bytes, `00 01 02 ... 0f`, are the
profile itself. Sequence 2 carries two records, and its first line ends right
after the `01 01` that opens the second record. A sequence is cut into chunks
wherever a line is full, so a record may span several lines, and a line may
contain several records.

With zlib linked, each sequence would be compressed as a whole before being
split into lines, and every line would carry `:zlib`. The payloads would then
begin with `789c`: these two bytes are the header of the zlib stream itself,
not a part of the profile data (see [Per-sequence compression](#per-sequence-compression)).

Note that the `offset` in the line header counts the bytes of the sequence as
it is written to the console. It has nothing to do with the `offset` field of
the patch records described below, which counts the bytes of the raw profile
itself.

### Patch records

The payload of a sequence is a series of **patch records**:

- 1 byte: `offset_len`, the length of the `offset` field.

- 1 byte: `size_len`, the length of the `size` field.

- `offset_len` bytes: `offset`, the position of the record's data within
  the raw profile (not to be confused with the `offset` in the line header),
  encoded as a minimal-length little-endian integer.

- `size_len` bytes: `size`, the length of the record's data, encoded like
  `offset`.

- `size` bytes: the data itself.

The layout of one record is:

```none
+----------------------------------------------------------------+
|                      offset_len (1 byte)                       |
+----------------------------------------------------------------+
|                       size_len (1 byte)                        |
+----------------------------------------------------------------+
|                   offset (offset_len bytes)                    |
+----------------------------------------------------------------+
|                     size (size_len bytes)                      |
+----------------------------------------------------------------+
|                       data (size bytes)                        |
+----------------------------------------------------------------+
```

Both length fields hold values from 1 to `sizeof(size_t)`, i.e. up to 8 on
64-bit targets and up to 4 on 32-bit ones. The records of one sequence are
concatenated with no separators and no padding, and the payload ends with the
last byte of the final record's data; the length fields make every record
self-describing, so the host can walk the payload record by record until it is
exhausted. Within one sequence, the records are emitted in ascending `offset`
order and the ranges they cover are disjoint, so they may be applied in any
order. Applying a record overwrites the profile bytes in
`[offset, offset + size)` with the record's data.

Every sequence after the snapshot results from a byte-for-byte comparison: in
each pass, the background thread serializes the complete in-memory profile,
compares that serialization with its copy of the previous sequence's
serialization, and emits a new sequence with one record per contiguous block of
changed bytes, carrying the new content.

The snapshot needs no comparison: it is a single record whose `offset` is 0
and whose `size` covers the entire serialized profile.

The serialized profile has a fixed size for the lifetime of the process, so the
`offset` of a record refers to the same position in the raw profile in every
sequence.

Changed blocks separated by only a few unchanged bytes (currently four) are
merged into one record, so a record may also carry unchanged bytes; the host
applies records as they are, byte for byte. The four-byte threshold matches
the minimum size of a patch record header: one byte each for `offset_len`,
`size_len`, `offset`, and `size`. This balances the cost of including
unchanged bytes against the overhead of a separate record.

For a concrete example, imagine a very small instrumented binary whose
serialized raw profile is 16 bytes long, run with the profile name `foo`, on
a console whose lines are long enough that every sequence fits on a single
line, and without zlib linked, so that the payloads are uncompressed and
readable. Say the profile bytes are 00 01 02 ... 0f, each byte holding its own
offset. The snapshot, sequence 1, is a single record: a two-byte header, an
offset of 0, a size of 0x10, and the 16 profile bytes:

```none
[foo:0:con:1:1/1]:01010010000102030405060708090a0b0c0d0e0f
```

Suppose the program then executes code that changes the profile bytes at
offsets 4-5 and 12-13. Sequence 2 carries one record per changed block:

```none
[foo:0:con:2:1/1]:01010402445501010c02ccdd
```

The first record reads: `offset_len` 0x01, `size_len` 0x01, `offset`
0x04, `size` 0x02, and the data bytes 44 55; the second record locates its
two data bytes at offset 0x0c. If a later pass changes bytes 4-5 and 7-8 while
byte 6 stays unchanged, the two changed blocks are separated by a single
unchanged byte, which is within the merge threshold: sequence 3 carries a
single record that covers bytes 4-8, unchanged byte included:

```none
[foo:0:con:3:1/1]:010104051234065678
```

Applying the three sequences in order to a 16-byte buffer reproduces the
profile: the snapshot fills the buffer, sequence 2 overwrites bytes 4-5 and
12-13, and sequence 3 overwrites bytes 4-8. With zlib linked, the same payloads
would be deflated before emission and every line would carry `:zlib`, so the
patch records would not be readable in the console log as they are here.

### Sequence semantics

Sequence numbers start at 1 and increase by one with each sequence that is
written in full. The snapshot is always emitted; every later sequence is
emitted only when the counters have actually changed since the previous one.

If writing a sequence fails midway, for example on a console error after some
of its chunks have already been written, the runtime does not advance the
sequence number: the next pass is again compared with the last sequence written
in full and is emitted under the same number, so it carries all the changes
since that sequence. The console can then carry an incomplete attempt followed
by a complete one, both with the same number. In the following example, the
first attempt to write sequence 3 stops after its second chunk:

```none
[foo:0:con:3:1/5:zlib]:...
[foo:2bc:con:3:2/5:zlib]:...
[foo:0:con:3:1/5:zlib]:...
[foo:2bc:con:3:2/5:zlib]:...
[foo:578:con:3:3/5:zlib]:...
[foo:834:con:3:4/5:zlib]:...
[foo:af0:con:3:5/5:zlib]:...
```

The chunks of the retry need not be the same as those of the failed attempt,
since its payload is serialized anew. Each attempt begins with the line whose
`offset` is 0. For each sequence number, the host should keep the last
attempt whose chunk set is complete (all `n` chunks present) and drop the
rest. Sequences must be applied in `seq` order, and every sequence since the
snapshot is needed: a sequence lost in transit cannot be recovered from the
later ones.

### Per-sequence compression

Each sequence's payload is compressed as a single zlib stream (as produced by
zlib's `compress2` function) before being split into chunks, so the host must
inflate every sequence on its own: the payloads of several sequences
concatenated together are not a zlib stream. Compression is enabled the same
way as in one-shot output (see [Compression](#compression)): link zlib into the instrumented
binary, and the runtime deflates every sequence's payload, the snapshot
included. As in one-shot output, the `:zlib` marker is then present on every
line of a compressed sequence and on none of them when the sequence is not
compressed. Whether zlib is available is decided once per run, so in practice
all sequences of a run are compressed or none is; a sequence whose compression
attempt nevertheless fails is emitted uncompressed.

### Reconstructing the profile on the host

The procedure mirrors the one-shot one (see {ref}`serial-console-reconstruct`),
but applies to the continuous output, where the captured lines must first be
grouped into attempts and sequences:

1. Group the captured profile lines by their `seq` numbers. A sequence may
   have been written in more than one attempt (an attempt is one try at writing
   a sequence, see [Sequence semantics](#sequence-semantics)): for each sequence number keep only
   the lines of the last attempt that is complete, i.e. that has all `n`
   chunks with the numbers from 1 to `n`, and drop the lines of every other
   attempt.

2. For each sequence in order, take the chunks of the kept attempt in the order
   of their numbers `i`, concatenate and hex-decode their payloads, and
   inflate the result if the lines carried `:zlib`.

3. Apply the records of the sequence to the profile buffer: the snapshot's
   single record initializes the buffer, and each later sequence overwrites the
   changed ranges.

4. Save the final buffer into a file conventionally named after the profile
   name and index it:

   ```console
   % llvm-profdata merge -sparse foo.profraw -o foo.profdata
   ```

After every applied sequence the buffer is itself a complete raw profile, so
the coverage can be inspected for any moment covered by the captured log.

## Collecting coverage reports for the llvm project

To prepare a coverage report for llvm (and any of its sub-projects), add
`-DLLVM_BUILD_INSTRUMENTED_COVERAGE=On` to the CMake configuration. Raw
profiles will be written to `$BUILD_DIR/profiles/`. To prepare an html
report, run `llvm/utils/prepare-code-coverage-artifact.py`.

To specify an alternate directory for raw profiles, use
`-DLLVM_PROFILE_DATA_DIR`. To change the size of the profile merge pool, use
`-DLLVM_PROFILE_MERGE_POOL_SIZE`.

## Drawbacks and limitations

- Prior to version 2.26, the GNU binutils BFD linker cannot link programs
  compiled with `-fcoverage-mapping` in its `--gc-sections` mode. Possible
  workarounds include disabling `--gc-sections`, upgrading to a newer version
  of BFD, or using the Gold linker.

- Code coverage does not handle unpredictable changes in control flow or stack
  unwinding in the presence of exceptions precisely. Consider the following
  function:

  ```cpp
  int f() {
    may_throw();
    return 0;
  }
  ```

  If the call to `may_throw()` propagates an exception into `f`, the code
  coverage tool may mark the `return` statement as executed even though it is
  not. A call to `longjmp()` can have similar effects.

## Clang implementation details

This section may be of interest to those wishing to understand or improve
the clang code coverage implementation.

### Gap regions

Gap regions are source regions with counts. A reporting tool cannot set a line
execution count to the count from a gap region unless that region is the only
one on a line.

Gap regions are used to eliminate unnatural artifacts in coverage reports, such
as red "unexecuted" highlights present at the end of an otherwise covered line,
or blue "executed" highlights present at the start of a line that is otherwise
not executed.

### Branch regions

When viewing branch coverage details in source-based file-level sub-views using
`--show-branches`, it is recommended that users show all macro expansions
(using option `--show-expansions`) since macros may contain hidden branch
conditions. The coverage summary report will always include these macro-based
boolean expressions in the overall branch coverage count for a function or
source file.

Branch coverage is not tracked for constant folded branch conditions since
branches are not generated for these cases. In the source-based file-level
sub-view, these branches will simply be shown as `[Folded - Ignored]` so that
users are informed about what happened.

Branch coverage is tied directly to branch-generating conditions in the source
code. Users should not see hidden branches that aren't actually tied to the
source code.

### MC/DC Instrumentation

When instrumenting for Modified Condition/Decision Coverage (MC/DC) using the
clang option `-fcoverage-mcdc`, there are two hard limits.

The maximum number of terms is limited to 32767, which is practical for
handwritten expressions. To be more restrictive in order to enforce coding rules,
use `-Xclang -fmcdc-max-conditions=n`. Expressions with exceeded condition
counts `n` will generate warnings and will be excluded in the MC/DC coverage.

The number of test vectors (the maximum number of possible combinations of
expressions) is limited to 2,147,483,646. In this case, approximately
256MiB (==2GiB/8) is used to record test vectors.

To reduce memory usage, users can limit the maximum number of test vectors per
expression with `-Xclang -fmcdc-max-test-vectors=m`.
If the number of test vectors resulting from the analysis of an expression
exceeds `m`, a warning will be issued and the expression will be excluded
from the MC/DC coverage.

The number of test vectors `m`, for `n` terms in an expression, can be
`m <= 2^n` in the theoretical worst case, but is usually much smaller.
In simple cases, such as expressions consisting of a sequence of single
operators, `m == n+1`. For example, `(a && b && c && d && e && f && g)`
requires 8 test vectors.

Expressions such as `((a0 && b0) || (a1 && b1) || ...)` can cause the
number of test vectors to increase exponentially.

### Switch statements

The region mapping for a switch body consists of a gap region that covers the
entire body (starting from the '{' in 'switch (...) {', and terminating where the
last case ends). This gap region has a zero count: this causes "gap" areas in
between case statements, which contain no executable code, to appear uncovered.

When a switch case is visited, the parent region is extended: if the parent
region has no start location, its start location becomes the start of the case.
This is used to support switch statements without a `CompoundStmt` body, in
which the switch body and the single case share a count.

For switches with `CompoundStmt` bodies, a new region is created at the start
of each switch case.

Branch regions are also generated for each switch case, including the default
case. If there is no explicitly defined default case in the source code, a
branch region is generated to correspond to the implicit default case that is
generated by the compiler. The implicit branch region is tied to the line and
column number of the switch statement condition since no source code for the
implicit case exists.
