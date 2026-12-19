# llvm-dwp - merge split DWARF (.dwo) files

:::{program} llvm-dwp
:::

## SYNOPSIS

{program}`llvm-dwp` \[*options*\] \[*input...*\]

## DESCRIPTION

{program}`llvm-dwp` is a DWARF packaging utility that merges Split DWARF object
files (`.dwo`) and/or existing DWARF package files (`.dwp`) into a single
consolidated DWARF package file (`.dwp`). It is intended as a replacement for
GNU's {program}`dwp`.

When compiling with Split DWARF (for example, `clang -g -gsplit-dwarf`), debug
information is split between skeleton units in `.o` files and the bulk of the
DWARF information in companion `.dwo` files. {program}`llvm-dwp` collects
`.dwo` and `.dwp` inputs (listed directly on the command line, passed via
response files (`@<FILE>`), or discovered from executables, shared libraries,
or object files via {option}`-e`) and merges them into a single `.dwp` file.
Positional inputs are processed first, followed by inputs discovered via
{option}`-e` in argument order. Intermediate `.dwp` files produced by earlier
invocations can be passed as inputs to perform hierarchical packaging.

During merging, {program}`llvm-dwp`:

- Deduplicates strings in `.debug_str.dwo` and remaps `.debug_str_offsets.dwo`
  entries accordingly.
- Deduplicates type units by their 64-bit type signature (`.debug_types.dwo` in
  DWARF v4; `DW_UT_split_type` units in `.debug_info.dwo` in DWARF v5).
- Reports an error on duplicate compilation unit DWO IDs.
- Emits `.debug_cu_index` (when compilation units are present) and
  `.debug_tu_index` (when type units are present) hash tables for lookup by
  debuggers and symbolizers.
- Requires all input compilation units (and any index sections in intermediate
  `.dwp` inputs) to share the same DWARF version: DWARF v4 produces v2 index
  sections and DWARF v5 produces v5 index sections.
- Decompresses ELF input sections marked with `SHF_COMPRESSED` (zlib or zstd,
  when LLVM is built with support for them) and writes output sections
  uncompressed.

Note that the DWARF package index format and {program}`llvm-dwp` operate on
32-bit DWARF (DWARF32) units and 32-bit section contribution offsets, except
for DWARF64 `.debug_str_offsets.dwo` tables produced with
{option}`--dwarf64-str-offsets-promotion`.

If no `.dwo` or `.dwp` inputs are supplied (including when {option}`-e` finds no
referenced `.dwo` files), {program}`llvm-dwp` emits a warning and exits with
status 0 without creating an output file.

All options accept either a single leading dash (`-`) or double leading dash
(`--`).

## EXAMPLES

Package `.dwo` files directly:

```console
$ clang++ -g -gsplit-dwarf -c a.cpp b.cpp
$ clang++ a.o b.o -o app
$ llvm-dwp a.dwo b.dwo -o app.dwp
```

Discover `.dwo` files automatically from a linked executable:

```console
$ llvm-dwp -e app -o app.dwp
```

Merge intermediate `.dwp` files hierarchically:

```console
$ llvm-dwp lib1_a.dwo lib1_b.dwo -o lib1.dwp
$ llvm-dwp lib1.dwp main.dwo -o app.dwp
```

Handle large binaries that exceed 32-bit string table or section index offset
limits:

```console
$ llvm-dwp -e huge_app -o huge_app.dwp \
    --dwarf64-str-offsets-promotion=enabled \
    --continue-on-cu-index-overflow=soft-stop \
    --prioritize-discard-path=third_party/
```

## OPTIONS

:::{option} -e <filename>
Specify an executable, shared library, or object file from which to extract
referenced `.dwo` files by reading `DW_AT_dwo_name` or `DW_AT_GNU_dwo_name`
from its skeleton compile units. `<filename>` must be passed as a separate
argument (not `-e<filename>` or `-e=<filename>`). May be specified multiple
times and combined with positional input files.

When `DW_AT_comp_dir` is present, relative `.dwo` paths are resolved against
`DW_AT_comp_dir`, falling back to the raw attribute value if the resolved path
does not exist and the raw path does.

Unlike GNU {program}`dwp`, `-e` does not imply a default output filename;
{option}`-o` must still be specified whenever inputs are present.
:::

:::{option} -o <filename>
Specify the output `.dwp` file. `<filename>` must be passed as a separate
argument (not `-o<filename>` or `-o=<filename>`). Required whenever at least
one `.dwo` or `.dwp` input is present. Specify `-` to write to standard output.
:::

:::{option} --continue-on-cu-index-overflow[=<value>]
Control behavior when an indexed `.debug_*.dwo` section contribution offset
overflows the 32-bit (4 GiB) limit of `.debug_cu_index` or `.debug_tu_index`.
(`.debug_str.dwo` is not indexed by these tables; see
{option}`--dwarf64-str-offsets-promotion` for string tables exceeding 4 GiB.)

When this option is omitted, an overflow is a fatal error. Passing
`--continue-on-cu-index-overflow` without `=<value>` is equivalent to
`--continue-on-cu-index-overflow=continue`. Valid `<value>` arguments are:

- `continue`: Downgrade the 4 GiB offset overflow error to a warning and
  continue writing remaining units. Because index offsets are 32-bit, they wrap
  modulo 4 GiB, which can leave overflowing entries unusable by debuggers.
- `soft-stop`: Emit a warning and stop adding further units once an overflow
  would occur, producing a truncated but valid `.dwp` file containing the units
  processed before the overflow. Can be combined with
  {option}`--prioritize-discard-path`.
:::

:::{option} --dwarf64-str-offsets-promotion[=<value>]
Control automatic promotion of DWARF v5 DWARF32 `.debug_str_offsets.dwo` tables
to DWARF64 when the merged `.debug_str.dwo` section exceeds 4 GiB.

When this option is omitted, promotion is `disabled`. Passing
`--dwarf64-str-offsets-promotion` without `=<value>` is equivalent to
`--dwarf64-str-offsets-promotion=enabled`. Valid `<value>` arguments are:

- `disabled`: Do not convert DWARF32 `.debug_str_offsets.dwo` tables to
  DWARF64. String offsets exceeding 32 bits are truncated.
- `enabled`: Allow `.debug_str.dwo` to exceed 4 GiB and convert DWARF v5
  DWARF32 `.debug_str_offsets.dwo` tables to DWARF64 when an input contains
  string offsets requiring 64 bits.
- `always`: Force all DWARF v5 `.debug_str_offsets.dwo` tables to be emitted as
  DWARF64 regardless of size (primarily intended for testing).

This option applies only to DWARF v5; DWARF v4 `.debug_str_offsets.dwo`
sections have no unit header and cannot be promoted to DWARF64.
:::

:::{option} --help, -h
Display a summary of command-line options.
:::

:::{option} --prioritize-discard-path=<path>
In {option}`--continue-on-cu-index-overflow=soft-stop` mode, reorder inputs
(both positional and discovered via {option}`-e`, preserving relative order
within each group) so that files whose canonical real path matches `<path>` or
lies beneath it on a path-separator boundary are processed last and therefore
discarded first if an index overflow occurs.

If `<path>` cannot be resolved to an existing path, {program}`llvm-dwp` emits a
warning and ignores the option. Outside `soft-stop` mode, this option is
ignored.
:::

:::{option} --version
Display the version of the {program}`llvm-dwp` executable.
:::

:::{option} @<FILE>
Read command-line options and input file paths from response file `<FILE>`.
:::

## DIFFERENCES FROM GNU DWP

{program}`llvm-dwp` differs from GNU's {program}`dwp` (part of `gold`) in
several ways:

- **Option spelling and unsupported flags**: {program}`llvm-dwp` accepts
  {option}`-e` and {option}`-o` (with `-` or `--`, requiring a separate
  argument) and does not accept `--exec`, `--output`, `-V`, `-v` / `--verbose`,
  or `--verify-only` (use {manpage}`llvm-dwarfdump(1)` with `--verify` to
  validate a `.dwp` file's DWARF contents).
- **Required `-o` and multiple `-e`**: GNU {program}`dwp` defaults the output
  file to `<EXE>.dwp` when `-e EXE` is given without `-o`. {program}`llvm-dwp`
  always requires {option}`-o` when inputs are present and accepts multiple
  {option}`-e` flags, merging references from all specified files.
- **4 GiB overflow and DWARF64 string offsets**: {program}`llvm-dwp` provides
  {option}`--continue-on-cu-index-overflow`, {option}`--prioritize-discard-path`,
  and {option}`--dwarf64-str-offsets-promotion` for packages exceeding 32-bit
  offset limits.
- **Formats, compression, and sections**: {program}`llvm-dwp` supports both ELF
  and WebAssembly, always emits an ELF64 relocatable object for ELF inputs,
  decompresses standard ELF `SHF_COMPRESSED` sections rather than legacy
  `.zdebug_*` section names, and ignores unrecognized sections such as legacy
  `.debug_macinfo.dwo`.

## SUPPORTED FORMATS

The following object file formats are supported by {program}`llvm-dwp`:

- ELF (32-bit and 64-bit, little-endian and big-endian inputs; output is
  emitted as an ELF64 relocatable object preserving the machine type, OS/ABI,
  and endianness of the first input file, with `SHF_EXCLUDE` set on
  `.debug_*.dwo` sections)
- WebAssembly (WASM; emitted as a module containing custom sections)

The following Split DWARF sections are recognized and merged (other sections,
such as legacy `.debug_macinfo.dwo` and `.zdebug_*`, are ignored):

- `.debug_info.dwo`
- `.debug_types.dwo` (DWARF v4)
- `.debug_abbrev.dwo`
- `.debug_line.dwo`
- `.debug_loc.dwo` (DWARF v4)
- `.debug_loclists.dwo` (DWARF v5)
- `.debug_rnglists.dwo` (DWARF v5)
- `.debug_macro.dwo`
- `.debug_str.dwo`
- `.debug_str_offsets.dwo`
- `.debug_cu_index` and `.debug_tu_index` (v2 for DWARF v4; v5 for DWARF v5)

## EXIT STATUS

{program}`llvm-dwp` exits with a non-zero exit code if an error occurs (such as
missing or unreadable inputs, invalid options, missing {option}`-o`,
incompatible DWARF versions, duplicate compilation unit DWO IDs, decompression
failures, or unhandled 4 GiB index overflows). Otherwise, it exits with code 0,
including when no `.dwo` or `.dwp` inputs are found.

## BUGS

To report bugs, please visit \<<https://github.com/llvm/llvm-project/labels/tools:llvm-dwp>>.

## SEE ALSO

{manpage}`dsymutil(1)`, {manpage}`llvm-dwarfdump(1)`, {manpage}`llvm-dwarfutil(1)`
