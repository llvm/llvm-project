<!-- If you want to modify sections/contents permanently, you should modify both
ReleaseNotes.md and ReleaseNotesTemplate.txt. -->

(lld-release-release-notes)=

# lld {{ release | default("") }} Release Notes

```{contents}
:local: true
```

::::{only} PreRelease

:::{warning}
These are in-progress notes for the upcoming LLVM {{ release | default("") }} release.
Release notes for previous releases can be found on
[the Download Page](https://releases.llvm.org/download.html).
:::
::::

## Introduction

This document contains the release notes for the lld linker, release {{ release | default("") }}.
Here we describe the status of lld, including major improvements
from the previous release. All lld releases may be downloaded
from the [LLVM releases web site](https://llvm.org/releases/).

## Non-comprehensive list of changes in this release

### ELF Improvements

* Added `--pass-plugin-arg=<plugin>,<arg>`, which passes `<arg>` to the pass plugin named `<plugin>`.
* `--mmap-output-file` and `--no-mmap-output-file` were swapped in LLVM 21 and 22.
  They now mean what they say again; the default behavior is unchanged.
* ELF linker scripts now support `EXCLUDE_FILE` before a filename pattern.
  `EXCLUDE_FILE(foo.o) *(.text .rodata)` excludes both sections from `foo.o`.
  Inside the list, `EXCLUDE_FILE` now applies only to the next pattern, so
  `*(EXCLUDE_FILE(foo.o) .text .rodata)` still matches `.rodata` from `foo.o`.
* With `--gc-sections`, `KEEP` now honors `EXCLUDE_FILE` whether it appears
  before the filename pattern or inside the section list. Sections excluded
  from a `KEEP` rule remain eligible for garbage collection.

### Breaking changes

* On x86-64, large sections are now placed after `.bss` in the order `.ltext`, `.lrodata`, `.ldata`, `.lbss`, so that they do not sit between small sections or between small sections and the ELF header.
  `-z lrodata-after-bss` is the default and selects this order: compared with its previous behavior, `.ltext` moves after `.bss` and `.lbss` moves after `.ldata`.
  `-z nolrodata-after-bss` restores the previous default layout.

### COFF Improvements

* Non-standard section names prefixed with `.llvm.` or `llvm_` are no longer
  truncated to the 8-character COFF limit. These sections hold LLVM-specific
  metadata (such as GPU bitcode and offloading information) that are read from
  disk by LLVM tools and libraries using the COFF reader, not from the runtime
  image. Preserving their full names in the string table allows these tools to 
  reliably locate and access them.
* `lld-link` now emits the PDB FIXUP stream when linking with
  `/debug /debugtype:cv,fixup` or `/debug /profile`. The stream is present even
  when there are no fixup records, and can be inspected with
  `llvm-pdbutil dump --fixups`.
  The stream includes linker-generated import, delay-import, and export
  tables on both 32-bit and 64-bit targets, 64-bit delay-load thunks and
  dispatchers, and x64 delay-dispatcher unwind table references.
* `lld-link` does not tail merge a string literal section if the
  address-significance table of its object file contains a symbol from that
  section. String tail merging is on by default if ICF is on, and
  `/opt:lldtailmerge` also enables it.
  As a result, `lld-link` does not tail merge string literals with
  AddressSanitizer instrumentation, if the object file has an
  address-significance table. The clang driver makes this table by default
  (`-faddrsig`). Without this rule, string tail merging can cause incorrect
  `global-buffer-overflow` reports and incorrect `odr-violation` reports
  ([#62078](https://github.com/llvm/llvm-project/issues/62078)).
  `lld-link` continues to tail merge the string literals of object files
  without a table.

### MinGW Improvements

### MachO Improvements

* Added `--icf=relaxed_thunks` on arm64, which allows direct calls to bypass
  thunks and branch directly to the function body. This mode may affect debugger
  and tooling assumptions about function entry addresses.
* `-segalign <boundary>` is now implemented: it aligns the address, size and
  file offset of every segment to `<boundary>`, a power of 2 of at least the
  page size. Previously the option was accepted but ignored with a warning.
* `-objc_category_merging` now implies `--check-category-conflicts`, reporting
  conflicting Objective-C category and class methods.
* Added `--pass-plugin-arg=<plugin>,<arg>`, as in ELF.
* `__objc_stubs` entries are now ordered by the priority of the sections that
  call them, so that stubs reached from prioritized code are laid out together.
  This applies whenever section priorities exist, such as with `-order_file`.
* Added support for Objective-C class-message stubs
  (`_objc_msgSendClass$<selector>$_OBJC_CLASS_$_<class>`), which load the
  class object, selector, and `objc_msgSend` target. Supported on arm64; other
  architectures report an error.

* Added `--warn-missing-subsections-via-symbols` and
  `--no-warn-missing-subsections-via-symbols` to lld to warn when input object
  files lack the `MH_SUBSECTIONS_VIA_SYMBOLS` flag, which prevents
  dead-stripping and subsection splitting.

### WebAssembly Improvements

* Added support for resolving and merging common data symbols (allocating them
  into .bss.common in executable/shared module links, or merging them with max
  size/alignment in relocatable -r links). See
  https://github.com/WebAssembly/tool-conventions/pull/267

#### Fixes
