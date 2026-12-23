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
* SPARC: calls using `R_SPARC_WDISP30` now go through the PLT like
  `R_SPARC_WPLT30`, so non-PIC calls to functions in shared objects and
  `-shared` links work. `-z rel` and `--check-dynamic-relocations` no longer
  fail on SPARC dynamic relocations with an implicit addend.
  `R_SPARC_TLS_DTPOFF32` and `R_SPARC_TLS_DTPOFF64` are now supported in
  debug sections, where they give the location of thread-local variables.
  `R_SPARC_5`, `R_SPARC_6`, `R_SPARC_7`, `R_SPARC_10`, `R_SPARC_11`,
  `R_SPARC_22`, `R_SPARC_H34`, `R_SPARC_PC_HH22`, `R_SPARC_PC_HM10`,
  `R_SPARC_PC_LM22`, `R_SPARC_WDISP10` and `R_SPARC_OLO10` are now
  supported. `R_SPARC_32` and `R_SPARC_UA32` now accept values in
  [-2^31, 2^32).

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
