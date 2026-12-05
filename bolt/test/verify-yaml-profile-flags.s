## Check that BOLT rewrites lbr as brstack and merge-fdata merges both spellings.
## Use a placeholder hash so the profiles work on both architectures.

# REQUIRES: target-x86_64 || target-aarch64

# RUN: split-file %s %t
# RUN: %clang %cflags -c %t/main.s -o %t/main.o
# RUN: ld.lld -q %t/main.o -o %t/exe
# RUN: llvm-bolt %t/exe -o %t/out -data %t/old.yaml -w %t/out.yaml --profile-ignore-hash

# RUN: FileCheck %s < %t/out.yaml
# RUN: merge-fdata %t/old.yaml %t/new.yaml | FileCheck %s --check-prefix=MERGE

## LEGACY-HEADER-TO-REMOVE
## Use the experimental option `--legacy-profile-headers` to force the old
## profile flag `lbr` to be rewritten for backwards compatability. This
## should be removed when the `lbr` profile flag is deprecated.
# RUN: llvm-bolt %t/exe -o %t/legacy.out -data %t/new.yaml \
# RUN:   -w %t/legacy.yaml --profile-ignore-hash --legacy-profile-headers
# RUN: FileCheck %s --check-prefix=LEG-WRITE < %t/legacy.yaml
# RUN: merge-fdata --legacy-profile-headers %t/old.yaml %t/new.yaml \
# RUN:   | FileCheck %s --check-prefix=LEG-MERGE

# CHECK: profile-flags: {{\[ *brstack *\]$}}
# CHECK: name: _start
# CHECK: exec: 2{{$}}

# MERGE: profile-flags: {{\[ *brstack *\]$}}
# MERGE: name: _start
# MERGE: exec: 5{{$}}

## LEGACY-HEADER-TO-REMOVE
## Check that the legacy `lbr` profile flags are correct rewritten, when
## forced using the `--legacy-profile-headers` option. This is to be removed
## when the LBR terminology is to be removed.
# LEG-WRITE: profile-flags: {{\[ *lbr *\]$}}
# LEG-WRITE: name: _start
# LEG-WRITE: exec: 3{{$}}

## LEGACY-HEADER-TO-REMOVE
# LEG-MERGE: profile-flags: {{\[ *lbr *\]$}}
# LEG-MERGE: name: _start
# LEG-MERGE: exec: 5{{$}}


//--- main.s
  .text
  .globl _start
  .type _start,@function
  .reloc 0, BFD_RELOC_NONE      // AArch64 requires relocations
_start:
  ret
  .size _start, .-_start

//--- old.yaml
---
header:
  profile-version: 1
  binary-name: exe
  profile-flags: [lbr]
functions:
  - { name: _start, fid: 1, hash: 0x0, exec: 2, nblocks: 1 }

//--- new.yaml
---
header:
  profile-version: 1
  binary-name: exe
  profile-flags: [brstack]
functions:
  - { name: _start, fid: 1, hash: 0x0, exec: 3, nblocks: 1 }
