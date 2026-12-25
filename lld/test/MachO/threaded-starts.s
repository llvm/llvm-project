# REQUIRES: aarch64, llvm-64-bits
## -threaded_starts_section emits a __TEXT,__thread_starts section listing the
## chains of arm64e "threaded rebase" fixups, re-encoding the pointers in
## place -- the format XNU's rebase_threaded_starts() walks at boot for a
## static kernel.

# RUN: rm -rf %t; split-file %s %t
# RUN: llvm-mc -filetype=obj -triple=arm64e-apple-macos -o %t/test.o %t/test.s

## The kernel battery's combination: -static -no_fixup_chains
## -threaded_starts_section (arm64e links default to chained fixups;
## -threaded_starts_section takes precedence over that default for static
## output).
# RUN: %no-lsystem-lld -arch arm64e -platform_version macos 13.0 13.0 -static \
# RUN:     -no_fixup_chains -threaded_starts_section %t/test.o -o %t/kernel
# RUN: llvm-objdump --macho --section-headers --full-contents %t/kernel \
# RUN:     | FileCheck %s

## The three pointers sit in one section, 8 bytes apart, so they form a single
## chain: one chain-start offset is listed and the remaining slots stay
## 0xffffffff, which terminates the walk.
# CHECK:      __thread_starts
# CHECK:      Contents of section __TEXT,__thread_starts:
# CHECK-NEXT: [[#%x,TS:]] 00000000 {{[0-9a-f]+}} ffffffff ffffffff ffffffff

## The first word is an authenticated pointer (key ia, no diversity): its
## entry is a 32-bit offset from the mach header with the auth bit set
## (0x1 << 63). The second word is a plain pointer: it keeps its low 43 bits
## and links to the next fixup via the 11-bit delta (8 bytes = 0x1 << 51).
## The third is authenticated with key ib, diversity 0x1234 and address
## diversity.
# CHECK:      Contents of section __DATA,__data:
# CHECK-NEXT: [[#%x,DATA:]] {{[0-9a-f]+}} 00000080 {{[0-9a-f]+}} 00001000 {{[0-9a-f]+}} 00003792

#--- test.s
.globl _main
.p2align 2
_main:
  ret
_local:
  ret

.data
.p2align 3
  .quad _local@AUTH(ia,0)
  .quad _local
  .quad (_local + 8)@AUTH(ib,0x1234,addr)
