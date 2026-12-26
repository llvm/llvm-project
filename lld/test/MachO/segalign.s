# REQUIRES: aarch64
## -segalign sets the alignment of every segment: the vm address, the vm size,
## the file offset and the file size of each segment are multiples of it.

# RUN: llvm-mc -filetype=obj -triple=arm64-apple-darwin %s -o %t.o

## Without the option, segments are aligned to the 16K page of arm64.
# RUN: %no-lsystem-lld -arch arm64 -dylib -o %t-page.dylib %t.o
# RUN: llvm-readobj --macho-segment %t-page.dylib | FileCheck %s --check-prefix=PAGE

# PAGE:      Name: __TEXT
# PAGE-NEXT: Size:
# PAGE-NEXT: vmaddr: 0x0
# PAGE-NEXT: vmsize: 0x4000
# PAGE-NEXT: fileoff: 0
# PAGE-NEXT: filesize: 16384
# PAGE:      Name: __DATA
# PAGE-NEXT: Size:
# PAGE-NEXT: vmaddr: 0x4000
# PAGE-NEXT: vmsize: 0x4000
# PAGE-NEXT: fileoff: 16384
# PAGE-NEXT: filesize: 16384
# PAGE:      Name: __LINKEDIT
# PAGE-NEXT: Size:
# PAGE-NEXT: vmaddr: 0x8000

## With -segalign 0x10000, every segment starts and ends on a 64K boundary.
# RUN: %no-lsystem-lld -arch arm64 -dylib -segalign 0x10000 -o %t-64k.dylib %t.o
# RUN: llvm-readobj --macho-segment %t-64k.dylib | FileCheck %s --check-prefix=ALIGN64K

# ALIGN64K:      Name: __TEXT
# ALIGN64K-NEXT: Size:
# ALIGN64K-NEXT: vmaddr: 0x0
# ALIGN64K-NEXT: vmsize: 0x10000
# ALIGN64K-NEXT: fileoff: 0
# ALIGN64K-NEXT: filesize: 65536
# ALIGN64K:      Name: __DATA
# ALIGN64K-NEXT: Size:
# ALIGN64K-NEXT: vmaddr: 0x10000
# ALIGN64K-NEXT: vmsize: 0x10000
# ALIGN64K-NEXT: fileoff: 65536
# ALIGN64K-NEXT: filesize: 65536
# ALIGN64K:      Name: __LINKEDIT
# ALIGN64K-NEXT: Size:
# ALIGN64K-NEXT: vmaddr: 0x20000
# ALIGN64K-NEXT: vmsize:
# ALIGN64K-NEXT: fileoff: 131072

## segment$start/segment$end and section$start/section$end symbols follow the
## aligned layout: a segment ends on the alignment boundary, a section ends
## after its contents.
# RUN: llvm-objdump --no-print-imm-hex --macho -d --no-symbolic-operands \
# RUN:   --no-show-raw-insn %t-64k.dylib | FileCheck %s --check-prefix=SYMS64K
# RUN: llvm-objdump --no-print-imm-hex --macho -d --no-symbolic-operands \
# RUN:   --no-show-raw-insn %t-page.dylib | FileCheck %s --check-prefix=SYMSPAGE

## segment$end$__TEXT
# SYMS64K:      adrp x0, 16 ; 0x10000
# SYMS64K-NEXT: add x0, x0, #0
## segment$start$__DATA
# SYMS64K-NEXT: adrp x1, 16 ; 0x10000
# SYMS64K-NEXT: add x1, x1, #0
## segment$end$__DATA
# SYMS64K-NEXT: adrp x2, 32 ; 0x20000
# SYMS64K-NEXT: add x2, x2, #0
## section$start$__DATA$__data
# SYMS64K-NEXT: adrp x3, 16 ; 0x10000
# SYMS64K-NEXT: add x3, x3, #0
## section$end$__DATA$__data
# SYMS64K-NEXT: adrp x4, 16 ; 0x10000
# SYMS64K-NEXT: add x4, x4, #8

# SYMSPAGE:      adrp x0, 4 ; 0x4000
# SYMSPAGE-NEXT: add x0, x0, #0
# SYMSPAGE-NEXT: adrp x1, 4 ; 0x4000
# SYMSPAGE-NEXT: add x1, x1, #0
# SYMSPAGE-NEXT: adrp x2, 8 ; 0x8000
# SYMSPAGE-NEXT: add x2, x2, #0
# SYMSPAGE-NEXT: adrp x3, 4 ; 0x4000
# SYMSPAGE-NEXT: add x3, x3, #0
# SYMSPAGE-NEXT: adrp x4, 4 ; 0x4000
# SYMSPAGE-NEXT: add x4, x4, #8

## The page size itself gives the page layout.
# RUN: %no-lsystem-lld -arch arm64 -dylib -segalign 0x4000 -o %t-same.dylib %t.o
# RUN: llvm-readobj --macho-segment %t-same.dylib | FileCheck %s --check-prefix=PAGE

## A value that is not a power of 2, or is below the page size, is an error.
## (ld64 warns about a value that is not a power of 2 and rounds it down.)
# RUN: not %no-lsystem-lld -arch arm64 -dylib -segalign 0x4001 -o /dev/null %t.o 2>&1 | FileCheck %s --check-prefix=BAD -DV=0x4001
# RUN: not %no-lsystem-lld -arch arm64 -dylib -segalign 0x18000 -o /dev/null %t.o 2>&1 | FileCheck %s --check-prefix=BAD -DV=0x18000
# RUN: not %no-lsystem-lld -arch arm64 -dylib -segalign 0x1000 -o /dev/null %t.o 2>&1 | FileCheck %s --check-prefix=BAD -DV=0x1000
# RUN: not %no-lsystem-lld -arch arm64 -dylib -segalign 0 -o /dev/null %t.o 2>&1 | FileCheck %s --check-prefix=BAD -DV=0

# BAD: error: -segalign: [[V]] is not a power of 2 of at least the page size

## With chained fixups, the fixup chains keep the 16K page of arm64 inside the
## 64K segments: segment offsets stay multiples of the page, and the 16-bit
## page_size field cannot describe 0x10000. (ld64 refuses -segalign values above
## 16K when it emits chained fixups.)
# RUN: %no-lsystem-lld -arch arm64 -dylib -fixup_chains -segalign 0x10000 -o %t-64k-chained.dylib %t.o
# RUN: llvm-objdump --macho --chained-fixups %t-64k-chained.dylib | FileCheck %s --check-prefix=CHAINED

# CHAINED:      chained starts in segment {{[0-9]+}} (__DATA)
# CHAINED-NEXT:   size =
# CHAINED-NEXT:   page_size = 0x4000
# CHAINED-NEXT:   pointer_format =
# CHAINED-NEXT:   segment_offset = 0x10000

## -pagezero_size is rounded down to the segment alignment.
# RUN: %no-fatal-warnings-lld -arch arm64 -segalign 0x10000 -pagezero_size 0x14000 -o %t-pz %t.o 2>&1 | FileCheck %s --check-prefix=PZWARN
# RUN: llvm-readobj --macho-segment %t-pz | FileCheck %s --check-prefix=PZ

# PZWARN: warning: __PAGEZERO size is not page aligned, rounding down to 0x10000
# PZ:      Name: __PAGEZERO
# PZ-NEXT: Size:
# PZ-NEXT: vmaddr: 0x0
# PZ-NEXT: vmsize: 0x10000
# PZ:      Name: __TEXT
# PZ-NEXT: Size:
# PZ-NEXT: vmaddr: 0x10000

.text
.globl _main
_main:
  adrp x0, segment$end$__TEXT@PAGE
  add  x0, x0, segment$end$__TEXT@PAGEOFF
  adrp x1, segment$start$__DATA@PAGE
  add  x1, x1, segment$start$__DATA@PAGEOFF
  adrp x2, segment$end$__DATA@PAGE
  add  x2, x2, segment$end$__DATA@PAGEOFF
  adrp x3, section$start$__DATA$__data@PAGE
  add  x3, x3, section$start$__DATA$__data@PAGEOFF
  adrp x4, section$end$__DATA$__data@PAGE
  add  x4, x4, section$end$__DATA$__data@PAGEOFF
  ret

.data
.globl _d
_d:
  .quad 0

.section __DATA,__ptrs
_p:
  .quad _d
