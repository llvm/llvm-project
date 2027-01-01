# REQUIRES: sparc
## The .gnu.attributes sections of SPARC objects are merged into one, with
## the union of Tag_GNU_Sparc_HWCAPS (4) and Tag_GNU_Sparc_HWCAPS2 (8), as GNU
## ld does. Concatenating them would make an invalid section.

# RUN: rm -rf %t && split-file %s %t && cd %t
# RUN: llvm-mc -filetype=obj -triple=sparcv9 a.s -o a.o
# RUN: llvm-mc -filetype=obj -triple=sparcv9 b.s -o b.o
# RUN: llvm-mc -filetype=obj -triple=sparcv9 none.s -o none.o
# RUN: llvm-mc -filetype=obj -triple=sparcv9 bad.s -o bad.o

# RUN: ld.lld a.o b.o none.o -o out
# RUN: llvm-readelf -S -x .gnu.attributes out | FileCheck %s
# RUN: ld.lld -r a.o b.o none.o -o out.o
# RUN: llvm-readelf -S -x .gnu.attributes out.o | FileCheck %s

## 'A', section-length 18, "gnu", Tag_File, size 10,
## Tag_GNU_Sparc_HWCAPS 0x60 (0x20 | 0x40), Tag_GNU_Sparc_HWCAPS2 0x100.
# CHECK:      .gnu.attributes ATTRIBUTES 0000000000000000 {{.*}} 000013 00 0 0 1
# CHECK:      Hex dump of section '.gnu.attributes':
# CHECK-NEXT: 0x00000000 41000000 12676e75 00010000 000a0460 A....gnu.......`
# CHECK-NEXT: 0x00000010 088002 ...

## Without any capability, no section is created.
# RUN: ld.lld none.o -o none
# RUN: llvm-readelf -S none | FileCheck %s --check-prefix=NONE
# NONE-NOT: .gnu.attributes

# RUN: ld.lld a.o bad.o none.o -o out2 2>&1 | FileCheck %s --check-prefix=WARN
# RUN: llvm-readelf -x .gnu.attributes out2 | FileCheck %s --check-prefix=A
# WARN: warning: bad.o:(.gnu.attributes): invalid tag 0x6 at offset 0xe
# A:    0x00000000 41000000 0f676e75 00010000 00070420 A....gnu.......

#--- a.s
.section .gnu.attributes,"",@0x6ffffff5
.byte 0x41
.word 15
.asciz "gnu"
.byte 1
.word 7
.byte 4, 0x20

#--- b.s
.section .gnu.attributes,"",@0x6ffffff5
.byte 0x41
.word 18
.asciz "gnu"
.byte 1
.word 10
.byte 4, 0x40
.byte 8, 0x80, 0x02

#--- none.s
.globl _start
_start:
  retl
  nop

#--- bad.s
.section .gnu.attributes,"",@0x6ffffff5
.byte 0x41
.word 15
.asciz "gnu"
.byte 1
.word 7
.byte 6, 0x1
