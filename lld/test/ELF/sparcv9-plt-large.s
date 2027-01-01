# REQUIRES: sparc
## A PLT entry branches to .PLT1 with a ba,a that reaches 1 MiB, so only .PLT0
## to .PLT32767 can have that form. As in GNU ld, the entries from .PLT32768 on
## are grouped into blocks of 160: the code of each entry, followed by a pointer
## for each entry. The R_SPARC_JMP_SLOT relocation applies to the pointer, and
## its addend is minus the address of the call in the entry.

## b.so defines f0 to f32926, so a has 32764 entries of the first form after
## the 4 reserved ones, then a full block of 160 and a block of 3.
# RUN: rm -rf %t && split-file %s %t && cd %t
# RUN: llvm-mc -filetype=obj -triple=sparcv9 b.s -o b.o
# RUN: ld.lld -shared b.o -soname=b.so -o b.so
# RUN: llvm-mc -filetype=obj -triple=sparcv9 -position-independent a.s -o a.o
# RUN: ld.lld a.o b.so -o a
# RUN: llvm-readelf -S -r a | FileCheck %s
# RUN: llvm-objdump -d --no-print-imm-hex --start-address=0x437de0 \
# RUN:   --stop-address=0x437df0 a | FileCheck --check-prefix=CALL %s
# RUN: llvm-objdump -d --no-print-imm-hex --start-address=0x6382e0 \
# RUN:   --stop-address=0x638318 a | FileCheck --check-prefix=FIRST %s
# RUN: llvm-objdump -d --no-print-imm-hex --start-address=0x6391e8 \
# RUN:   --stop-address=0x639208 a | FileCheck --check-prefix=FULL %s
# RUN: llvm-objdump -d --no-print-imm-hex --start-address=0x6396f8 \
# RUN:   --stop-address=0x639760 a | FileCheck --check-prefix=LAST %s
# RUN: ld.lld --apply-dynamic-relocs --check-dynamic-relocations a.o b.so \
# RUN:   -o /dev/null
# RUN: llvm-mc -filetype=obj -triple=sparcv9 c.s -o c.o
# RUN: ld.lld a.o c.o b.so -o c
# RUN: llvm-readelf -r c | FileCheck --check-prefix=CANON %s

## The size is the same as with 32 bytes per entry: 128 + 32927 * 32.
# CHECK: .rela.plt RELA {{.*}} 0c0ee8 18 AI 1 7 8
# CHECK: .plt PROGBITS 0000000000538300 {{.*}} 101460 00 WAX

# CHECK:      Relocation section '.rela.plt' {{.*}} contains 32927 entries:
# CHECK:      00000000006382e0 {{.*}} R_SPARC_JMP_SLOT {{.*}} f32763 + 0
# CHECK-NEXT: 0000000000639200 {{.*}} R_SPARC_JMP_SLOT {{.*}} f32764 - 638304
# CHECK:      00000000006396f8 {{.*}} R_SPARC_JMP_SLOT {{.*}} f32923 - 6391ec
# CHECK-NEXT: 0000000000639748 {{.*}} R_SPARC_JMP_SLOT {{.*}} f32924 - 639704
# CHECK-NEXT: 0000000000639750 {{.*}} R_SPARC_JMP_SLOT {{.*}} f32925 - 63971c
# CHECK-NEXT: 0000000000639758 {{.*}} R_SPARC_JMP_SLOT {{.*}} f32926 - 639734

## Calls go to the code of the entry.
# CALL:      call 0x6382e0
# CALL-NEXT: nop
# CALL-NEXT: call 0x638300
# CALL-NEXT: nop

## .PLT32767 is the last entry of the first form. The pointer of .PLT32768 is
## the first of its block, after the code of all 160 entries.
# FIRST:      6382e0: 03 0f ff e0 sethi 1048544, %g1
# FIRST-NEXT:         30 6c 00 0f ba,a %xcc, 0x538320
# FIRST:      638300: 8a 10 00 0f mov %o7, %g5
# FIRST-NEXT:         40 00 00 02 call 0x63830c
# FIRST-NEXT:         01 00 00 00 nop
# FIRST-NEXT:         c2 5b ee fc ldx [%o7+3836], %g1
# FIRST-NEXT:         83 c3 c0 01 jmpl %o7+%g1, %g1
# FIRST-NEXT:         9e 10 00 05 mov %g5, %o7

## The last entry of the full block, then the pointer of .PLT32768. Until the
## dynamic linker binds the entry, the pointer leads to .PLT0: -0x100004.
# FULL:      6391e8: 8a 10 00 0f mov %o7, %g5
# FULL:      6391f4: c2 5b e5 0c ldx [%o7+1292], %g1
# FULL:      639200: ff ff ff ff
# FULL-NEXT:         ff ef ff fc

## The block of 3 has its pointers after the code of its 3 entries.
# LAST:      6396f8: ff ff ff ff
# LAST-NEXT:         ff ef f1 14
# LAST:      639700: 8a 10 00 0f mov %o7, %g5
# LAST:      63970c: c2 5b e0 44 ldx [%o7+68], %g1
# LAST:      639730: 8a 10 00 0f mov %o7, %g5
# LAST:      63973c: c2 5b e0 24 ldx [%o7+36], %g1
# LAST:      639748: ff ff ff ff
# LAST-NEXT:         ff ef eb fc
# LAST-NEXT:         ff ff ff ff
# LAST-NEXT:         ff ef eb e4
# LAST-NEXT:         ff ff ff ff
# LAST-NEXT:         ff ef eb cc

## The address of f32926 is taken in non-PIC code, so f32926 is defined at the
## code of its entry.
# CANON: R_SPARC_JMP_SLOT 0000000000639740 f32926 - 639744

#--- a.s
.macro call_f
  call f\@
  nop
.endm

.globl _start
_start:
.rept 32927
  call_f
.endr

#--- b.s
.macro def_f
.globl f\@
.type f\@,@function
f\@:
.endm

.rept 32927
  def_f
.endr
  retl
  nop

#--- c.s
.section .rodata,"a"
.xword f32926
