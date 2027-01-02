# REQUIRES: x86
## Check that dynamic relocation offsets in .eh_frame are mapped only once.
## Two files are needed because the first record lands at output offset 0,
## where a second mapping is a no-op.

# RUN: rm -rf %t && split-file %s %t && cd %t
# RUN: llvm-mc -filetype=obj -triple=x86_64 a.s -o a.o
# RUN: llvm-mc -filetype=obj -triple=x86_64 b.s -o b.o

## Diagnostics refer to offsets in the input .eh_frame section.
# RUN: not ld.lld a.o b.o 2>&1 | FileCheck %s --check-prefix=ERR
# RUN: not ld.lld -shared a.o b.o 2>&1 | FileCheck %s --check-prefix=PIC

# ERR:      error: undefined symbol: ext2
# ERR-NEXT: >>> referenced by b.o:(.eh_frame+0x46)

# PIC: error: relocation R_X86_64_64 cannot be used against symbol 'ext2'
# PIC: >>> referenced by b.o:(.eh_frame+0x46)

## lld only emits dynamic relocations into a writable .eh_frame.
# RUN: llvm-objcopy --set-section-flags .eh_frame=alloc,data a.o
# RUN: llvm-objcopy --set-section-flags .eh_frame=alloc,data b.o

# RUN: ld.lld -shared --apply-dynamic-relocs --check-dynamic-relocations a.o b.o -o rela
# RUN: llvm-readelf -S -r rela | FileCheck %s --implicit-check-not=R_X86_64

# CHECK:      .eh_frame         PROGBITS        {{0*}}[[#%x,EH:]]
# CHECK:      {{0*}}[[#%x,EH+0x12]] {{.*}} R_X86_64_RELATIVE
# CHECK-NEXT: {{0*}}[[#%x,EH+0x52]] {{.*}} R_X86_64_RELATIVE
# CHECK-NEXT: {{0*}}[[#%x,EH+0x32]] {{.*}} R_X86_64_64 {{.*}} ext1 + 10
# CHECK-NEXT: {{0*}}[[#%x,EH+0x72]] {{.*}} R_X86_64_64 {{.*}} ext2 + 20

## .relr.dyn stores the offsets separately from .rela.dyn.
# RUN: ld.lld -shared -z pack-relative-relocs a.o b.o -o relr
# RUN: llvm-readelf -S -r relr | FileCheck %s --check-prefix=RELR --implicit-check-not=R_X86_64

# RELR:      .eh_frame         PROGBITS        {{0*}}[[#%x,EH:]]
# RELR:      {{0*}}[[#%x,EH+0x32]] {{.*}} R_X86_64_64 {{.*}} ext1 + 10
# RELR-NEXT: {{0*}}[[#%x,EH+0x72]] {{.*}} R_X86_64_64 {{.*}} ext2 + 20
# RELR:      0000: {{.*}} {{0*}}[[#%x,EH+0x12]]
# RELR-NEXT: 0001: {{.*}} {{0*}}[[#%x,EH+0x52]]

## A 17-byte CIE moves the relative relocation in a.o from 0x12 to 0x23,
## which RELR cannot encode.
# RUN: llvm-mc -filetype=obj -triple=x86_64 odd.s -o odd.o
# RUN: ld.lld -shared -z pack-relative-relocs odd.o a.o -o odd
# RUN: llvm-readelf -S -r odd | FileCheck %s --check-prefix=ODD

# ODD: .eh_frame PROGBITS {{0*}}[[#%x,EH:]]
# ODD: {{0*}}[[#%x,EH+0x23]] {{.*}} R_X86_64_RELATIVE

## Keep both external personality relocations even when the linker does
## not write their addends to .eh_frame.
# RUN: ld.lld -shared --branch-to-branch --emit-relocs a.o b.o -o emit
# RUN: llvm-readelf -S -r emit | FileCheck %s --check-prefix=EMIT

# EMIT: .eh_frame PROGBITS {{0*}}[[#%x,EH:]]
# EMIT: Relocation section '.rela.eh_frame'
# EMIT: {{0*}}[[#%x,EH+0x32]] {{.*}} R_X86_64_64 {{.*}} ext1 + 10
# EMIT: {{0*}}[[#%x,EH+0x72]] {{.*}} R_X86_64_64 {{.*}} ext2 + 20

#--- a.s
.set pers1, ext1+0x10
.text
.globl f1
f1:
  .cfi_startproc
  .cfi_personality 0, pers1
  ret
  .cfi_endproc

## Test a relative relocation.
.globl hidden1
.hidden hidden1
hidden1:
  .cfi_startproc
  .cfi_personality 0, hidden1
  ret
  .cfi_endproc

#--- b.s
.set pers2, ext2+0x20
.text
.globl f2
f2:
  .cfi_startproc
  .cfi_personality 0, pers2
  ret
  .cfi_endproc

.globl hidden2
.hidden hidden2
hidden2:
  .cfi_startproc
  .cfi_personality 0, hidden2
  ret
  .cfi_endproc

#--- odd.s
.section .eh_frame,"a",@unwind
.long 13, 0
.byte 1, 0, 1, 0x78, 16, 0, 0, 0, 0
