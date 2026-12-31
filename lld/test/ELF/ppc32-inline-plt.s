# REQUIRES: ppc
## GCC generates inline PLT calls with -fno-plt and -mlongcall.

# RUN: rm -rf %t && split-file %s %t && cd %t
# RUN: llvm-mc -filetype=obj -triple=powerpc nopic.s -o nopic.o
# RUN: llvm-mc -filetype=obj -triple=powerpc pic.s -o pic.o
# RUN: llvm-mc -filetype=obj -triple=powerpc got2.s -o got2.o
# RUN: llvm-mc -filetype=obj -triple=powerpc foo.s -o foo.o
# RUN: llvm-mc -filetype=obj -triple=powerpc ifunc.s -o ifunc.o
# RUN: ld.lld -shared -soname=foo.so foo.o -o foo.so

## Load the address of foo from .plt. Position-dependent output does not use r30
## of PIC code.
# RUN: ld.lld nopic.o foo.so -o nopic
# RUN: llvm-readobj -r nopic | FileCheck %s --check-prefix=NOPIC-REL
# RUN: llvm-objdump -d --no-show-raw-insn nopic | FileCheck %s --check-prefixes=NOPIC,NOPIC1
# RUN: ld.lld got2.o pic.o foo.so -o nopic2
# RUN: llvm-readobj -r nopic2 | FileCheck %s --check-prefix=NOPIC2-REL
# RUN: llvm-objdump -d --no-show-raw-insn nopic2 | FileCheck %s --check-prefixes=NOPIC,NOPIC2

# NOPIC-REL:  0x1003027C R_PPC_JMP_SLOT foo 0x0
# NOPIC2-REL: 0x10030290 R_PPC_JMP_SLOT foo 0x0

# NOPIC:       <_start>:
# NOPIC-NEXT:    lis 11, 4099
# NOPIC1-NEXT:   lwz 11, 636(11)
# NOPIC2-NEXT:   lwz 11, 656(11)
# NOPIC-NEXT:    mtctr 11
# NOPIC-NEXT:    bctrl
# NOPIC-NEXT:    lis 11, 4099
# NOPIC1-NEXT:   lwz 11, 636(11)
# NOPIC2-NEXT:   lwz 11, 656(11)
# NOPIC-NEXT:    mtctr 11
# NOPIC-NEXT:    bctr

# RUN: ld.lld -shared got2.o pic.o -o pic.so
# RUN: llvm-readobj -r pic.so | FileCheck %s --check-prefix=PIC-REL
# RUN: llvm-readelf -S pic.so | FileCheck %s --check-prefix=PIC-SEC
# RUN: llvm-objdump -d --no-show-raw-insn pic.so | FileCheck %s --check-prefix=PIC
# RUN: ld.lld -pie got2.o pic.o foo.so -o pie
# RUN: llvm-objdump -d --no-show-raw-insn pie | FileCheck %s --check-prefix=PIC

## -r adds the offset of .got2 to the addend.
# RUN: ld.lld -r got2.o pic.o -o r.o
# RUN: ld.lld -shared r.o -o r.so
# RUN: llvm-objdump -d --no-show-raw-insn r.so | FileCheck %s --check-prefix=PIC

# PIC-REL: 0x3029C R_PPC_JMP_SLOT foo 0x0
# PIC-SEC: .got  PROGBITS 0002027c
# PIC-SEC: .got2 PROGBITS 00030288 000288 000014

## .got2 of pic.o is at 0x30298. 0x3029c - (0x30298+0x8000) = -32764
# PIC:      <_start>:
# PIC-NEXT:   addis 11, 30, 0
# PIC-NEXT:   lwz 11, -32764(11)
# PIC-NEXT:   mtctr 11
# PIC-NEXT:   bctrl
## 0x3029c - 0x2027c = 65536*1+32
# PIC-NEXT:   addis 11, 30, 1
# PIC-NEXT:   lwz 11, 32(11)
# PIC-NEXT:   mtctr 11
# PIC-NEXT:   bctr

## If foo is non-preemptible, relax to a direct call.
# RUN: ld.lld nopic.o foo.o -o direct
# RUN: llvm-objdump -d --no-show-raw-insn direct | FileCheck %s --check-prefix=DIRECT
# RUN: ld.lld -shared -Bsymbolic pic.o foo.o -o direct.so
# RUN: llvm-objdump -d --no-show-raw-insn direct.so | FileCheck %s --check-prefix=DIRECT
# RUN: ld.lld -shared -Bsymbolic r.o foo.o -o direct-r.so
# RUN: llvm-objdump -d --no-show-raw-insn direct-r.so | FileCheck %s --check-prefix=DIRECT

# DIRECT:      <_start>:
# DIRECT-NEXT:   nop
# DIRECT-NEXT:   nop
# DIRECT-NEXT:   nop
# DIRECT-NEXT:   bl {{.*}} <foo>
# DIRECT-NEXT:   nop
# DIRECT-NEXT:   nop
# DIRECT-NEXT:   nop
# DIRECT-NEXT:   b {{.*}} <foo>

## The direct call may need a thunk.
# RUN: ld.lld -T far.lds nopic.o foo.o -o far
# RUN: llvm-objdump -d --no-show-raw-insn far | FileCheck %s --check-prefix=FAR

# FAR:      <_start>:
# FAR:        bl {{.*}} <__LongThunk_foo>
# FAR:        b {{.*}} <__LongThunk_foo>
# FAR:      <__LongThunk_foo>:
# FAR-NEXT:   lis 12, 768
# FAR-NEXT:   addi 12, 12, 0
# FAR-NEXT:   mtctr 12
# FAR-NEXT:   bctr

## A non-preemptible ifunc needs its .got.plt entry.
# RUN: ld.lld nopic.o ifunc.o -o ifunc
# RUN: llvm-readobj -r ifunc | FileCheck %s --check-prefix=IFUNC-REL
# RUN: llvm-objdump -d --no-show-raw-insn ifunc | FileCheck %s --check-prefix=IFUNC

# IFUNC-REL: 0x10030160 R_PPC_IRELATIVE - 0x10010140

# IFUNC:      <_start>:
# IFUNC-NEXT:   lis 11, 4099
# IFUNC-NEXT:   lwz 11, 352(11)
# IFUNC-NEXT:   mtctr 11
# IFUNC-NEXT:   bctrl

# RUN: ld.lld -pie got2.o pic.o ifunc.o -o ifunc.pie
# RUN: llvm-readobj -r ifunc.pie | FileCheck %s --check-prefix=IFUNC-PIE-REL
# RUN: llvm-objdump -d --no-show-raw-insn ifunc.pie | FileCheck %s --check-prefix=PIC

## .got is at 0x20228, .got2 of pic.o is at 0x30244. The offsets are the same.
# IFUNC-PIE-REL:      .rela.dyn {
# IFUNC-PIE-REL-NEXT:   0x30248 R_PPC_IRELATIVE - 0x1019C
# IFUNC-PIE-REL-NEXT: }

# RUN: not ld.lld -shared nopic.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR
# RUN: not ld.lld -pie nopic.o foo.so -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR

# ERR:      error: nopic.o:(.text+0x2): relocation R_PPC_PLT16_HA cannot be used against symbol 'foo'; recompile with -fPIC
# ERR-NEXT: error: nopic.o:(.text+0x12): relocation R_PPC_PLT16_HA cannot be used against symbol 'foo'; recompile with -fPIC

#--- plt.inc
.macro inline_plt sym, base, branch
  .reloc .+2, R_PPC_PLT16_HA, \sym
  addis 11, \base, 0
  .reloc .+2, R_PPC_PLT16_LO, \sym
  lwz 11, 0(11)
  .reloc ., R_PPC_PLTSEQ, \sym
  mtctr 11
  .reloc ., R_PPC_PLTCALL, \sym
  \branch
.endm

#--- nopic.s
.include "plt.inc"
.globl _start
_start:
  inline_plt foo, 0, bctrl
  inline_plt foo, 0, bctr

#--- pic.s
.include "plt.inc"
.section .got2,"aw"
.long 0

.text
.globl _start
_start:
## With -fPIC, r30 is .got2+0x8000.
  inline_plt foo+0x8000, 30, bctrl
## With -fpic, r30 is _GLOBAL_OFFSET_TABLE_.
  inline_plt foo, 30, bctr

#--- got2.s
.section .got2,"aw"
.space 16

#--- foo.s
.section .text.foo,"ax"
.globl foo
.type foo, @function
foo:
  blr

#--- ifunc.s
.globl foo
.type foo, @gnu_indirect_function
foo:
  blr

#--- far.lds
SECTIONS {
  .text 0x10000 : { *(.text) }
  .text.foo 0x3000000 : { *(.text.foo) }
}
