# REQUIRES: ppc
## If __tls_get_addr is called with an inline PLT call, each instruction has a
## R_PPC_TLSGD/R_PPC_TLSLD marker.

# RUN: rm -rf %t && split-file %s %t && cd %t
# RUN: llvm-mc -filetype=obj -triple=powerpc a.s -o a.o
# RUN: llvm-mc -filetype=obj -triple=powerpc b.s -o b.o
# RUN: llvm-mc -filetype=obj -triple=powerpc tga.s -o tga.o
# RUN: ld.lld -shared -soname=b.so b.o -o b.so
# RUN: ld.lld -shared -soname=tga.so tga.o -o tga.so

# RUN: ld.lld -shared a.o b.o tga.so -o out.so
# RUN: llvm-readobj -r out.so | FileCheck %s --check-prefix=SHARED-REL
# RUN: llvm-objdump -d --no-show-raw-insn out.so | FileCheck %s --check-prefix=SHARED

# RUN: ld.lld a.o b.o tga.o -o le
# RUN: llvm-objdump -d --no-show-raw-insn le | FileCheck %s --check-prefixes=EXE,LE

# RUN: ld.lld -pie a.o b.so tga.so -o ie
# RUN: llvm-readobj -r ie | FileCheck %s --check-prefix=IE-REL
# RUN: llvm-objdump -d --no-show-raw-insn ie | FileCheck %s --check-prefixes=EXE,IE

# SHARED-REL: R_PPC_JMP_SLOT __tls_get_addr 0x0

# SHARED:      <_start>:
# SHARED-NEXT:   addi 3, 31, 20
# SHARED-NEXT:   addis 11, 30, 0
# SHARED-NEXT:   lwz 11, -32764(11)
# SHARED-NEXT:   mtctr 11
# SHARED-NEXT:   bctrl
# SHARED-NEXT:   lwz 3, 0(3)
# SHARED-NEXT:   addi 3, 31, 28
# SHARED-NEXT:   addis 11, 30, 0
# SHARED-NEXT:   lwz 11, -32764(11)
# SHARED-NEXT:   mtctr 11
# SHARED-NEXT:   bctrl
# SHARED-NEXT:   lwz 3, 0(3)
# SHARED-NEXT:   addi 3, 31, 12
# SHARED-NEXT:   addis 11, 30, 0
# SHARED-NEXT:   lwz 11, -32764(11)
# SHARED-NEXT:   mtctr 11
# SHARED-NEXT:   bctrl
# SHARED-NEXT:   addis 9, 3, 0
# SHARED-NEXT:   lwz 9, -32760(9)

## b is not in the executable, so its access is relaxed to IE.
# IE-REL:      .rela.dyn {
# IE-REL-NEXT:   R_PPC_TPREL32 b 0x0
# IE-REL-NEXT: }
# IE-REL-NOT:  __tls_get_addr

## GD to LE. a@tprel = 8-0x7000 = -28664
# EXE:       <_start>:
# EXE-NEXT:    addis 3, 2, 0
# EXE-NEXT:    nop
# EXE-NEXT:    nop
# EXE-NEXT:    nop
# EXE-NEXT:    addi 3, 3, -28664
# EXE-NEXT:    lwz 3, 0(3)
## GD to LE or IE
# LE-NEXT:     addis 3, 2, 0
# IE-NEXT:     lwz 3, 12(31)
# EXE-NEXT:    nop
# EXE-NEXT:    nop
# EXE-NEXT:    nop
# LE-NEXT:     addi 3, 3, -28660
# IE-NEXT:     add 3, 3, 2
# EXE-NEXT:    lwz 3, 0(3)
## LD to LE
# EXE-NEXT:    addis 3, 2, 0
# EXE-NEXT:    nop
# EXE-NEXT:    nop
# EXE-NEXT:    nop
# EXE-NEXT:    addi 3, 3, 4096
# EXE-NEXT:    addis 9, 3, 0
# EXE-NEXT:    lwz 9, -32760(9)

## The marker must be followed by the relocation of the call.
# RUN: llvm-mc -filetype=obj -triple=powerpc last.s -o last.o
# RUN: not ld.lld last.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR

# ERR:      error: R_PPC_TLSGD/R_PPC_TLSLD may not be the last relocation
# ERR-NEXT: >>> defined in last.o
# ERR-NEXT: >>> referenced by last.o:(.text+0x0)

#--- a.s
.macro inline_tga marker, sym
  .reloc ., \marker, \sym
  .reloc .+2, R_PPC_PLT16_HA, __tls_get_addr+0x8000
  addis 11, 30, 0
  .reloc ., \marker, \sym
  .reloc .+2, R_PPC_PLT16_LO, __tls_get_addr+0x8000
  lwz 11, 0(11)
  .reloc ., \marker, \sym
  .reloc ., R_PPC_PLTSEQ, __tls_get_addr+0x8000
  mtctr 11
  .reloc ., \marker, \sym
  .reloc ., R_PPC_PLTCALL, __tls_get_addr+0x8000
  bctrl
.endm

.section .got2,"aw"
.long 0

.text
.globl _start
_start:
  addi 3, 31, a@got@tlsgd
  inline_tga R_PPC_TLSGD, a
  lwz 3, 0(3)

  addi 3, 31, b@got@tlsgd
  inline_tga R_PPC_TLSGD, b
  lwz 3, 0(3)

  addi 3, 31, a@got@tlsld
  inline_tga R_PPC_TLSLD, a
  addis 9, 3, a@dtprel@ha
  lwz 9, a@dtprel@l(9)

.section .tbss,"awT",@nobits
.globl a
.zero 8
a:
.zero 4

#--- b.s
.section .tbss,"awT",@nobits
.globl b
b:
.zero 4

#--- tga.s
.globl __tls_get_addr
.type __tls_get_addr, @function
__tls_get_addr:
  blr

#--- last.s
.reloc ., R_PPC_TLSGD, a
bctrl

.section .tbss,"awT",@nobits
a:
.zero 4
