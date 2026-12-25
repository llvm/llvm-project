# REQUIRES: ppc
# RUN: rm -rf %t && split-file %s %t && cd %t
# RUN: llvm-mc -filetype=obj -triple=powerpc a.s -o a.o
# RUN: llvm-mc -filetype=obj -triple=powerpc b.s -o b.o
# RUN: ld.lld -shared -soname=b.so b.o -o b.so

## With -z notext, R_PPC_ADDR16_{HA,HI,LO} create dynamic relocations in PIC
## output. If the symbol is non-preemptible, the addend holds its address.
# RUN: ld.lld -pie -z notext a.o b.so -o out.pie
# RUN: llvm-nm out.pie | FileCheck %s --check-prefix=NM
# RUN: llvm-readobj -r out.pie | FileCheck %s --check-prefix=PIE
# RUN: llvm-objdump -d --no-show-raw-insn out.pie | FileCheck %s

# RUN: ld.lld -shared -z notext a.o b.so -o out.so
# RUN: llvm-nm out.so | FileCheck %s --check-prefix=NM-SHARED
# RUN: llvm-readobj -r out.so | FileCheck %s --check-prefix=SHARED

## A position-dependent executable uses a copy relocation.
# RUN: ld.lld -z notext a.o b.so -o out
# RUN: llvm-readobj -r out | FileCheck %s --check-prefix=EXE

## The default is -z text. A halfword cannot store the whole addend, so -z rel
## and --apply-dynamic-relocs do not work either.
# RUN: not ld.lld -pie a.o b.so -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR
# RUN: not ld.lld -pie -z notext -z rel a.o b.so -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR
# RUN: not ld.lld -pie -z notext --apply-dynamic-relocs a.o b.so -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR

# NM:      00010220 T _start
# NM:      00030308 D exported
# NM:      0001025c t ifunc
# NM-NEXT: 00030304 d local

# PIE:      .rela.dyn {
# PIE-NEXT:   0x30308 R_PPC_RELATIVE - 0x30304
# PIE-NEXT:   0x10222 R_PPC_ADDR16_HA - 0x30304
# PIE-NEXT:   0x10226 R_PPC_ADDR16_LO - 0x30304
# PIE-NEXT:   0x1022A R_PPC_ADDR16_HI - 0x42648
# PIE-NEXT:   0x1022E R_PPC_ADDR16_LO - 0x42648
# PIE-NEXT:   0x10232 R_PPC_ADDR16_HA - 0x3030C
# PIE-NEXT:   0x10236 R_PPC_ADDR16_LO - 0x3030C
# PIE-NEXT:   0x10242 R_PPC_ADDR16_HA - 0x1025C
# PIE-NEXT:   0x10246 R_PPC_ADDR16_LO - 0x1025C
# PIE-NEXT:   0x1023A R_PPC_ADDR16_HA ext 0x4
# PIE-NEXT:   0x1023E R_PPC_ADDR16_LO ext 0x4
# PIE-NEXT:   0x3030C R_PPC_IRELATIVE - 0x10258
# PIE-NEXT: }

## Absolute and undefined weak symbols do not need dynamic relocations.
# CHECK-LABEL: <_start>:
# CHECK-NEXT:    lis 3, 0
# CHECK-NEXT:    addi 3, 3, 0
# CHECK:         lis 8, 4660
# CHECK-NEXT:    addi 8, 8, 22136
# CHECK-NEXT:    lis 9, 0
# CHECK-NEXT:    addi 9, 9, 0

# NM-SHARED:      00030340 D exported
# NM-SHARED:      000102a4 t ifunc
# NM-SHARED-NEXT: 0003033c d local

# SHARED:      .rela.dyn {
# SHARED-NEXT:   0x30340 R_PPC_RELATIVE - 0x3033C
# SHARED-NEXT:   0x1026A R_PPC_ADDR16_HA - 0x3033C
# SHARED-NEXT:   0x1026E R_PPC_ADDR16_LO - 0x3033C
# SHARED-NEXT:   0x10272 R_PPC_ADDR16_HI - 0x42680
# SHARED-NEXT:   0x10276 R_PPC_ADDR16_LO - 0x42680
# SHARED-NEXT:   0x1028A R_PPC_ADDR16_HA - 0x102A4
# SHARED-NEXT:   0x1028E R_PPC_ADDR16_LO - 0x102A4
# SHARED-NEXT:   0x10282 R_PPC_ADDR16_HA ext 0x4
# SHARED-NEXT:   0x10286 R_PPC_ADDR16_LO ext 0x4
# SHARED-NEXT:   0x1027A R_PPC_ADDR16_HA exported 0x4
# SHARED-NEXT:   0x1027E R_PPC_ADDR16_LO exported 0x4
# SHARED-NEXT:   0x30344 R_PPC_IRELATIVE - 0x102A0
# SHARED-NEXT: }

# EXE:      .rela.dyn {
# EXE-NEXT:   R_PPC_COPY ext 0x0
# EXE-NEXT:   R_PPC_IRELATIVE - {{.*}}
# EXE-NEXT: }

# ERR:      error: relocation R_PPC_ADDR16_HA cannot be used against local symbol; recompile with -fPIC
# ERR:      error: relocation R_PPC_ADDR16_LO cannot be used against local symbol; recompile with -fPIC
# ERR:      error: relocation R_PPC_ADDR16_HI cannot be used against local symbol; recompile with -fPIC
# ERR:      error: relocation R_PPC_ADDR16_LO cannot be used against local symbol; recompile with -fPIC
# ERR:      error: relocation R_PPC_ADDR16_HA cannot be used against symbol 'exported'; recompile with -fPIC
# ERR:      error: relocation R_PPC_ADDR16_LO cannot be used against symbol 'exported'; recompile with -fPIC
# ERR:      error: relocation R_PPC_ADDR16_HA cannot be used against symbol 'ext'; recompile with -fPIC
# ERR:      error: relocation R_PPC_ADDR16_LO cannot be used against symbol 'ext'; recompile with -fPIC

#--- a.s
.globl _start, exported
_start:
  lis 3, local@ha
  addi 3, 3, local@l
  lis 4, .data+0x12344@h
  ori 4, 4, .data+0x12344@l
  lis 5, exported+4@ha
  addi 5, 5, exported+4@l
  lis 6, ext+4@ha
  addi 6, 6, ext+4@l
  lis 7, ifunc@ha
  addi 7, 7, ifunc@l
  lis 8, abs@ha
  addi 8, 8, abs@l
  lis 9, weak@ha
  addi 9, 9, weak@l

.type ifunc, @gnu_indirect_function
.hidden ifunc
.globl ifunc
ifunc:
  blr

.weak weak
.hidden weak
abs = 0x12345678

.data
local:
  .long 0
exported:
  .long local

#--- b.s
.data
.globl ext
.type ext, @object
.size ext, 8
ext:
  .space 8
