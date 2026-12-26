# REQUIRES: ppc
## Test addend adjustment of R_PPC_PLTREL24 and inline PLT relocations when
## copying relocations.
## If r_addend indicates .got2, adjust it by the local .got2's output section offset.

# RUN: llvm-mc -filetype=obj -triple=powerpc %s -o %t.o
# RUN: echo 'bl f+0x8000@plt' | llvm-mc -filetype=obj -triple=powerpc - -o %t2.o
# RUN: ld.lld -r %t.o %t.o %t2.o -o %t
# RUN: llvm-readobj -r %t | FileCheck %s

# RUN: ld.lld -shared --emit-relocs %t.o %t.o %t2.o -o %t.so
# RUN: llvm-readobj -r %t.so | FileCheck %s

# CHECK:      .rela.adjust {
# CHECK-NEXT:   R_PPC_REL16_HA .got2 0x8002
# CHECK-NEXT:   R_PPC_REL16_LO .got2 0x8006
# CHECK-NEXT:   R_PPC_PLTREL24 foo 0x8000
# CHECK-NEXT:   R_PPC_PLTREL24 bar 0x8000
# CHECK-NEXT:   R_PPC_PLT16_HA foo 0x8000
# CHECK-NEXT:   R_PPC_PLT16_LO foo 0x8000
# CHECK-NEXT:   R_PPC_PLTSEQ foo 0x8000
# CHECK-NEXT:   R_PPC_PLTCALL foo 0x8000
# CHECK-NEXT:   R_PPC_REL16_HA .got2 0x8006
# CHECK-NEXT:   R_PPC_REL16_LO .got2 0x800A
# CHECK-NEXT:   R_PPC_PLTREL24 foo 0x8004
# CHECK-NEXT:   R_PPC_PLTREL24 bar 0x8004
# CHECK-NEXT:   R_PPC_PLT16_HA foo 0x8004
# CHECK-NEXT:   R_PPC_PLT16_LO foo 0x8004
# CHECK-NEXT:   R_PPC_PLTSEQ foo 0x8004
# CHECK-NEXT:   R_PPC_PLTCALL foo 0x8004
# CHECK-NEXT: }
# CHECK-NEXT: .rela.no_adjust {
# CHECK-NEXT:   R_PPC_PLTREL24 foo 0x0
# CHECK-NEXT:   R_PPC_PLTREL24 foo 0x0
# CHECK-NEXT: }
## %t2.o has an invalid relocation with r_addend=0x8000. Test we don't crash.
## The addend doesn't matter.
# CHECK-NEXT: .rela.text {
# CHECK-NEXT:   R_PPC_PLTREL24 f 0x8000
# CHECK-NEXT: }
.section .got2,"aw"
.long 0

.section .adjust,"ax"
bcl 20,30,.L0
.L0:
addis 30,30,.got2+0x8000-.L0@ha
addi 30,30,.got2+0x8000-.L0@l

## Refers to .got2+addend, adjust.
bl foo+0x8000@plt
bl bar+0x8000@plt
.reloc .+2, R_PPC_PLT16_HA, foo+0x8000
addis 11,30,0
.reloc .+2, R_PPC_PLT16_LO, foo+0x8000
lwz 11,0(11)
.reloc ., R_PPC_PLTSEQ, foo+0x8000
mtctr 11
.reloc ., R_PPC_PLTCALL, foo+0x8000
bctrl

.section .no_adjust,"ax"
## Refers to .got, no adjustment.
bl foo@plt
