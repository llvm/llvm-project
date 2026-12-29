# RUN: llvm-mc -triple riscv32 -mattr=+c -M no-aliases %s -show-encoding \
# RUN:     | FileCheck -check-prefix=INSTR %s
# RUN: llvm-mc -filetype=obj -triple riscv32 -mattr=+c < %s \
# RUN:     | llvm-readelf -r - | FileCheck -check-prefix=RELOC %s
# RUN: llvm-mc -filetype=obj -triple riscv32 -mattr=+c,+relax < %s \
# RUN:     | llvm-readelf -r - | FileCheck -check-prefixes=RELOC,RELAX %s

# Check prefixes:
# RELOC - Check the relocation in the object.
# INSTR - Check the instruction is handled properly by the ASMPrinter
c.jal foo
# A compressed jump (c.j) to an unresolved symbol will be relaxed to a (jal).
# RELOC: R_RISCV_JAL {{.*}} foo + 0
# RELAX-NEXT: R_RISCV_RELAX
# INSTR: c.jal foo

c.bnez a0, foo
# A compressed branch (c.bnez) to an unresolved symbol will be relaxed to a (bnez).
# The (bnez) to an unresolved symbol will in turn be relaxed to (beqz; jal).
# With linker relaxation, the (beqz) targets a symbol after the (jal).
# RELAX-NEXT: R_RISCV_RVC_BRANCH 0000000a .L0 + 0
# RELOC-NEXT: R_RISCV_JAL {{.*}} foo + 0
# RELAX-NEXT: R_RISCV_RELAX
# INSTR: c.bnez a0, foo

# Relaxing a compressed branch or jump whose target is a symbol plus an offset
# must not crash, and must keep the offset as the relocation addend.
c.j foo+4
# RELOC-NEXT: R_RISCV_JAL {{.*}} foo + 4
# RELAX-NEXT: R_RISCV_RELAX
# INSTR: c.j foo+4

c.jal foo+4
# RELOC-NEXT: R_RISCV_JAL {{.*}} foo + 4
# RELAX-NEXT: R_RISCV_RELAX
# INSTR: c.jal foo+4

c.beqz a0, foo+4
# RELAX-NEXT: R_RISCV_RVC_BRANCH 00000018 .L0 + 0
# RELOC-NEXT: R_RISCV_JAL {{.*}} foo + 4
# RELAX-NEXT: R_RISCV_RELAX
# INSTR: c.beqz a0, foo+4

c.bnez a0, foo+4
# RELAX-NEXT: R_RISCV_RVC_BRANCH 0000001e .L0 + 0
# RELOC-NEXT: R_RISCV_JAL {{.*}} foo + 4
# RELAX-NEXT: R_RISCV_RELAX
# INSTR: c.bnez a0, foo+4
