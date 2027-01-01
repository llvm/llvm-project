# RUN: llvm-mc -filetype=obj -triple riscv32 -mattr=+c < %s \
# RUN:     | llvm-objdump -M no-aliases -dr - \
# RUN:     | FileCheck -check-prefix=CHECK-INSTR %s
# RUN: llvm-mc -filetype=obj -triple riscv32 -mattr=+c,+relax < %s \
# RUN:     | llvm-readobj -r - | FileCheck -check-prefix=CHECK-RELOC %s

.LBB0:

.LBB1:

## This is linker-relaxable to avoid resolving the following fixups
call relax
# CHECK-RELOC:      R_RISCV_CALL_PLT
# CHECK-RELOC-NEXT: R_RISCV_RELAX

## A symbol plus an offset is compressible, as is a bare symbol.
jal zero, .LBB0+16
# CHECK-INSTR: c.j 0x10
# CHECK-RELOC-NEXT: R_RISCV_RVC_JUMP

beq a0, a1, .LBB1+32
# CHECK-INSTR: beq a0, a1, 0x20
# CHECK-RELOC-NEXT:  R_RISCV_BRANCH

c.j     .+32
# CHECK-INSTR: c.j   0x2e

c.j     .LBB2+4
# CHECK-INSTR: c.j   0x20
# CHECK-RELOC-NEXT: R_RISCV_RVC_JUMP

c.beqz a0, .-2
# CHECK-INSTR: c.beqz a0, 0x10

call relax
# CHECK-RELOC-NEXT: R_RISCV_CALL_PLT
# CHECK-RELOC-NEXT: R_RISCV_RELAX
.LBB2:
