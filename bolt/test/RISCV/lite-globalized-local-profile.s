## Check that lite mode preserves native profile matching for local functions.
# RUN: llvm-mc -triple=riscv64 -filetype=obj %s -o %t.o
# RUN: ld.lld --emit-relocs -e 0 %t.o -o %t.exe
# RUN: llvm-bolt %t.exe --data=%p/Inputs/globalized-local-profile.fdata \
# RUN:   --lite=1 --print-cfg -o %t.bolt | FileCheck %s

# CHECK-LABEL: Binary Function "PG.Lfoo.llvm.1/1"
# CHECK: Exec Count : 300
# CHECK-LABEL: Binary Function "PG.Lbar/1"
# CHECK: Exec Count : 200

  .text
  .type .Lfoo.llvm.1, @function
.Lfoo.llvm.1:
  ret
  .size .Lfoo.llvm.1, .-.Lfoo.llvm.1

  .type .Lbar, @function
.Lbar:
  ret
  .size .Lbar, .-.Lbar

## Force relocation mode.
  .reloc 0, R_RISCV_NONE

## Keep both local function symbols in the symbol table through relocations.
  .data
  .quad .Lfoo.llvm.1
  .quad .Lbar
