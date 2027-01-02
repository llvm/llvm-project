## Block reordering places the return block before the cold block, causing CFI
## finalization to insert a CFA adjustment at the start of the cold block.
## Shrink wrapping should skip that CFI when checking dominance.

# REQUIRES: system-linux

# RUN: %clang %cflags %s -o %t.exe -Wl,-q
# RUN: link_fdata %s %t.exe %t.fdata
# RUN: llvm-strip --strip-unneeded %t.exe
# RUN: llvm-bolt %t.exe -o %t.bolt --data=%t.fdata --frame-opt=all \
# RUN:     --reorder-blocks=cache | FileCheck %s --check-prefix=BOLT
# RUN: llvm-objdump --no-show-raw-insn -d %t.bolt | \
# RUN:     FileCheck %s --check-prefix=OBJDUMP

## Check shrink wrapping reuslt:
# BOLT: Shrink wrapping moved 0 spills inserting load/stores and 1 spills inserting push/pops

## Check that block reordering happened correctly.
# OBJDUMP-LABEL: 0000000000400000 <test>:
# OBJDUMP-NEXT:         testl   %edi, %edi
# OBJDUMP-NEXT:         jne     0x400005
# OBJDUMP-NEXT: 400004: retq
# OBJDUMP-NEXT: 400005: pushq   %rbx
# OBJDUMP-NEXT:         movl    0x2a, %ebx
# OBJDUMP-NEXT:         popq    %rbx
# OBJDUMP-NEXT:         jmp     0x400004

  .globl test
  .type test,@function
test:
# FDATA: 0 [unknown] 0 1 test 0 0 100
  .cfi_startproc
  pushq %rbx
  .cfi_def_cfa_offset 16
  .cfi_offset %rbx, -16
  testl %edi, %edi
.branch:
  je .exit
# FDATA: 1 test #.branch# 1 test #.cold# 0 10
# FDATA: 1 test #.branch# 1 test #.exit# 0 90
.cold:
  movl 42, %ebx
.exit:
  popq %rbx
  .cfi_def_cfa_offset 8
  retq
  .cfi_endproc
  .size test,.-test

## Force relocation mode.
  .reloc 0, R_X86_64_NONE
