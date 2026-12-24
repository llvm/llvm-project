## Check that the allocation combiner combines stack adjustments across
## unrelated instructions but not across frame-pointer-relative accesses.

# RUN: llvm-mc -filetype=obj -triple x86_64-unknown-linux %s -o %t.o
# RUN: ld.lld %t.o -o %t.exe -q
# RUN: llvm-bolt %t.exe -o %t.bolt --frame-opt=hot
# RUN: llvm-objdump -d --no-print-imm-hex %t.bolt | FileCheck %s

# CHECK-LABEL: <_start>:
# CHECK:       subq $32, %rsp
# CHECK-NEXT:  movq %rdi, %rax
# CHECK-NEXT:  movq %rax, -160(%rbp)
# CHECK-NEXT:  addq $32, %rsp

  .globl _start
  .type _start, @function
_start:
  pushq %rbp
  movq %rsp, %rbp
  subq $16, %rsp
  movq %rdi, %rax
  subq $16, %rsp
  movq %rax, -160(%rbp)
  addq $32, %rsp
  popq %rbp
  retq
  .size _start, .-_start

## Enable relocation mode.
  .reloc 0, R_X86_64_NONE
