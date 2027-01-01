## Check that --jt-footprint-reduction leaves the jump table code of a
## position-independent executable alone, and that it still shortens the same
## code in an executable with a fixed load address.

# RUN: llvm-mc -filetype=obj -triple x86_64-unknown-unknown %s -o %t.o
# RUN: link_fdata %s %t.o %t.fdata --nmtool llvm-nm

# RUN: %clang %cflags -pie %t.o -o %t.pie -Wl,-q
# RUN: llvm-bolt %t.pie -o %t.pie.bolt --data %t.fdata --jump-tables=move \
# RUN:   --jt-footprint-reduction 2>&1 | FileCheck %s --check-prefix=CHECK-PIE
# RUN: llvm-objdump -d --no-show-raw-insn --disassemble-symbols=main \
# RUN:   %t.pie.bolt | FileCheck %s --check-prefix=CHECK-PIE-CODE

# CHECK-PIE: BOLT-WARNING: disabling -jt-footprint-reduction for position-independent binaries
# CHECK-PIE-CODE:      leaq {{.*}}(%rip), %rcx
# CHECK-PIE-CODE-NEXT: movslq (%rcx,%rax,4), %rax
# CHECK-PIE-CODE-NEXT: addq %rcx, %rax
# CHECK-PIE-CODE-NEXT: jmpq *%rax

# RUN: %clang %cflags -no-pie %t.o -o %t.exe -Wl,-q
# RUN: llvm-bolt %t.exe -o %t.bolt --data %t.fdata --jump-tables=move \
# RUN:   --jt-footprint-reduction 2>&1 | FileCheck %s --check-prefix=CHECK-NOPIE
# RUN: llvm-objdump -d --no-show-raw-insn --disassemble-symbols=main %t.bolt \
# RUN:   | FileCheck %s --check-prefix=CHECK-NOPIE-CODE

# CHECK-NOPIE: 1 of 1 jump tables affected.
# CHECK-NOPIE-CODE:      movl {{.*}}(,%rax,4), %ecx
# CHECK-NOPIE-CODE-NEXT: jmpq *%rcx

  .text
  .globl main
  .type main, @function
main:
# FDATA: 0 [unknown] 0 1 main 0 0 1
  .cfi_startproc
  leal -1(%rdi), %eax
  cmpl $2, %eax
  ja .Ldefault
  leaq .Ljump_table(%rip), %rcx
  movslq (%rcx,%rax,4), %rax
  addq %rcx, %rax
  jmpq *%rax
.Lcase0:
  xorl %eax, %eax
  retq
.Lcase1:
  movl $1, %eax
  retq
.Lcase2:
  movl $2, %eax
  retq
.Ldefault:
  movl $3, %eax
  retq
  .cfi_endproc
  .size main, .-main

  .section .rodata,"a",@progbits
  .p2align 2
.Ljump_table:
  .long .Lcase0-.Ljump_table
  .long .Lcase1-.Ljump_table
  .long .Lcase2-.Ljump_table
