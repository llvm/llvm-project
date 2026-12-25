# REQUIRES: system-linux

# Check that references and the symbol table entry for __EH_FRAME_BEGIN__ are
# updated to the regenerated .eh_frame section.

# RUN: llvm-mc -filetype=obj -triple x86_64-unknown-linux %s -o %t.o
# RUN: ld.lld -q %t.o -o %t.exe
# RUN: llvm-readelf -SW -s %t.exe | FileCheck %s --check-prefix=INPUT
# RUN: llvm-bolt %t.exe --skip-funcs=deregister -o %t.bolt.exe
# RUN: llvm-readelf -SW -s %t.bolt.exe | FileCheck %s --check-prefix=SYMTAB
# RUN: llvm-objdump -h -d --no-show-raw-insn %t.bolt.exe \
# RUN:   | FileCheck %s --check-prefix=X86

  .section .eh_frame,"a",@progbits
  # Place the local registration anchor between the CIE and the FDE.
.Lcie:
  .long .Lcie_end - .Lcie - 4
  .long 0
  .byte 1
  .asciz "zR"
  .byte 1, 0x78, 16, 1, 0x1b
  .byte 0x0c, 7, 8
.Lcie_end:

  .type __EH_FRAME_BEGIN__,@object
__EH_FRAME_BEGIN__:
  .long .Lfde_end - __EH_FRAME_BEGIN__ - 4
  .long . - .Lcie
.Lpc:
  .long 0
  .reloc .Lpc, R_X86_64_PC32, _start
  .long .Lend - _start
  .quad 0
.Lfde_end:

  .text
  .globl _start
  .type _start,@function
_start:
  lea __EH_FRAME_BEGIN__(%rip), %rax
  # RIP points past the displacement and the trailing immediate.
  cmpl $42, __EH_FRAME_BEGIN__(%rip)
  ret
.Lend:
  .size _start, .-_start

# A skipped function must use the same address as the rewritten code.
  .globl deregister
  .type deregister,@function
deregister:
  lea __EH_FRAME_BEGIN__(%rip), %rax
  ret
  .size deregister, .-deregister

# INPUT: {{\[ *}}[[#IN_IDX:]]] .eh_frame PROGBITS [[#%x, IN_ADDR:]]
# INPUT: [[#IN_ADDR + 0x14]] 0 OBJECT LOCAL DEFAULT [[#IN_IDX]] __EH_FRAME_BEGIN__

# SYMTAB: {{\[ *}}[[#IDX:]]] .eh_frame PROGBITS [[#%x, ADDR:]]
# SYMTAB: [[#ADDR]] 0 OBJECT LOCAL DEFAULT [[#IDX]] __EH_FRAME_BEGIN__

# X86: [[#]] .eh_frame {{[0-9a-f]+}} [[#%x, EH_FRAME:]] DATA
# X86: <deregister>:
# X86-NEXT: leaq {{.*}} # 0x[[#EH_FRAME]] <__EH_FRAME_BEGIN__>
# X86: [[#%x, START:]] <_start>:
# X86-NEXT: [[#START]]: leaq {{.*}} # 0x[[#EH_FRAME]] <__EH_FRAME_BEGIN__>
# X86-NEXT: [[#START + 7]]: cmpl {{.*}} # 0x[[#EH_FRAME]] <__EH_FRAME_BEGIN__>
# X86-NEXT: retq
