# REQUIRES: x86

## A reference to __imp_f, where f is defined in the image itself, is resolved
## to a slot that the linker creates and that holds the address of f (a "local
## import"). The slots are laid out in the order in which the symbols were
## added to the symbol table, which follows the inputs, and not in the order of
## a hash table.

# RUN: llvm-mc -filetype=obj -triple=x86_64-windows-msvc -o %t.obj %s
# RUN: lld-link /entry:main /subsystem:console /out:%t.exe %t.obj
# RUN: llvm-objdump -d --no-show-raw-insn %t.exe | FileCheck %s

## main loads from the slots of f0 to f7, in that order. A slot is 8 bytes, so
## the addresses must go up by 8.
# CHECK:      movq {{.*}}(%rip), %rax # 0x[[#%x,SLOT:]]
# CHECK-NEXT: movq {{.*}}(%rip), %rax # 0x[[#SLOT+8]]
# CHECK-NEXT: movq {{.*}}(%rip), %rax # 0x[[#SLOT+16]]
# CHECK-NEXT: movq {{.*}}(%rip), %rax # 0x[[#SLOT+24]]
# CHECK-NEXT: movq {{.*}}(%rip), %rax # 0x[[#SLOT+32]]
# CHECK-NEXT: movq {{.*}}(%rip), %rax # 0x[[#SLOT+40]]
# CHECK-NEXT: movq {{.*}}(%rip), %rax # 0x[[#SLOT+48]]
# CHECK-NEXT: movq {{.*}}(%rip), %rax # 0x[[#SLOT+56]]

        .text
        .globl  main
main:
        movq    __imp_f0(%rip), %rax
        movq    __imp_f1(%rip), %rax
        movq    __imp_f2(%rip), %rax
        movq    __imp_f3(%rip), %rax
        movq    __imp_f4(%rip), %rax
        movq    __imp_f5(%rip), %rax
        movq    __imp_f6(%rip), %rax
        movq    __imp_f7(%rip), %rax
        retq

        .globl  f0, f1, f2, f3, f4, f5, f6, f7
f0:
f1:
f2:
f3:
f4:
f5:
f6:
f7:
        retq
