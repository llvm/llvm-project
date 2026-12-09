# RUN: not llvm-mc -triple bpfel -mcpu=v4 -filetype=obj %s -o /dev/null 2>&1 \
# RUN:   | FileCheck %s --implicit-check-not=error: --implicit-check-not='LLVM ERROR'
# RUN: not llvm-mc -triple bpfeb -mcpu=v4 -filetype=obj %s -o /dev/null 2>&1 \
# RUN:   | FileCheck %s --implicit-check-not=error: --implicit-check-not='LLVM ERROR'

## BPF has no jump relocation, so a jump target must be one that the assembler
## resolves: a local label in the same section.

        .text
# CHECK: :[[#@LINE+1]]:{{[0-9]+}}: error: jump target must be a local label in the same section
        goto undef
# CHECK: :[[#@LINE+1]]:{{[0-9]+}}: error: jump target must be a local label in the same section
        if r1 > r2 goto other
# CHECK: :[[#@LINE+1]]:{{[0-9]+}}: error: jump target must be a local label in the same section
        gotol undef
# CHECK: :[[#@LINE+1]]:{{[0-9]+}}: error: jump target must be a local label in the same section
        gotol other
## The offset of the target in its own section is not range-checked as a
## jump displacement.
# CHECK: :[[#@LINE+1]]:{{[0-9]+}}: error: jump target must be a local label in the same section
        goto far
## Under ELF rules a jump to a global or weak symbol is not resolved, even in
## the same section.
# CHECK: :[[#@LINE+1]]:{{[0-9]+}}: error: jump target must be a local label in the same section
        goto global
# CHECK: :[[#@LINE+1]]:{{[0-9]+}}: error: jump target must be a local label in the same section
        if r1 > r2 goto weak
# CHECK: :[[#@LINE+1]]:{{[0-9]+}}: error: jump target must be a local label in the same section
        gotol global
        goto local
        gotol local
        exit
        .globl global
global:
        exit
        .weak weak
weak:
        exit
local:
        exit

        .section .text.o,"ax",@progbits
other:
        exit
        .space 262144
far:
        exit
