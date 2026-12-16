## Check that shrink wrapping initializes the CFA at a warm-fragment boundary.

# RUN: llvm-mc -filetype=obj -triple x86_64-unknown-unknown %s -o %t.o
# RUN: link_fdata %s %t.o %t.fdata --nmtool llvm-nm
# RUN: llvm-strip --strip-unneeded %t.o
# RUN: ld.lld %t.o -q -o %t.exe
# RUN: llvm-bolt %t.exe --data=%t.fdata --reorder-blocks=ext-tsp \
# RUN:   --split-functions --split-strategy=cdsplit --frame-opt=hot \
# RUN:   -o %t.bolt | FileCheck %s --check-prefix=SHRINK
# RUN: llvm-nm --format=posix --radix=x %t.bolt > %t.frames
# RUN: llvm-dwarfdump --eh-frame %t.bolt >> %t.frames
# RUN: FileCheck %s < %t.frames

# SHRINK: Shrink wrapping moved 1 spills inserting load/stores
# CHECK: dispatch.cold t
# CHECK: dispatch.warm t [[WARM:[0-9a-f]+]]
# CHECK: 0x[[WARM]]: CFA=RSP+32:

        .text
        .globl dispatch
        .type dispatch, @function
dispatch:
        .cfi_startproc
        pushq %rbx
        .cfi_def_cfa_offset 16
        .cfi_offset %rbx, -16
        subq $16, %rsp
        .cfi_def_cfa_offset 32
        movq %rdi, %rax
        testq %rsi, %rsi
branch:
        je hot
# FDATA: 1 dispatch #branch# 1 dispatch #hot# 0 99
# FDATA: 1 dispatch #branch# 1 dispatch #warm# 0 1
warm:
        testq %rdi, %rdi
check:
        je cold
# FDATA: 1 dispatch #check# 1 dispatch #cold# 0 0
# FDATA: 1 dispatch #check# 1 dispatch #save# 0 1
save:
        movq %rdi, %rbx
        callq *%rsi
        addq %rbx, %rax
hot:
        addq $16, %rsp
        .cfi_def_cfa_offset 16
        popq %rbx
        .cfi_def_cfa_offset 8
        retq
cold:
        .cfi_def_cfa_offset 32
        ud2
        .cfi_endproc
        .size dispatch, .-dispatch

## Moving the warm path out of line shortens this frequent call.
        .globl _start
        .type _start, @function
_start:
        callq dispatch
# FDATA: 1 _start 0 1 dispatch 0 0 100
        retq
        .size _start, .-_start
