# RUN: rm -rf %t && mkdir -p %t
# RUN: llvm-mc -triple=arm64-none-linux-gnu -filetype=obj -o %t/lo21.o %s
# RUN: llvm-rtdyld -triple=arm64-none-linux-gnu -verify -check=%s %t/lo21.o -map-section lo21.o,.back=0x200f00 -map-section lo21.o,.text=0x201000 -map-section lo21.o,.data=0x203000

        .section .back,"ax"
        .globl back
back:
        nop

        .text
        .globl g
g:
# R_AARCH64_LD_PREL_LO19
        ldr   x1, ahead
# R_AARCH64_ADR_PREL_LO21
        adr   x2, ahead
        ldr   x1, back
        adr   x2, back
        nop

        .data
        .globl ahead
ahead:
        .xword 0

# rtdyld-check: *{4}(g) = 0x58010001
# rtdyld-check: *{4}(g + 4) = 0x1000ffe2
# rtdyld-check: *{4}(g + 8) = 0x58fff7c1
# rtdyld-check: *{4}(g + 12) = 0x10fff7a2
