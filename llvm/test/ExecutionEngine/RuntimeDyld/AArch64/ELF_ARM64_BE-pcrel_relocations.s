# RUN: rm -rf %t && mkdir -p %t
# RUN: llvm-mc -triple=aarch64_be-none-linux-gnu -filetype=obj -o %t/pcrel.o %s
# RUN: llvm-rtdyld -triple=aarch64_be-none-linux-gnu -verify -check=%s %t/pcrel.o -map-section pcrel.o,.text=0x10000 -map-section pcrel.o,.target=0x11000 -map-section pcrel.o,.data=0x10800

        .section .target,"ax"
        .globl t
t:
        nop

        .text
        .globl h
        .p2align        2
h:
# R_AARCH64_CONDBR19
        b.eq    t
# R_AARCH64_LD_PREL_LO19
        ldr     x1, k
# R_AARCH64_ADR_PREL_LO21
        adr     x2, k
        nop

        .data
        .globl k
k:
        .xword 0

# Instructions are little-endian; *{4} reads them big-endian
# rtdyld-check: *{4}(h) = 0x00800054
# rtdyld-check: *{4}(h + 4) = 0xe13f0058
# rtdyld-check: *{4}(h + 8) = 0xc23f0010
