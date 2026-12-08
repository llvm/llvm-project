# RUN: llvm-mc -triple=arm64-none-linux-gnu -filetype=obj -o %t %s
# RUN: llvm-rtdyld -triple=arm64-none-linux-gnu -verify -dummy-extern f=0x1234 -check=%s %t

        .text
        .globl _main
_main:
        bl f
        .byte 0, 0, 0

# rtdyld-check: *{4}(_main) = 0x94000002
# rtdyld-check: *{4}(_main + 8) = 0xd2e00010
