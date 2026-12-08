# RUN: llvm-mc -triple=aarch64_be-none-linux-gnu -filetype=obj -o %t %s
# RUN: llvm-rtdyld -triple=aarch64_be-none-linux-gnu -verify -dummy-extern f=0x0123456789abcdef -check=%s %t

        .globl _main
        .text
_main:
        bl f

# rtdyld-check: *{4}(_main) = 0x01000094

# Instructions are little-endian; *{4} reads them big-endian
# rtdyld-check: *{4}(_main + 4)  = 0x7024e0d2
# rtdyld-check: *{4}(_main + 8)  = 0xf0acc8f2
# rtdyld-check: *{4}(_main + 12) = 0x7035b1f2
# rtdyld-check: *{4}(_main + 16) = 0xf0bd99f2
# rtdyld-check: *{4}(_main + 20) = 0x00021fd6
