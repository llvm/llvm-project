# RUN: llvm-mc -filetype=obj -triple=mips-unknown-linux-gnu %s -o - \
# RUN:   | llvm-objdump -s - | FileCheck %s --check-prefix=BE
# RUN: llvm-mc -filetype=obj -triple=mipsel-unknown-linux-gnu %s -o - \
# RUN:   | llvm-objdump -s - | FileCheck %s --check-prefix=LE
# RUN: llvm-mc -filetype=obj -triple=mips64-unknown-linux-gnuabi64 %s -o - \
# RUN:   | llvm-objdump -s - | FileCheck %s --check-prefix=BE

## 1-byte data fixups (FK_Data_1), e.g. a forward label difference in .byte,
## used to be silently written as zero.

        .text
a:
        .byte b - a                     # 0x10
        .align 4
b:
        nop

# BE-LABEL: Contents of section .text:
# BE-NEXT:  0000 10000000
# LE-LABEL: Contents of section .text:
# LE-NEXT:  0000 10000000

        .data
start:
        .byte fwd - start               # 0x07
        .byte (fwd - start) >> 8        # 0x00
        .byte (fwd - start) & 0xff      # 0x07
        .2byte fwd - start              # 0x0007
        .byte (fwd - start) + 0xf8      # 0xff
        .byte 0xaa                      # must not be overwritten
fwd:
        .byte fwd - start               # backward reference: 0x07

# BE-LABEL: Contents of section .data:
# BE-NEXT:  0000 07000700 07ffaa07
# LE-LABEL: Contents of section .data:
# LE-NEXT:  0000 07000707 00ffaa07
