# RUN: llvm-mc -triple bpfel -filetype=obj %s -o - \
# RUN:   | llvm-objdump -s -j .data - | FileCheck %s --check-prefix=LE
# RUN: llvm-mc -triple bpfeb -filetype=obj %s -o - \
# RUN:   | llvm-objdump -s -j .data - | FileCheck %s --check-prefix=BE

## 1-, 2- and 4-byte data fixups that the assembler resolves are written as
## data.

        .data
a:
        .byte b - a
        .byte a - b
        .short b - a + 0x1200
        .long b - a + 0x34560000
        .short a - .
        .byte a - .
        .byte b - .
        .long a - .
b:

# LE: 0000 10f01012 10005634 f8fff605 f4ffffff
# BE: 0000 10f01210 34560010 fff8f605 fffffff4
