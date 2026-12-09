# RUN: llvm-mc -triple bpfel -filetype=obj %s -o - \
# RUN:   | llvm-objdump -d - | FileCheck %s --check-prefix=LE
# RUN: llvm-mc -triple bpfeb -filetype=obj %s -o - \
# RUN:   | llvm-objdump -d - | FileCheck %s --check-prefix=BE

## An LD_imm64 operand that the assembler resolves loads the full 64-bit value,
## whether its symbol is defined before or after the instruction.

        r1 = n ll
        r1 = -8 ll
        .set n, -8
        r1 = n ll
        r2 = c ll
        r2 = 0x123456789abcdef0 ll
        .set c, 0x123456789abcdef0
        r2 = c ll

# LE-COUNT-3: 18 01 00 00 f8 ff ff ff 00 00 00 00 ff ff ff ff r1 = -0x8 ll
# LE-COUNT-3: 18 02 00 00 f0 de bc 9a 00 00 00 00 78 56 34 12 r2 = 0x123456789abcdef0 ll
# BE-COUNT-3: 18 10 00 00 ff ff ff f8 00 00 00 00 ff ff ff ff r1 = -0x8 ll
# BE-COUNT-3: 18 20 00 00 9a bc de f0 00 00 00 00 12 34 56 78 r2 = 0x123456789abcdef0 ll
