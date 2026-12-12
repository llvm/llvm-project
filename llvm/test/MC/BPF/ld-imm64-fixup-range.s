# RUN: not llvm-mc -triple bpfel -filetype=obj %s -o /dev/null 2>&1 \
# RUN:   | FileCheck %s --implicit-check-not=error:
# RUN: not llvm-mc -triple bpfeb -filetype=obj %s -o /dev/null 2>&1 \
# RUN:   | FileCheck %s --implicit-check-not=error:

## The addend of an LD_imm64 relocation, which for a static variable is its
## offset in its section, is stored in the 32-bit immediate of the instruction.
## The loader adds it to the symbol offset modulo 2^32, so any magnitude below
## 2^32 is accepted.
        .set x, ext + 4294967295
        r1 = x ll
        .set y, ext + 4294967296
# CHECK: :[[#@LINE+1]]:{{[0-9]+}}: error: value of 4294967296 is too large for field of 4 bytes
        r1 = y ll
        .set z, ext - 8
        r1 = z ll
        .set w, ext - 4294967296
# CHECK: :[[#@LINE+1]]:{{[0-9]+}}: error: value of -4294967296 is too large for field of 4 bytes
        r1 = w ll
        .bss
        .zero 4294967296
v:
        .text
# CHECK: :[[#@LINE+1]]:{{[0-9]+}}: error: value of 4294967296 is too large for field of 4 bytes
        r1 = v ll
