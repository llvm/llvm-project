# RUN: not llvm-mc -triple bpfel -filetype=obj %s -o /dev/null 2>&1 \
# RUN:   | FileCheck %s --implicit-check-not=error:
# RUN: not llvm-mc -triple bpfeb -filetype=obj %s -o /dev/null 2>&1 \
# RUN:   | FileCheck %s --implicit-check-not=error:

## A data fixup that the assembler resolves must fit in its field as a signed
## or an unsigned value. b - a is 28.

        .data
a:
        .byte b - a + 227
# CHECK: :[[#@LINE+1]]:{{[0-9]+}}: error: value of 256 is too large for field of 1 byte
        .byte b - a + 228
        .byte a - b - 100
# CHECK: :[[#@LINE+1]]:{{[0-9]+}}: error: value of -129 is too large for field of 1 byte
        .byte a - b - 101
        .short b - a + 65507
# CHECK: :[[#@LINE+1]]:{{[0-9]+}}: error: value of 65536 is too large for field of 2 bytes
        .short b - a + 65508
        .short a - b - 32740
# CHECK: :[[#@LINE+1]]:{{[0-9]+}}: error: value of -32769 is too large for field of 2 bytes
        .short a - b - 32741
        .long b - a + 4294967267
# CHECK: :[[#@LINE+1]]:{{[0-9]+}}: error: value of 4294967296 is too large for field of 4 bytes
        .long b - a + 4294967268
        .long a - b - 2147483620
# CHECK: :[[#@LINE+1]]:{{[0-9]+}}: error: value of -2147483649 is too large for field of 4 bytes
        .long a - b - 2147483621
b:

## BPF uses REL relocations, so the addend of a 4-byte relocation is stored in
## the field and must fit in it too. The relocated value also depends on the
## symbol, so its signedness is unknown and any magnitude below 2^32 is
## accepted.
        .long ext + 4294967295
# CHECK: :[[#@LINE+1]]:{{[0-9]+}}: error: value of 4294967296 is too large for field of 4 bytes
        .long ext + 4294967296
        .long ext - 4294967295
# CHECK: :[[#@LINE+1]]:{{[0-9]+}}: error: value of -4294967296 is too large for field of 4 bytes
        .long ext - 4294967296

## A relocation that the object writer rejects gets no second error unless its
## constant is also out of range.
        .section .data.c,"aw",@progbits
c:
        .section .data.d,"aw",@progbits
# CHECK: :[[#@LINE+1]]:{{[0-9]+}}: error: Cannot represent a difference across sections
        .long a - c - 3000000000
# CHECK: :[[#@LINE+1]]:{{[0-9]+}}: error: Cannot represent a difference across sections
        .long undefsym - c - 3000000000
