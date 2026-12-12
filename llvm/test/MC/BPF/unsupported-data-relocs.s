# RUN: not llvm-mc -triple bpfel -filetype=obj %s -o /dev/null 2>&1 \
# RUN:   | FileCheck %s --implicit-check-not=error:
# RUN: not llvm-mc -triple bpfeb -filetype=obj %s -o /dev/null 2>&1 \
# RUN:   | FileCheck %s --implicit-check-not=error:

## BPF has no PC-relative data relocation, so the difference between a symbol
## in another section and a location in this one cannot be represented, in data
## or in an LD_imm64 operand. Nor does it have a 1- or 2-byte data relocation of
## any kind.

        .text
        call foo
lbl:
        .set d, ext - lbl
# CHECK: :[[#@LINE+1]]:{{[0-9]+}}: error: unsupported PC-relative relocation
        r1 = d ll
        .set e, ext - .
# CHECK: :[[#@LINE+1]]:{{[0-9]+}}: error: unsupported PC-relative relocation
        r1 = e ll
        exit

        .data
a:
        .quad 0

        .section .data.b,"aw",@progbits
b:
# CHECK: :[[#@LINE+1]]:{{[0-9]+}}: error: unsupported PC-relative relocation
        .quad a - b
# CHECK: :[[#@LINE+1]]:{{[0-9]+}}: error: unsupported PC-relative relocation
        .long a - .
# CHECK: :[[#@LINE+1]]:{{[0-9]+}}: error: 2-byte data relocations not supported
        .short a - .
# CHECK: :[[#@LINE+1]]:{{[0-9]+}}: error: 2-byte data relocations not supported
        .short a
# CHECK: :[[#@LINE+1]]:{{[0-9]+}}: error: 1-byte data relocations not supported
        .byte a - .
# CHECK: :[[#@LINE+1]]:{{[0-9]+}}: error: 1-byte data relocations not supported
        .byte a
## A difference within one section is resolved by the assembler.
        .quad b - .
        .short b - .
        .byte b - .
