# REQUIRES: ppc

# RUN: echo '.abiversion 1' | llvm-mc -filetype=obj -triple=powerpc64le-unknown-linux - -o %t1.o
# RUN: not ld.lld -o /dev/null %t1.o 2>&1 | FileCheck -check-prefix=ERR1 %s

# ERR1: ABI version 1 is not supported

## An object with e_flags 0 and a non-empty .opd is ELFv1.
# RUN: echo '.section .opd,"aw",@progbits; .quad 0' | llvm-mc -filetype=obj -triple=powerpc64-unknown-linux - -o %t.opd.o
# RUN: not ld.lld -o /dev/null %t.opd.o 2>&1 | FileCheck -check-prefix=ERR1 %s
## An empty .opd is accepted.
# RUN: echo '.globl _start; _start: .section .opd,"aw",@progbits' | llvm-mc -filetype=obj -triple=powerpc64-unknown-linux - -o %t.empty.o
# RUN: ld.lld -o /dev/null %t.empty.o 2>&1 | count 0

# RUN: echo '.abiversion 3' | llvm-mc -filetype=obj -triple=powerpc64le-unknown-linux - -o %t1.o
# RUN: not ld.lld -o /dev/null %t1.o 2>&1 | FileCheck -check-prefix=ERR2 %s

# ERR2: unrecognized e_flags: 3
