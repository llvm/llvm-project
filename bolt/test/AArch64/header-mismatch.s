## Check that BOLT correctly reads the boltedcollection and no_lbr
## profile headers in the correct order. 

# RUN: split-file %s %t
# RUN: llvm-mc -filetype=obj -triple=aarch64-unknown-unknown %t/main.s -o %t/main.o
# RUN: %clang %cflags -Wl,-q %t/main.o -o %t/main.exe
# RUN: llvm-bolt %t/main.exe -o %t/main.bolt --data=%t/prof.dat \
# RUN:   2>&1 | FileCheck %s --check-prefix=FOR
# RUN: llvm-bolt %t/main.exe -o %t/main.bolt --data=%t/revprof.dat \
# RUN:   2>&1 | FileCheck %s --check-prefix=REV

# FOR: BOLT-INFO: pre-processing profile using branch profile reader
# FOR: BOLT-INFO: operating with basic samples profiling data (no brstack).

# REV: BOLT-INFO: pre-processing profile using branch profile reader
# REV: BOLT-INFO: operating with basic samples profiling data (no brstack).

#--- main.s
        .text
        .p2align 2
        .globl _start
        .type _start,@function
_start:
    .rept 5
        nop
    .endr
    ret
    .size _start,.-_start
    .reloc 0, R_AARCH64_NONE

#--- prof.dat
boltedcollection
no_lbr
1 _start 0 10

#--- revprof.dat
no_lbr
boltedcollection
1 _start 0 10
