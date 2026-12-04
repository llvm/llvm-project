# -fp64 and .module fp=32 select 32-bit FPRs. They must not also turn off
# MIPS III and later, which used to imply 64-bit FPRs.

# RUN: llvm-mc %s -triple=mipsel -mcpu=mips3 -mattr=-fp64 -show-encoding \
# RUN:   | FileCheck %s
# RUN: llvm-mc %s -triple=mipsel -mcpu=mips3 --defsym=MODULE=1 -show-encoding \
# RUN:   | FileCheck %s
# RUN: llvm-mc %s -triple=mipsel -mcpu=mips3 --defsym=MODULE=1 -filetype=obj \
# RUN:   | llvm-readobj -A - | FileCheck %s --check-prefix=FLAGS

.ifdef MODULE
        .module fp=32
.endif

        dsll    $2, $3, 4
# CHECK: dsll $2, $3, 4      # encoding: [0x38,0x11,0x03,0x00]
        lld     $2, 0($4)
# CHECK: lld $2, 0($4)       # encoding: [0x00,0x00,0x82,0xd0]

# FLAGS: ISA: MIPS3
# FLAGS: CPR1 size: 32
