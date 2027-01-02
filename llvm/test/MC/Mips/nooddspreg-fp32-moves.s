# RUN: llvm-mc %s -triple=mips -mcpu=mips1 -show-encoding \
# RUN:   | FileCheck %s
# RUN: llvm-mc %s -triple=mips -mcpu=mips32 -mattr=+nooddspreg -show-encoding \
# RUN:   | FileCheck %s
# RUN: not llvm-mc %s -triple=mips -mcpu=mips32 -mattr=+fpxx,+nooddspreg \
# RUN:   2>&1 | FileCheck %s --check-prefix=ERR
# RUN: not llvm-mc %s -triple=mips -mcpu=mips32r2 -mattr=+fp64,+nooddspreg \
# RUN:   2>&1 | FileCheck %s --check-prefix=ERR

# With 32-bit FPRs, the odd FPRs hold the upper halves of doubles. Like GNU as,
# -mno-odd-spreg still allows them in single-precision loads, stores and moves
# between a GPR and an FPR, but not in arithmetic. With FPXX or 64-bit FPRs it
# allows none of them.

        .module nooddspreg

        mtc1    $4, $f1
# CHECK: mtc1 $4, $f1          # encoding: [0x44,0x84,0x08,0x00]
# ERR: :[[@LINE-2]]:21: error: -mno-odd-spreg prohibits the use of odd FPU registers
        mfc1    $4, $f3
# CHECK: mfc1 $4, $f3          # encoding: [0x44,0x04,0x18,0x00]
# ERR: :[[@LINE-2]]:21: error: -mno-odd-spreg prohibits the use of odd FPU registers
        lwc1    $f5, 0($4)
# CHECK: lwc1 $f5, 0($4)       # encoding: [0xc4,0x85,0x00,0x00]
# ERR: :[[@LINE-2]]:17: error: -mno-odd-spreg prohibits the use of odd FPU registers
        swc1    $f7, 4($4)
# CHECK: swc1 $f7, 4($4)       # encoding: [0xe4,0x87,0x00,0x04]
# ERR: :[[@LINE-2]]:17: error: -mno-odd-spreg prohibits the use of odd FPU registers
        li.s    $f9, 1.0
# CHECK: lui $1, 16256         # encoding: [0x3c,0x01,0x3f,0x80]
# CHECK: mtc1 $1, $f9          # encoding: [0x44,0x81,0x48,0x00]
# ERR: :[[@LINE-3]]:17: error: -mno-odd-spreg prohibits the use of odd FPU registers
