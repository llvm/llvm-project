# RUN: not llvm-mc %s -triple=mips -mcpu=mips1 2>&1 | FileCheck %s
# RUN: not llvm-mc %s -triple=mips -mcpu=mips32 -mattr=+nooddspreg 2>&1 \
# RUN:   | FileCheck %s

# -mno-odd-spreg with 32-bit FPRs still prohibits odd FPRs in arithmetic.

        .module nooddspreg

        add.s   $f1, $f2, $f4
# CHECK: :[[@LINE-1]]:17: error: -mno-odd-spreg prohibits the use of odd FPU registers
        cvt.s.w $f0, $f3
# CHECK: :[[@LINE-1]]:22: error: -mno-odd-spreg prohibits the use of odd FPU registers
        c.eq.s  $f5, $f2
# CHECK: :[[@LINE-1]]:17: error: -mno-odd-spreg prohibits the use of odd FPU registers
