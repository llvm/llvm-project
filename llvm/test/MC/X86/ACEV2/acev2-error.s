// RUN: not llvm-mc -triple x86_64-unknown-unknown -mattr=+acev2 %s -o /dev/null 2>&1 | FileCheck %s
// RUN: not llvm-mc -triple i386-unknown-unknown -mattr=+acev2 %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NO32BIT

// The sources are ZMM registers only.
// CHECK: [[#@LINE+1]]:18: error: invalid operand for instruction
top8fmxnssps $0, %ymm2, %zmm1, %tmm0

// The destination is a tile register.
// CHECK: [[#@LINE+1]]:31: error: invalid operand for instruction
top4mxbuups $0, %zmm2, %zmm1, %zmm0

// The immediate is an 8-bit field.
// CHECK: [[#@LINE+1]]:14: error: invalid operand for instruction
top8fmxnuups $256, %zmm2, %zmm1, %tmm0

// Test 32-bit mode rejection (ACEV2 is 64-bit only)
// NO32BIT: [[#@LINE+1]]:1: error: instruction requires: 64-bit mode
top4mxbsups $0, %zmm2, %zmm1, %tmm0

// NO32BIT: [[#@LINE+1]]:1: error: instruction requires: 64-bit mode
top8fmxbf4ps $64, %zmm2, %zmm1, %tmm0
