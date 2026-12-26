// RUN: not llvm-mc -triple i386-unknown-unknown %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NO32BIT
// 32-bit mode rejection (64-bit only)
// NO32BIT: :[[#@LINE+1]]:1: error: instruction requires: 64-bit mode
top2phps %zmm1, %zmm0, %tmm0
