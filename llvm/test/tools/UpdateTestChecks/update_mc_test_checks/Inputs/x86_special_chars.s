// RUN: llvm-mc -triple=x86_64 -show-encoding %s | FileCheck %s
movl $1, %eax
.asciz "a\\b $1"
