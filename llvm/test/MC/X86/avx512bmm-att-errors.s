// RUN: not llvm-mc %s -triple x86_64-unknown-unknown --show-encoding -o /dev/null 2>&1 | FileCheck --check-prefix=ERR %s

// Masked and broadcast forms are not supported for these insns.

// ERR: invalid operand for instruction
vbmacor16x16x16 %ymm4, %ymm5, %ymm6{%k1}

// ERR: invalid operand for instruction
vbmacor16x16x16 %zmm4, %zmm5, %zmm6{%k1}{z}

// ERR: invalid operand for instruction
vbmacxor16x16x16 (%rax){1to16}, %ymm5, %ymm6

// ERR: invalid operand for instruction
vbmacxor16x16x16 (%rax){1to32}, %zmm5, %zmm6
