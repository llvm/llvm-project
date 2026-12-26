# RUN: llvm-mc -triple=x86_64 -show-encoding %s | FileCheck %s

## Mnemonics are case-insensitive. Check that this also holds for a mnemonic
## or a second prefix that follows a lock/rep/notrack prefix or a {...}
## pseudo prefix.

# CHECK: lock incl (%rax) # encoding: [0xf0,0xff,0x00]
lock INCL (%rax)
# CHECK: lock incl (%rax) # encoding: [0xf0,0xff,0x00]
LOCK IncL (%rax)
# CHECK: rep movsb (%rsi), %es:(%rdi) # encoding: [0xf3,0xa4]
rep MOVSB
# CHECK: notrack jmpq *%rax # encoding: [0x3e,0xff,0xe0]
notrack JMPQ *%rax
# CHECK: lock repne incl (%rax) # encoding: [0xf2,0xf0,0xff,0x00]
lock REPNE incl (%rax)
# CHECK: {vex3} vaddps %xmm2, %xmm1, %xmm0 # encoding: [0xc4,0xe1,0x70,0x58,0xc2]
{vex3} VADDPS %xmm2, %xmm1, %xmm0

.intel_syntax noprefix

# CHECK: lock incl (%rax) # encoding: [0xf0,0xff,0x00]
lock INC dword ptr [rax]
# CHECK: rep movsb (%rsi), %es:(%rdi) # encoding: [0xf3,0xa4]
REP MOVSB
# CHECK: notrack jmpq *%rax # encoding: [0x3e,0xff,0xe0]
notrack JMP rax
# CHECK: lock repne incl (%rax) # encoding: [0xf2,0xf0,0xff,0x00]
LOCK REPNE INC dword ptr [rax]
# CHECK: {vex} vpdpbusd %xmm2, %xmm1, %xmm0 # encoding: [0xc4,0xe2,0x71,0x50,0xc2]
{vex} VPDPBUSD xmm0, xmm1, xmm2
# CHECK: {evex} vaddps %xmm2, %xmm1, %xmm0 # encoding: [0x62,0xf1,0x74,0x08,0x58,0xc2]
{evex} VADDPS xmm0, xmm1, xmm2
