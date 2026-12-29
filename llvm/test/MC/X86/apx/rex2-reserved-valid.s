# RUN: llvm-mc -triple x86_64 -show-encoding %s | FileCheck %s

## REX2 stays allowed on opcodes outside the reserved rows.

.intel_syntax noprefix

## Map 0, row 8 (row 8 is only reserved in map 1).
# CHECK: movq %rbx, %rax
# CHECK-SAME: encoding: [0xd5,0x08,0x89,0xd8]
{rex2} mov rax, rbx
## Map 1, row A (row A is only reserved in map 0).
# CHECK: imulq %rbx, %rax
# CHECK-SAME: encoding: [0xd5,0x88,0xaf,0xc3]
{rex2} imul rax, rbx
## Explicit indirect jumps (FF /4) stay allowed.
# CHECK: jmpq *%rax
# CHECK-SAME: encoding: [0xd5,0x00,0xff,0xe0]
{rex2} jmp rax
# CHECK: jmpq *(%rax)
# CHECK-SAME: encoding: [0xd5,0x00,0xff,0x20]
{rex2} jmp qword ptr [rax]
## The exception: REX2 + A1 is JMPABS.
# CHECK: jmpabs $4660
# CHECK-SAME: encoding: [0xd5,0x00,0xa1,0x34,0x12,0x00,0x00,0x00,0x00,0x00,0x00]
jmpabs 0x1234

.att_syntax
## AT&T explicit indirect jump through memory.
# CHECK: jmpq *_start
# CHECK-SAME: encoding: [0xd5,0x00,0xff,0x24,0x25,A,A,A,A]
{rex2} jmp *_start

_start:
