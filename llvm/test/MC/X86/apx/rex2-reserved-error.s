# RUN: not llvm-mc -triple x86_64 %s -o /dev/null 2>&1 | FileCheck %s

## REX2 is reserved (#UD) for some legacy opcodes.

.intel_syntax noprefix

## Map 0, row E: direct jmp/call. These must not fall back to the
## indirect FF /4 and FF /2 forms.
# CHECK: [[#@LINE+1]]:8: error: REX2 prefix is not allowed on this instruction
{rex2} jmp _start
# CHECK: [[#@LINE+1]]:8: error: REX2 prefix is not allowed on this instruction
{rex2} call _start
## Map 0, row 7: short jcc
# CHECK: [[#@LINE+1]]:8: error: REX2 prefix is not allowed on this instruction
{rex2} je _start
## Map 0, row E: loop, in
# CHECK: [[#@LINE+1]]:8: error: REX2 prefix is not allowed on this instruction
{rex2} loop _start
# CHECK: [[#@LINE+1]]:8: error: REX2 prefix is not allowed on this instruction
{rex2} in al, dx
## Map 0, row A: string instructions and test with an immediate
# CHECK: [[#@LINE+1]]:8: error: REX2 prefix is not allowed on this instruction
{rex2} movsb
# CHECK: [[#@LINE+1]]:8: error: REX2 prefix is not allowed on this instruction
{rex2} test al, 1
## Map 1, row 3
# CHECK: [[#@LINE+1]]:8: error: REX2 prefix is not allowed on this instruction
{rex2} rdtsc
## XSAVE*/XRSTOR*
# CHECK: [[#@LINE+1]]:8: error: REX2 prefix is not allowed on this instruction
{rex2} xsave [rax]

## AT&T syntax: the direct forms are rejected.
.att_syntax
# CHECK: [[#@LINE+1]]:8: error: REX2 prefix is not allowed on this instruction
{rex2} jmp _start
# CHECK: [[#@LINE+1]]:8: error: REX2 prefix is not allowed on this instruction
{rex2} call _start

_start:
