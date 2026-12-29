# REQUIRES: x86
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %s -o %t.o
# RUN: echo 'SECTIONS { .text : { *(.text.func) *(.text.*) } }' > %t.lds
# RUN: not ld.lld --entry=func --gc-sections --icf=all -T %t.lds %t.o -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error:

## Check we are able to find a function symbol that encloses
## a given location when reporting error messages.
# CHECK: error: {{.*}}.o:(function func: .text.func+0x3): relocation R_X86_64_32S out of range: -281474976710656 is not in [-2147483648, 2147483647]; references 'func'
# CHECK-NEXT: >>> defined in {{.*}}.o
# CHECK-EMPTY:

# This mergeable section will be garbage collected. We had a crash issue in that case. Test it.
.section .rodata.str1,"aMS",@progbits,1
.asciz "a"

## .text.f2 is folded into .text.f1. It must not be reported as the location.
.section .text.f1,"axR",@progbits
.space 8
.section .text.f2,"axR",@progbits
.space 8

.section .text.func, "ax", %progbits
.globl func
.type func,@function
func:
  movq $func - 0x1000000000000, %rdx
.size func, .-func
