# RUN: llvm-mc -triple=aarch64-unknown-linux-gnu -filetype=obj %s -o %t.o
# RUN: llvm-dwarfdump --debug-line %t.o | FileCheck %s

# CHECK: 0x0000000000000000 10 5 1 0 0 0 is_stmt
# CHECK: 0x0000000000000004 11 5 1 0 0 0 is_stmt

	.text
	.file	1 "a.c"
	.globl	f
f:
	.loc	1 10 5
	.pushsection	.data.mark,"aw"
	.quad	0
	.popsection
	nop
	.loc	1 11 5
	ret