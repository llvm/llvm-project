# RUN: llvm-mc -triple=x86_64-unknown-linux -filetype=obj -o %t.o %s
# RUN: llvm-jitlink -noexec -check %s %t.o

# Binary operators in check expressions all have the same precedence and are
# left-associative.

# jitlink-check: main + 8 - 8 = main
# jitlink-check: 8 - 4 - 2 = 2
# jitlink-check: 1 << 2 + 1 = 5

	.text
	.globl	main
main:
	retq
