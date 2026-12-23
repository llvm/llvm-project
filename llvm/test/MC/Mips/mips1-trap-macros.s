# RUN: llvm-mc %s -triple=mips -mcpu=mips1 -mattr=+use-tcc-in-div \
# RUN:   | FileCheck %s --check-prefix=MIPS1 \
# RUN:     --implicit-check-not=teq --implicit-check-not=tne
# RUN: llvm-mc %s -triple=mips -mcpu=mips2 -mattr=+use-tcc-in-div \
# RUN:   | FileCheck %s --check-prefix=MIPS2 --implicit-check-not=break

# MIPS I has no trap instructions, so the div, rem, mulo and mulou macros use
# break there even with use-tcc-in-div. The ISA in effect at each macro
# decides.

	.set	noreorder
	div	$4, $5, $6
# MIPS1:      bnez $6, $tmp0
# MIPS1-NEXT: nop
# MIPS1-NEXT: break 7
# MIPS1:      break 6
# MIPS2:      teq $6, $zero, 7
# MIPS2:      teq $5, $1, 6

	rem	$4, $5, $6
# MIPS1:      break 7
# MIPS1:      break 6
# MIPS2:      teq $6, $zero, 7
# MIPS2:      teq $5, $1, 6

	div	$4, $5, 0
# MIPS1:      break 7
# MIPS2:      teq $zero, $zero, 7

	mulo	$4, $5, $6
# MIPS1:      break 6
# MIPS2:      tne $4, $1, 6

	mulou	$4, $5, $6
# MIPS1:      break 6
# MIPS2:      tne $1, $zero, 6

	.set	mips2
	div	$4, $5, $6
# MIPS1:      teq $6, $zero, 7
# MIPS1:      teq $5, $1, 6
# MIPS2:      teq $6, $zero, 7
# MIPS2:      teq $5, $1, 6

	.set	mips1
	div	$4, $5, $6
# MIPS1:      break 7
# MIPS1:      break 6
# MIPS2:      break 7
# MIPS2:      break 6
