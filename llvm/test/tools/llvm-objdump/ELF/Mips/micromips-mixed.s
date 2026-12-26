## microMIPS and MIPS32 functions can be in the same object. llvm-mc sets
## EF_MIPS_MICROMIPS for such an object, which made llvm-objdump decode all of
## it as microMIPS. Like GNU objdump, pick the instruction set for each symbol
## from STO_MIPS_MICROMIPS.

# RUN: llvm-mc -triple=mips-linux-gnu -filetype=obj %s -o %t.eb.o
# RUN: llvm-objdump -d --no-show-raw-insn %t.eb.o | FileCheck %s
# RUN: llvm-mc -triple=mipsel-linux-gnu -filetype=obj %s -o %t.el.o
# RUN: llvm-objdump -d --no-show-raw-insn %t.el.o | FileCheck %s

# CHECK:      <m32>:
# CHECK-NEXT:   0: jr $ra
# CHECK-NEXT:   4: addiu $2, $zero, 0x1
# CHECK-EMPTY:
# CHECK-NEXT: <mm>:
# CHECK-NEXT:   8: jrc $ra
# CHECK-NEXT:   a: addiu $2, $zero, 0x2
# CHECK-EMPTY:
# CHECK-NEXT: <local_mm>:
# CHECK-NEXT:   e: addiu $3, $zero, 0x3
# CHECK-NEXT:  12: jrc $ra
# CHECK-EMPTY:
# CHECK-NEXT: <m32b>:
# CHECK-NEXT:  14: jr $ra
# CHECK-NEXT:  18: addiu $2, $zero, 0x3

## --mattr=+micromips or --mattr=-micromips picks one instruction set for all
## code.
# RUN: llvm-objdump -d --no-show-raw-insn --mattr=-micromips %t.eb.o \
# RUN:   | FileCheck %s --check-prefix=NOMM
# RUN: llvm-objdump -d --no-show-raw-insn --mattr=+micromips %t.eb.o \
# RUN:   | FileCheck %s --check-prefix=ALLMM

# NOMM:      <mm>:
# NOMM-NEXT:   8: <unknown>
# ALLMM:     <m32>:
# ALLMM-NEXT:  0: <unknown>

	.set	noreorder
	.text
	.globl	m32
	.type	m32,@function
m32:
	jr	$ra
	addiu	$2, $zero, 1

	.set	micromips
	.globl	mm
	.type	mm,@function
mm:
	jrc	$ra
	addiu	$2, $zero, 2
local_mm:
	addiu	$3, $zero, 3
	jrc	$ra

	.set	nomicromips
	.globl	m32b
	.type	m32b,@function
m32b:
	jr	$ra
	addiu	$2, $zero, 3
