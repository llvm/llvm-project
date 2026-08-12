# Instructions that are invalid
#
# RUN: not llvm-mc -triple=nanomips-elf %s 2>&1 | FileCheck %s

	.text
	# Memory offsets must be constants until nanoMIPS relocations exist.
	lw	$a0, foo($s3)		# CHECK: :[[@LINE]]:10: error: expected memory with constant offset
	lw	$a0, foo		# CHECK: :[[@LINE]]:10: error: expected memory with constant offset
	lw	$a0, foo+4($s3)		# CHECK: :[[@LINE]]:10: error: expected memory with constant offset
	lw	$a0, %lo(foo)($s3)	# CHECK: :[[@LINE]]:10: error: expected memory with constant offset
	lw	$a0, %hi(foo)($s3)	# CHECK: :[[@LINE]]:10: error: expected memory with constant offset
	lw	$a0, %got(foo)($s3)	# CHECK: :[[@LINE]]:10: error: expected memory with constant offset
	lw	$a0, %lo(0x1234)($s3)	# CHECK: :[[@LINE]]:10: error: expected memory with constant offset
	lw	$a0, foo($a1)		# CHECK: :[[@LINE]]:10: error: expected memory with constant offset
	lw	$a4, foo($a5)		# CHECK: :[[@LINE]]:10: error: expected memory with constant offset
	lw	$a0, foo($sp)		# CHECK: :[[@LINE]]:10: error: expected memory with constant offset
	lw	$a0, foo($gp)		# CHECK: :[[@LINE]]:10: error: expected memory with constant offset
	lw	$a0, %gp_rel(foo)($gp)	# CHECK: :[[@LINE]]:10: error: expected memory with constant offset
	sw	$a0, foo($s3)		# CHECK: :[[@LINE]]:10: error: expected memory with constant offset
	sw	$a0, %lo(foo)($s3)	# CHECK: :[[@LINE]]:10: error: expected memory with constant offset
	sw	$a0, %gp_rel(foo)($gp)	# CHECK: :[[@LINE]]:10: error: expected memory with constant offset
	lb	$a0, %lo(foo)($s3)	# CHECK: :[[@LINE]]:10: error: expected memory with constant offset
	lb	$a0, %gp_rel(foo)($gp)	# CHECK: :[[@LINE]]:10: error: expected memory with constant offset
	lbu	$a0, foo($s3)		# CHECK: :[[@LINE]]:11: error: expected memory with constant offset
	lbu	$a0, %gp_rel(foo)($gp)	# CHECK: :[[@LINE]]:11: error: expected memory with constant offset
	sb	$a0, %lo(foo)($s3)	# CHECK: :[[@LINE]]:10: error: expected memory with constant offset
	sb	$a0, %gp_rel(foo)($gp)	# CHECK: :[[@LINE]]:10: error: expected memory with constant offset
	lh	$a0, %lo(foo)($s3)	# CHECK: :[[@LINE]]:10: error: expected memory with constant offset
	lh	$a0, %gp_rel(foo)($gp)	# CHECK: :[[@LINE]]:10: error: expected memory with constant offset
	lhu	$a0, foo($s3)		# CHECK: :[[@LINE]]:11: error: expected memory with constant offset
	lhu	$a0, %gp_rel(foo)($gp)	# CHECK: :[[@LINE]]:11: error: expected memory with constant offset
	sh	$a0, %lo(foo)($s3)	# CHECK: :[[@LINE]]:10: error: expected memory with constant offset
	sh	$a0, %gp_rel(foo)($gp)	# CHECK: :[[@LINE]]:10: error: expected memory with constant offset
	cache	1, foo($s3)		# CHECK: :[[@LINE]]:11: error: expected memory with constant offset
	pref	1, %lo(foo)($s3)	# CHECK: :[[@LINE]]:10: error: expected memory with constant offset
	synci	foo($s3)		# CHECK: :[[@LINE]]:8: error: expected memory with constant offset
	lwm	$a0, foo($s3), 2	# CHECK: :[[@LINE]]:11: error: expected memory with constant offset
	swm	$a0, %lo(foo)($s3), 2	# CHECK: :[[@LINE]]:11: error: expected memory with constant offset
	ualwm	$a0, foo($s3), 2	# CHECK: :[[@LINE]]:13: error: expected memory with constant offset
	uaswm	$a0, %lo(foo)($s3), 2	# CHECK: :[[@LINE]]:13: error: expected memory with constant offset
	ualw	$a0, foo($s3)		# CHECK: :[[@LINE]]:12: error: expected memory with constant offset
	uasw	$a0, %lo(foo)($s3)	# CHECK: :[[@LINE]]:12: error: expected memory with constant offset
	ualh	$a0, foo($s3)		# CHECK: :[[@LINE]]:12: error: expected memory with constant offset
	uash	$a0, %lo(foo)($s3)	# CHECK: :[[@LINE]]:12: error: expected memory with constant offset
	ll	$a0, foo($s3)		# CHECK: :[[@LINE]]:10: error: expected memory with constant offset
	sc	$a0, %lo(foo)($s3)	# CHECK: :[[@LINE]]:10: error: expected memory with constant offset
	llwp	$a0, $a1, foo($s2)	# CHECK: :[[@LINE]]:17: error: expected memory with zero offset
	scwp	$a0, $a1, %lo(foo)($s2)	# CHECK: :[[@LINE]]:17: error: expected memory with zero offset

	# Out-of-range and misaligned constant offsets.
	# FIXME: The error should point at the offset, as for the other forms.
	lw	$a0, 4096($s3)		# CHECK: :[[@LINE]]:15: error: invalid operand for instruction
	lw	$a0, -257($s3)		# CHECK: :[[@LINE]]:10: error: expected memory with 9-bit signed offset
	pref	1, 4096($s3)		# CHECK: :[[@LINE]]:10: error: expected memory with 9-bit signed offset
	synci	-257($s3)		# CHECK: :[[@LINE]]:8: error: expected memory with 9-bit signed offset
	cache	1, 256($s3)		# CHECK: :[[@LINE]]:11: error: expected memory with 9-bit signed offset
	lwm	$a0, 256($s3), 2	# CHECK: :[[@LINE]]:11: error: expected memory with 9-bit signed offset
	swm	$a0, -257($s3), 2	# CHECK: :[[@LINE]]:11: error: expected memory with 9-bit signed offset
	ualw	$a0, 256($s3)		# CHECK: :[[@LINE]]:12: error: expected memory with 9-bit signed offset
	uash	$a0, -257($s3)		# CHECK: :[[@LINE]]:12: error: expected memory with 9-bit signed offset
	ll	$a0, 2($s3)		# CHECK: :[[@LINE]]:10: error: expected both 9-bit signed immediate and multiple of 4
	ll	$a0, 256($s3)		# CHECK: :[[@LINE]]:10: error: expected both 9-bit signed immediate and multiple of 4
	sc	$a0, -260($s3)		# CHECK: :[[@LINE]]:10: error: expected both 9-bit signed immediate and multiple of 4
	ll	$a4, 66($s3)		# CHECK: :[[@LINE]]:10: error: expected both 9-bit signed immediate and multiple of 4
	sc	$a2, -6($s4)		# CHECK: :[[@LINE]]:10: error: expected both 9-bit signed immediate and multiple of 4
	ll	$a4, 33($s3)		# CHECK: :[[@LINE]]:10: error: expected both 9-bit signed immediate and multiple of 4
	sc	$a2, -1($s4)		# CHECK: :[[@LINE]]:10: error: expected both 9-bit signed immediate and multiple of 4
	lbu	$s0, 262144($gp)	# CHECK: :[[@LINE]]:11: error: expected memory with 9-bit signed offset
	lh	$a0, 262143($gp)	# CHECK: :[[@LINE]]:10: error: expected memory with 9-bit signed offset
	lw	$a0, 2097150($gp)	# CHECK: :[[@LINE]]:10: error: expected memory with 9-bit signed offset
	lw	$a0, 2097152($gp)	# CHECK: :[[@LINE]]:10: error: expected memory with 9-bit signed offset
	llwp	$a0, $a1, 4($s2)	# CHECK: :[[@LINE]]:17: error: expected memory with zero offset
	scwp	$a0, $a1, -4($s2)	# CHECK: :[[@LINE]]:17: error: expected memory with zero offset
	aluipc	$a2, 0x100000		# CHECK: :[[@LINE]]:14: error: invalid operand for instruction
	aluipc	$a2, -524289		# CHECK: :[[@LINE]]:14: error: invalid operand for instruction
