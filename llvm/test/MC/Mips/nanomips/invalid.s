# Instructions that are invalid
#
# RUN: not llvm-mc -triple=nanomips-elf %s 2>&1 | FileCheck %s

	.text
	# Memory offsets must be constants until nanoMIPS relocations exist.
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
	llwp	$a0, $a1, 4($s2)	# CHECK: :[[@LINE]]:17: error: expected memory with zero offset
	scwp	$a0, $a1, -4($s2)	# CHECK: :[[@LINE]]:17: error: expected memory with zero offset
