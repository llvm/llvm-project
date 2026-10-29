# RUN: llvm-mc -triple=nanomips-elf -show-encoding %s \
# RUN:   | FileCheck --check-prefix=FIXUP %s
# RUN: llvm-mc -triple=nanomips-elf -filetype=obj %s -o - \
# RUN:   | llvm-objdump -dr --triple=nanomips-elf - \
# RUN:   | FileCheck --check-prefix=DISAS %s

# Instruction relocations. The fixup bits, the bytes, the instruction forms
# and the relocation types and addends.
# - %lo selects the u12 forms (R_NANOMIPS_LO12).
# - %gp_rel selects the 32-bit GP forms (GPREL19_S2, GPREL18, GPREL17_S1).
# - %pcrel_hi of a constant is relocated against *ABS*.

	.text

	lui	$a2, %hi(foo)
# FIXUP: lui $a2, %hi(foo) # encoding: [0b110AAAAA,0xe0,A,A]
# FIXUP-NEXT: fixup A - offset: 0, value: %hi(foo), kind: fixup_NANOMIPS_HI20
# DISAS: 0: c0 e0 00 00 lui $a2, %hi(0x0)
# DISAS-NEXT: 00000000: R_NANOMIPS_HI20 foo
	lui	$a2, %hi(foo+0x1000)
# FIXUP: lui $a2, %hi(foo+4096) # encoding: [0b110AAAAA,0xe0,A,A]
# FIXUP-NEXT: fixup A - offset: 0, value: %hi(foo+4096), kind: fixup_NANOMIPS_HI20
# DISAS: 4: c0 e0 00 00 lui $a2, %hi(0x0)
# DISAS-NEXT: 00000004: R_NANOMIPS_HI20 foo+0x1000
	addiu	$a2, $a2, %lo(foo)
# FIXUP: addiu $a2, $a2, %lo(foo) # encoding: [0xc6,0x00,A,0b0000AAAA]
# FIXUP-NEXT: fixup A - offset: 0, value: %lo(foo), kind: fixup_NANOMIPS_LO12
# DISAS: 8: c6 00 00 00 addiu $a2, $a2, 0x0
# DISAS-NEXT: 00000008: R_NANOMIPS_LO12 foo
	addiu	$a2, $a2, %pcrel_lo(foo)
# FIXUP: addiu $a2, $a2, %lo(foo) # encoding: [0xc6,0x00,A,0b0000AAAA]
# FIXUP-NEXT: fixup A - offset: 0, value: %lo(foo), kind: fixup_NANOMIPS_LO12
# DISAS: c: c6 00 00 00 addiu $a2, $a2, 0x0
# DISAS-NEXT: 0000000c: R_NANOMIPS_LO12 foo
	lw	$a0, %lo(foo)($s3)
# FIXUP: lw $a0, %lo(foo)($s3) # encoding: [0x93,0x84,A,0b1000AAAA]
# FIXUP-NEXT: fixup A - offset: 0, value: %lo(foo), kind: fixup_NANOMIPS_LO12
# DISAS: 10: 93 84 00 80 lw $a0, 0x0($s3)
# DISAS-NEXT: 00000010: R_NANOMIPS_LO12 foo
	lw	$a0, %lo(foo)($a1)
# FIXUP: lw $a0, %lo(foo)($a1) # encoding: [0x85,0x84,A,0b1000AAAA]
# FIXUP-NEXT: fixup A - offset: 0, value: %lo(foo), kind: fixup_NANOMIPS_LO12
# DISAS: 14: 85 84 00 80 lw $a0, 0x0($a1)
# DISAS-NEXT: 00000014: R_NANOMIPS_LO12 foo
	lw	$a0, %lo(foo)($gp)
# FIXUP: lw $a0, %lo(foo)($gp) # encoding: [0x9c,0x84,A,0b1000AAAA]
# FIXUP-NEXT: fixup A - offset: 0, value: %lo(foo), kind: fixup_NANOMIPS_LO12
# DISAS: 18: 9c 84 00 80 lw $a0, 0x0($gp)
# DISAS-NEXT: 00000018: R_NANOMIPS_LO12 foo
	sw	$a0, %lo(foo+8)($s3)
# FIXUP: sw $a0, %lo(foo+8)($s3) # encoding: [0x93,0x84,A,0b1001AAAA]
# FIXUP-NEXT: fixup A - offset: 0, value: %lo(foo+8), kind: fixup_NANOMIPS_LO12
# DISAS: 1c: 93 84 00 90 sw $a0, 0x0($s3)
# DISAS-NEXT: 0000001c: R_NANOMIPS_LO12 foo+0x8
	lb	$a0, %lo(foo)($s3)
# FIXUP: lb $a0, %lo(foo)($s3) # encoding: [0x93,0x84,A,0b0000AAAA]
# FIXUP-NEXT: fixup A - offset: 0, value: %lo(foo), kind: fixup_NANOMIPS_LO12
# DISAS: 20: 93 84 00 00 lb $a0, 0x0($s3)
# DISAS-NEXT: 00000020: R_NANOMIPS_LO12 foo
	lbu	$a0, %lo(foo)($s3)
# FIXUP: lbu $a0, %lo(foo)($s3) # encoding: [0x93,0x84,A,0b0010AAAA]
# FIXUP-NEXT: fixup A - offset: 0, value: %lo(foo), kind: fixup_NANOMIPS_LO12
# DISAS: 24: 93 84 00 20 lbu $a0, 0x0($s3)
# DISAS-NEXT: 00000024: R_NANOMIPS_LO12 foo
	sb	$a0, %lo(foo)($s3)
# FIXUP: sb $a0, %lo(foo)($s3) # encoding: [0x93,0x84,A,0b0001AAAA]
# FIXUP-NEXT: fixup A - offset: 0, value: %lo(foo), kind: fixup_NANOMIPS_LO12
# DISAS: 28: 93 84 00 10 sb $a0, 0x0($s3)
# DISAS-NEXT: 00000028: R_NANOMIPS_LO12 foo
	lh	$a0, %lo(foo)($s3)
# FIXUP: lh $a0, %lo(foo)($s3) # encoding: [0x93,0x84,A,0b0100AAAA]
# FIXUP-NEXT: fixup A - offset: 0, value: %lo(foo), kind: fixup_NANOMIPS_LO12
# DISAS: 2c: 93 84 00 40 lh $a0, 0x0($s3)
# DISAS-NEXT: 0000002c: R_NANOMIPS_LO12 foo
	lhu	$a0, %lo(foo)($s3)
# FIXUP: lhu $a0, %lo(foo)($s3) # encoding: [0x93,0x84,A,0b0110AAAA]
# FIXUP-NEXT: fixup A - offset: 0, value: %lo(foo), kind: fixup_NANOMIPS_LO12
# DISAS: 30: 93 84 00 60 lhu $a0, 0x0($s3)
# DISAS-NEXT: 00000030: R_NANOMIPS_LO12 foo
	sh	$a0, %lo(foo)($s3)
# FIXUP: sh $a0, %lo(foo)($s3) # encoding: [0x93,0x84,A,0b0101AAAA]
# FIXUP-NEXT: fixup A - offset: 0, value: %lo(foo), kind: fixup_NANOMIPS_LO12
# DISAS: 34: 93 84 00 50 sh $a0, 0x0($s3)
# DISAS-NEXT: 00000034: R_NANOMIPS_LO12 foo
	pref	1, %lo(foo)($s3)
# FIXUP: pref 1, %lo(foo)($s3) # encoding: [0x33,0x84,A,0b0011AAAA]
# FIXUP-NEXT: fixup A - offset: 0, value: %lo(foo), kind: fixup_NANOMIPS_LO12
# DISAS: 38: 33 84 00 30 pref 0x1, 0x0($s3)
# DISAS-NEXT: 00000038: R_NANOMIPS_LO12 foo
	synci	%lo(foo)($s3)
# FIXUP: synci %lo(foo)($s3) # encoding: [0xf3,0x87,A,0b0011AAAA]
# FIXUP-NEXT: fixup A - offset: 0, value: %lo(foo), kind: fixup_NANOMIPS_LO12
# DISAS: 3c: f3 87 00 30 synci 0x0($s3)
# DISAS-NEXT: 0000003c: R_NANOMIPS_LO12 foo
	lw	$a0, %gp_rel(foo)($gp)
# FIXUP: lw $a0, %gp_rel(foo)($gp) # encoding: [0b10000AAA,0x40,0x02'A',A]
# FIXUP-NEXT: fixup A - offset: 0, value: %gp_rel(foo), kind: fixup_NANOMIPS_GPREL19_S2
# DISAS: 40: 80 40 02 00 lw $a0, 0x0($gp)
# DISAS-NEXT: 00000040: R_NANOMIPS_GPREL19_S2 foo
	sw	$a0, %gp_rel(foo+4)($gp)
# FIXUP: sw $a0, %gp_rel(foo+4)($gp) # encoding: [0b10000AAA,0x40,0x03'A',A]
# FIXUP-NEXT: fixup A - offset: 0, value: %gp_rel(foo+4), kind: fixup_NANOMIPS_GPREL19_S2
# DISAS: 44: 80 40 03 00 sw $a0, 0x0($gp)
# DISAS-NEXT: 00000044: R_NANOMIPS_GPREL19_S2 foo+0x4
	lb	$a0, %gp_rel(foo)($gp)
# FIXUP: lb $a0, %gp_rel(foo)($gp) # encoding: [0b100000AA,0x44,A,A]
# FIXUP-NEXT: fixup A - offset: 0, value: %gp_rel(foo), kind: fixup_NANOMIPS_GPREL18
# DISAS: 48: 80 44 00 00 lb $a0, 0x0($gp)
# DISAS-NEXT: 00000048: R_NANOMIPS_GPREL18 foo
	lbu	$a0, %gp_rel(foo)($gp)
# FIXUP: lbu $a0, %gp_rel(foo)($gp) # encoding: [0b100010AA,0x44,A,A]
# FIXUP-NEXT: fixup A - offset: 0, value: %gp_rel(foo), kind: fixup_NANOMIPS_GPREL18
# DISAS: 4c: 88 44 00 00 lbu $a0, 0x0($gp)
# DISAS-NEXT: 0000004c: R_NANOMIPS_GPREL18 foo
	sb	$a0, %gp_rel(foo)($gp)
# FIXUP: sb $a0, %gp_rel(foo)($gp) # encoding: [0b100001AA,0x44,A,A]
# FIXUP-NEXT: fixup A - offset: 0, value: %gp_rel(foo), kind: fixup_NANOMIPS_GPREL18
# DISAS: 50: 84 44 00 00 sb $a0, 0x0($gp)
# DISAS-NEXT: 00000050: R_NANOMIPS_GPREL18 foo
	lh	$a0, %gp_rel(foo)($gp)
# FIXUP: lh $a0, %gp_rel(foo)($gp) # encoding: [0b1001000A,0x44,A,A]
# FIXUP-NEXT: fixup A - offset: 0, value: %gp_rel(foo), kind: fixup_NANOMIPS_GPREL17_S1
# DISAS: 54: 90 44 00 00 lh $a0, 0x0($gp)
# DISAS-NEXT: 00000054: R_NANOMIPS_GPREL17_S1 foo
	lhu	$a0, %gp_rel(foo)($gp)
# FIXUP: lhu $a0, %gp_rel(foo)($gp) # encoding: [0b1001000A,0x44,0x01'A',A]
# FIXUP-NEXT: fixup A - offset: 0, value: %gp_rel(foo), kind: fixup_NANOMIPS_GPREL17_S1
# DISAS: 58: 90 44 01 00 lhu $a0, 0x0($gp)
# DISAS-NEXT: 00000058: R_NANOMIPS_GPREL17_S1 foo
	sh	$a0, %gp_rel(foo)($gp)
# FIXUP: sh $a0, %gp_rel(foo)($gp) # encoding: [0b1001010A,0x44,A,A]
# FIXUP-NEXT: fixup A - offset: 0, value: %gp_rel(foo), kind: fixup_NANOMIPS_GPREL17_S1
# DISAS: 5c: 94 44 00 00 sh $a0, 0x0($gp)
# DISAS-NEXT: 0000005c: R_NANOMIPS_GPREL17_S1 foo
	aluipc	$a2, %pcrel_hi(foo)
# FIXUP: aluipc $a2, %pcrel_hi(foo) # encoding: [0b1100AAAA,0xe0,0x02'A',A]
# FIXUP-NEXT: fixup A - offset: 0, value: %pcrel_hi(foo), kind: fixup_NANOMIPS_PC_HI20
# DISAS: 60: c0 e0 02 00 aluipc $a2, %pcrel_hi(0x64) <.text+0x64>
# DISAS-NEXT: 00000060: R_NANOMIPS_PC_HI20 foo
	aluipc	$a2, %pcrel_hi(0x80000086)
# FIXUP: aluipc $a2, %pcrel_hi(0x80000086) # encoding: [0b1100AAAA,0xe0,0x02'A',A]
# FIXUP-NEXT: fixup A - offset: 0, value: %pcrel_hi(0x80000086), kind: fixup_NANOMIPS_PC_HI20
# DISAS: 64: c0 e0 02 00 aluipc $a2, %pcrel_hi(0x68) <.text+0x68>
# DISAS-NEXT: 00000064: R_NANOMIPS_PC_HI20 *ABS*-0x7fffff7a
