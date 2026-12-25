* RUN: llvm-mc -triple s390x-ibm-zos -show-encoding %s | FileCheck %s

* CHECK: * encoding: [0xe3,0x10,0b0000AAAA,A,A,0x71]
* CHECK: *   fixup A - offset: 2, value: FOO, kind: FK_390_S20Imm
* CHECK: lay	1,FOO
	lay	1,FOO@AD

* CHECK: * encoding: [0xe3,0x10,0b0000AAAA,A,A,0x71]
* CHECK: *   fixup A - offset: 2, value: FOO@QD, kind: FK_390_S20Imm
* CHECK: lay	1,FOO@QD
	lay	1,FOO@QD

* CHECK: * encoding: [0xe3,0x10,0b0000AAAA,A,A,0x71]
* CHECK: *   fixup A - offset: 2, value: FOO@RD, kind: FK_390_S20Imm
* CHECK: lay	1,FOO@RD
	lay	1,FOO@RD

* CHECK: * encoding: [0xe3,0x10,0b0000AAAA,A,A,0x71]
* CHECK: *   fixup A - offset: 2, value: FOO@VD, kind: FK_390_S20Imm
* CHECK: lay	1,FOO@VD
	lay	1,FOO@VD

* CHECK: * encoding: [0xe3,0x10,0b0000AAAA,A,A,0x71]
* CHECK: *   fixup A - offset: 2, value: FOO@JD, kind: FK_390_S20Imm
* CHECK: lay	1,FOO@JD
	lay	1,FOO@JD

* CHECK: * encoding: [0xe3,0x10,0b0000AAAA,A,A,0x71]
* CHECK: *   fixup A - offset: 2, value: FOO, kind: FK_390_S20Imm
* CHECK: lay	1,FOO
	lay	1,FOO

* CHECK: * encoding: [0xc0,0x84,A,A,A,A]
* CHECK: *   fixup A - offset: 2, value: FOO+2, kind: FK_390_PC32DBL
* CHECK: jle	FOO
	jle	FOO
