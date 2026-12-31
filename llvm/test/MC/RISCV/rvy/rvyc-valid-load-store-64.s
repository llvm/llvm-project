// RUN: llvm-mc --triple=riscv64 --mattr=+c,+zcb,-experimental-y --riscv-no-aliases --show-encoding --show-inst=compact < %s \
// RUN:   | FileCheck --check-prefixes=CHECK,CHECK-ASM -DY= %s
// RUN: llvm-mc --triple=riscv64 --mattr=+c,+zcb,+experimental-y --riscv-no-aliases --show-encoding --show-inst=compact < %s \
// RUN:   | FileCheck --check-prefixes=CHECK,CHECK-ASM -DY=_Y %s
// RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+c,+zcb,-experimental-y --riscv-add-build-attributes < %s \
// RUN:   | llvm-objdump -M no-aliases -d --no-print-imm-hex - | FileCheck %s
// RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+c,+zcb,+experimental-y --riscv-add-build-attributes < %s \
// RUN:   | llvm-objdump -M no-aliases -d --no-print-imm-hex - | FileCheck %s

/// Note: No c.lwu instruction in zcb
// CHECK:	c.ld	a0, 0(a1)
// CHECK-ASM-SAME: # encoding: [0x88,0x61], inst: C_LD(reg:X10, reg:X11[[Y]], imm:0)
c.ld a0, 0(a1)
// CHECK-NEXT:	c.sd	a0, 0(a1)
// CHECK-ASM-SAME: # encoding: [0x88,0xe1], inst: C_SD(reg:X10, reg:X11[[Y]], imm:0)
c.sd a0, 0(a1)
// CHECK-NEXT:	c.ldsp	a0, 16(sp)
// CHECK-ASM-SAME: # encoding: [0x42,0x65], inst: C_LDSP(reg:X10, reg:X2[[Y]], imm:16)
c.ldsp a0, 16(sp)
// CHECK-NEXT:	c.sdsp	a0, 16(sp)
// CHECK-ASM-SAME: # encoding: [0x2a,0xe8], inst: C_SDSP(reg:X10, reg:X2[[Y]], imm:16)
c.sdsp a0, 16(sp)

/// Check that compress patterns work as expected.

/// Note: No c.lwu instruction in zcb
// CHECK:	{{[[:space:]]}}lwu	a0, 0(a1)
// CHECK-ASM-SAME: # encoding: [0x03,0xe5,0x05,0x00], inst: LWU(reg:X10, reg:X11[[Y]], imm:0)
lwu a0, 0(a1)
// CHECK-NEXT:	c.ld	a0, 0(a1)
// CHECK-ASM-SAME: # encoding: [0x88,0x61], inst: C_LD(reg:X10, reg:X11[[Y]], imm:0)
ld a0, 0(a1)
// CHECK-NEXT:	c.sd	a0, 0(a1)
// CHECK-ASM-SAME: # encoding: [0x88,0xe1], inst: C_SD(reg:X10, reg:X11[[Y]], imm:0)
sd a0, 0(a1)
// CHECK-NEXT:	c.ldsp	a0, 16(sp)
// CHECK-ASM-SAME: # encoding: [0x42,0x65], inst: C_LDSP(reg:X10, reg:X2[[Y]], imm:16)
ld a0, 16(sp)
// CHECK-NEXT:	c.sdsp	a0, 16(sp)
// CHECK-ASM-SAME: # encoding: [0x2a,0xe8], inst: C_SDSP(reg:X10, reg:X2[[Y]], imm:16)
sd a0, 16(sp)
