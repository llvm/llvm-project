// RUN: llvm-mc --triple=riscv32 --mattr=+zca,+zcb,+zcf,+zcd,+f,+d,+zfh,+experimental-zyhybrid --riscv-no-aliases --show-encoding --show-inst=compact < %s \
// RUN:   | FileCheck --check-prefixes=CHECK-ASM-AND-OBJ,CHECK-ASM,CHECK-INT,CHECK-INT-32,CHECK-INT-ASM-AND-OBJ,CHECK-INT-32-ASM-AND-OBJ -DY= %s
// RUN: llvm-mc --triple=riscv32 --mattr=+zca,+zcb,+zcd,+f,+d,+zfh,+experimental-y,+experimental-zcy --defsym=RVY=1 --riscv-no-aliases --show-encoding --show-inst=compact < %s \
// RUN:   | FileCheck --check-prefixes=CHECK-ASM-AND-OBJ,CHECK-ASM,CHECK-CAP,CHECK-CAP-32,CHECK-CAP-ASM-AND-OBJ,CHECK-CAP-32-ASM-AND-OBJ -DY=_Y %s
// RUN: llvm-mc --filetype=obj --triple=riscv32 --mattr=+zca,+zcb,+zcf,+zcd,+f,+d,+zfh,+experimental-zyhybrid --riscv-add-build-attributes < %s \
// RUN:   | llvm-objdump -M no-aliases -d --no-print-imm-hex - | FileCheck %s --check-prefixes=CHECK-ASM-AND-OBJ,CHECK-INT-32-ASM-AND-OBJ,CHECK-INT-ASM-AND-OBJ
// RUN: llvm-mc --filetype=obj --triple=riscv32 --mattr=+zca,+zcb,+zcd,+f,+d,+zfh,+experimental-y,+experimental-zcy --defsym=RVY=1 --riscv-add-build-attributes < %s \
// RUN:   | llvm-objdump -M no-aliases -d --no-print-imm-hex - | FileCheck %s --check-prefixes=CHECK-ASM-AND-OBJ,CHECK-CAP-32-ASM-AND-OBJ,CHECK-CAP-ASM-AND-OBJ

// RUN: llvm-mc --triple=riscv64 --mattr=+zca,+zcb,+zcd,+f,+d,+zfh,+experimental-zyhybrid --defsym=RV64=1 --riscv-no-aliases --show-encoding --show-inst=compact < %s \
// RUN:   | FileCheck --check-prefixes=CHECK-ASM-AND-OBJ,CHECK-ASM,CHECK-INT,CHECK-INT-64,CHECK-INT-64-ASM-AND-OBJ,CHECK-INT-ASM-AND-OBJ -DY= %s
// RUN: llvm-mc --triple=riscv64 --mattr=+zca,+zcb,+f,+d,+zfh,+experimental-y,+experimental-zcy --defsym=RVY=1 --defsym=RV64=1 --defsym=RV64_CAP=1 --riscv-no-aliases --show-encoding --show-inst=compact < %s \
// RUN:   | FileCheck --check-prefixes=CHECK-ASM-AND-OBJ,CHECK-ASM,CHECK-CAP,CHECK-CAP-64,CHECK-CAP-ASM-AND-OBJ,CHECK-CAP-64-ASM-AND-OBJ -DY=_Y %s
// RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+zca,+zcb,+zcd,+f,+d,+zfh,+experimental-zyhybrid --defsym=RV64=1 --riscv-add-build-attributes < %s \
// RUN:   | llvm-objdump -M no-aliases -d --no-print-imm-hex - | FileCheck %s --check-prefixes=CHECK-ASM-AND-OBJ,CHECK-INT-64-ASM-AND-OBJ,CHECK-INT-ASM-AND-OBJ
// RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+zca,+zcb,+f,+d,+zfh,+experimental-y,+experimental-zcy --defsym=RVY=1 --defsym=RV64=1 --defsym=RV64_CAP=1 --riscv-add-build-attributes < %s \
// RUN:   | llvm-objdump -M no-aliases -d --no-print-imm-hex - | FileCheck %s --check-prefixes=CHECK-ASM-AND-OBJ,CHECK-CAP-64-ASM-AND-OBJ,CHECK-CAP-ASM-AND-OBJ

c.lbu a0, 1(a1)
// CHECK-ASM-AND-OBJ: c.lbu	a0, 1(a1)
// CHECK-ASM-SAME: # encoding: [0xc8,0x81], inst: C_LBU(reg:X10, reg:X11[[Y]], imm:1)
c.lh a0, 2(a1)
// CHECK-ASM-AND-OBJ-NEXT: c.lh	a0, 2(a1)
// CHECK-ASM-SAME: # encoding: [0xe8,0x85], inst: C_LH(reg:X10, reg:X11[[Y]], imm:2)
c.lhu a0, 2(a1)
// CHECK-ASM-AND-OBJ-NEXT: c.lhu	a0, 2(a1)
// CHECK-ASM-SAME: # encoding: [0xa8,0x85], inst: C_LHU(reg:X10, reg:X11[[Y]], imm:2)
c.lw a0, 16(a1)
// CHECK-ASM-AND-OBJ-NEXT: c.lw	a0, 16(a1)
// CHECK-ASM-SAME: # encoding: [0x88,0x49], inst: C_LW(reg:X10, reg:X11[[Y]], imm:16)
c.sb a0, 1(a1)
// CHECK-ASM-AND-OBJ-NEXT: c.sb	a0, 1(a1)
// CHECK-ASM-SAME: # encoding: [0xc8,0x89], inst: C_SB(reg:X10, reg:X11[[Y]], imm:1)
c.sh a0, 2(a1)
// CHECK-ASM-AND-OBJ-NEXT: c.sh	a0, 2(a1)
// CHECK-ASM-SAME: # encoding: [0xa8,0x8d], inst: C_SH(reg:X10, reg:X11[[Y]], imm:2)
c.sw a0, 16(a1)
// CHECK-ASM-AND-OBJ-NEXT: c.sw	a0, 16(a1)
// CHECK-ASM-SAME: # encoding: [0x88,0xc9], inst: C_SW(reg:X10, reg:X11[[Y]], imm:16)
///
/// Compressed Floating Point load & store (RV32 and RV64)
///
.ifndef RV64
.ifndef RVY
c.flw fa5, 0(a0)
// CHECK-INT-32-ASM-AND-OBJ-NEXT: c.flw	fa5, 0(a0)
// CHECK-INT-32-SAME: # encoding: [0x1c,0x61], inst: C_FLW(reg:F15_F, reg:X10, imm:0)
c.fsw fa5, 0(a0)
// CHECK-INT-32-ASM-AND-OBJ-NEXT: c.fsw	fa5, 0(a0)
// CHECK-INT-32-SAME: # encoding: [0x1c,0xe1], inst: C_FSW(reg:F15_F, reg:X10, imm:0)
c.flwsp fa5, 0(sp)
// CHECK-INT-32-ASM-AND-OBJ-NEXT: c.flwsp	fa5, 0(sp)
// CHECK-INT-32-SAME: # encoding: [0x82,0x67], inst: C_FLWSP(reg:F15_F, reg:X2, imm:0)
c.fswsp fa5, 0(sp)
// CHECK-INT-32-ASM-AND-OBJ-NEXT: c.fswsp	fa5, 0(sp)
// CHECK-INT-32-SAME: # encoding: [0x3e,0xe0], inst: C_FSWSP(reg:F15_F, reg:X2, imm:0)
.endif
.endif
///
.ifndef RV64_CAP
c.fld fa5, 0(a0)
// CHECK-INT-ASM-AND-OBJ-NEXT: c.fld	fa5, 0(a0)
// CHECK-CAP-32-ASM-AND-OBJ-NEXT: c.fld	fa5, 0(a0)
// CHECK-INT-SAME: # encoding: [0x1c,0x21], inst: C_FLD(reg:F15_D, reg:X10, imm:0)
// CHECK-CAP-32-SAME: # encoding: [0x1c,0x21], inst: C_FLD(reg:F15_D, reg:X10_Y, imm:0)
c.fsd fa5, 0(a0)
// CHECK-INT-ASM-AND-OBJ-NEXT: c.fsd	fa5, 0(a0)
// CHECK-CAP-32-ASM-AND-OBJ-NEXT: c.fsd	fa5, 0(a0)
// CHECK-INT-SAME: # encoding: [0x1c,0xa1], inst: C_FSD(reg:F15_D, reg:X10, imm:0)
// CHECK-CAP-32-SAME: # encoding: [0x1c,0xa1], inst: C_FSD(reg:F15_D, reg:X10_Y, imm:0)
c.fldsp fa5, 0(sp)
// CHECK-INT-ASM-AND-OBJ-NEXT: c.fldsp	fa5, 0(sp)
// CHECK-CAP-32-ASM-AND-OBJ-NEXT: c.fldsp	fa5, 0(sp)
// CHECK-INT-SAME: # encoding: [0x82,0x27], inst: C_FLDSP(reg:F15_D, reg:X2, imm:0)
// CHECK-CAP-32-SAME: # encoding: [0x82,0x27], inst: C_FLDSP(reg:F15_D, reg:X2_Y, imm:0)
c.fsdsp fa5, 0(sp)
// CHECK-INT-ASM-AND-OBJ-NEXT: c.fsdsp	fa5, 0(sp)
// CHECK-CAP-32-ASM-AND-OBJ-NEXT: c.fsdsp	fa5, 0(sp)
// CHECK-INT-SAME: # encoding: [0x3e,0xa0], inst: C_FSDSP(reg:F15_D, reg:X2, imm:0)
// CHECK-CAP-32-SAME: # encoding: [0x3e,0xa0], inst: C_FSDSP(reg:F15_D, reg:X2_Y, imm:0)
.endif
///
/// Compressed Capability load & store (only in RVY mode)
///
.ifdef RVY
c.ly a0, 16(a1)
// CHECK-CAP-ASM-AND-OBJ-NEXT: c.ly	a0, 16(a1)
// CHECK-CAP-32-SAME: # encoding: [0x88,0x69], inst: C_LY_RV32(reg:X10_Y, reg:X11_Y, imm:16)
// CHECK-CAP-64-SAME: # encoding: [0x88,0x29], inst: C_LY_RV64(reg:X10_Y, reg:X11_Y, imm:16)
c.sy a0, 16(a1)
// CHECK-CAP-ASM-AND-OBJ-NEXT: c.sy	a0, 16(a1)
// CHECK-CAP-32-SAME: # encoding: [0x88,0xe9], inst: C_SY_RV32(reg:X10_Y, reg:X11_Y, imm:16)
// CHECK-CAP-64-SAME: # encoding: [0x88,0xa9], inst: C_SY_RV64(reg:X10_Y, reg:X11_Y, imm:16)
c.lysp a0, 16(sp)
// CHECK-CAP-ASM-AND-OBJ-NEXT: c.lysp a0, 16(sp)
// CHECK-CAP-32-SAME: # encoding: [0x42,0x65], inst: C_LYSP_RV32(reg:X10_Y, reg:X2_Y, imm:16)
// CHECK-CAP-64-SAME: # encoding: [0x42,0x25], inst: C_LYSP_RV64(reg:X10_Y, reg:X2_Y, imm:16)
c.sysp a0, 16(sp)
// CHECK-CAP-ASM-AND-OBJ-NEXT: c.sysp a0, 16(sp)
// CHECK-CAP-32-SAME: # encoding: [0x2a,0xe8], inst: C_SYSP_RV32(reg:X10_Y, reg:X2_Y, imm:16)
// CHECK-CAP-64-SAME: # encoding: [0x2a,0xa8], inst: C_SYSP_RV64(reg:X10_Y, reg:X2_Y, imm:16)
.endif
///
/// Check that the compress patterns work as expected:
///
lb a0, 16(a1)
/// There is no c.lbu, so the first one should not be compressed:
// CHECK-ASM-AND-OBJ: lb	a0, 16(a1)
// CHECK-ASM-SAME: # encoding: [0x03,0x85,0x05,0x01], inst: LB(reg:X10, reg:X11[[Y]], imm:16)
lbu a0, 1(a1)
// CHECK-ASM-AND-OBJ-NEXT: c.lbu	a0, 1(a1)
// CHECK-ASM-SAME: # encoding: [0xc8,0x81], inst: C_LBU(reg:X10, reg:X11[[Y]], imm:1)
lh a0, 2(a1)
// CHECK-ASM-AND-OBJ-NEXT: c.lh	a0, 2(a1)
// CHECK-ASM-SAME: # encoding: [0xe8,0x85], inst: C_LH(reg:X10, reg:X11[[Y]], imm:2)
lhu a0, 2(a1)
// CHECK-ASM-AND-OBJ-NEXT: c.lhu	a0, 2(a1)
// CHECK-ASM-SAME: # encoding: [0xa8,0x85], inst: C_LHU(reg:X10, reg:X11[[Y]], imm:2)
lw a0, 16(a1)
// CHECK-ASM-AND-OBJ-NEXT: c.lw	a0, 16(a1)
// CHECK-ASM-SAME: # encoding: [0x88,0x49], inst: C_LW(reg:X10, reg:X11[[Y]], imm:16)
sb a0, 1(a1)
// CHECK-ASM-AND-OBJ-NEXT: c.sb	a0, 1(a1)
// CHECK-ASM-SAME: # encoding: [0xc8,0x89], inst: C_SB(reg:X10, reg:X11[[Y]], imm:1)
sh a0, 2(a1)
// CHECK-ASM-AND-OBJ-NEXT: c.sh	a0, 2(a1)
// CHECK-ASM-SAME: # encoding: [0xa8,0x8d], inst: C_SH(reg:X10, reg:X11[[Y]], imm:2)
sw a0, 16(a1)
// CHECK-ASM-AND-OBJ-NEXT: c.sw	a0, 16(a1)
// CHECK-ASM-SAME: # encoding: [0x88,0xc9], inst: C_SW(reg:X10, reg:X11[[Y]], imm:16)
///
/// Capability load & store
///
ly a0, 16(a1)
// CHECK-CAP-ASM-AND-OBJ-NEXT: c.ly	a0, 16(a1)
// CHECK-INT-ASM-AND-OBJ-NEXT: ly	a0, 16(a1)
// CHECK-INT-SAME: # encoding: [0x7b,0x95,0x05,0x01], inst: LY(reg:X10_Y, reg:X11, imm:16)
// CHECK-CAP-32-SAME: # encoding: [0x88,0x69], inst: C_LY_RV32(reg:X10_Y, reg:X11_Y, imm:16)
// CHECK-CAP-64-SAME: # encoding: [0x88,0x29], inst: C_LY_RV64(reg:X10_Y, reg:X11_Y, imm:16)
sy a0, 16(a1)
// CHECK-INT-ASM-AND-OBJ-NEXT: sy	a0, 16(a1)
// CHECK-CAP-ASM-AND-OBJ-NEXT: c.sy	a0, 16(a1)
// CHECK-INT-SAME: # encoding: [0x7b,0xa8,0xa5,0x00], inst: SY(reg:X10_Y, reg:X11, imm:16)
// CHECK-CAP-32-SAME: # encoding: [0x88,0xe9], inst: C_SY_RV32(reg:X10_Y, reg:X11_Y, imm:16)
// CHECK-CAP-64-SAME: # encoding: [0x88,0xa9], inst: C_SY_RV64(reg:X10_Y, reg:X11_Y, imm:16)
///
/// Test c.l*sp/c.s*sp compress patterns (the *y ones only compress in RVY mode):
///
lw a0, 16(sp)
// CHECK-ASM-AND-OBJ-NEXT: c.lwsp	a0, 16(sp)
// CHECK-ASM-SAME: # encoding: [0x42,0x45], inst: C_LWSP(reg:X10, reg:X2[[Y]], imm:16)
sw a0, 16(sp)
// CHECK-ASM-AND-OBJ-NEXT: c.swsp	a0, 16(sp)
// CHECK-ASM-SAME: # encoding: [0x2a,0xc8], inst: C_SWSP(reg:X10, reg:X2[[Y]], imm:16)
ly a0, 16(sp)
// CHECK-INT-ASM-AND-OBJ-NEXT: ly	a0, 16(sp)
// CHECK-CAP-ASM-AND-OBJ-NEXT: c.lysp	a0, 16(sp)
// CHECK-INT-SAME: # encoding: [0x7b,0x15,0x01,0x01], inst: LY(reg:X10_Y, reg:X2, imm:16)
// CHECK-CAP-32-SAME: # encoding: [0x42,0x65], inst: C_LYSP_RV32(reg:X10_Y, reg:X2_Y, imm:16)
// CHECK-CAP-64-SAME: # encoding: [0x42,0x25], inst: C_LYSP_RV64(reg:X10_Y, reg:X2_Y, imm:16)
sy a0, 16(sp)
// CHECK-INT-ASM-AND-OBJ-NEXT: sy	a0, 16(sp)
// CHECK-CAP-ASM-AND-OBJ-NEXT: c.sysp	a0, 16(sp)
// CHECK-INT-SAME: # encoding: [0x7b,0x28,0xa1,0x00], inst: SY(reg:X10_Y, reg:X2, imm:16)
// CHECK-CAP-32-SAME: # encoding: [0x2a,0xe8], inst: C_SYSP_RV32(reg:X10_Y, reg:X2_Y, imm:16)
// CHECK-CAP-64-SAME: # encoding: [0x2a,0xa8], inst: C_SYSP_RV64(reg:X10_Y, reg:X2_Y, imm:16)
///
/// Memory-relative float compress patterns
///
flw fa5, 0(a0)
// CHECK-INT-32-ASM-AND-OBJ-NEXT: c.flw	fa5, 0(a0)
// CHECK-CAP-ASM-AND-OBJ-NEXT: flw	fa5, 0(a0)
// CHECK-INT-64-ASM-AND-OBJ-NEXT: flw	fa5, 0(a0)
// CHECK-INT-32-SAME: # encoding: [0x1c,0x61], inst: C_FLW(reg:F15_F, reg:X10, imm:0)
// CHECK-CAP-SAME: # encoding: [0x87,0x27,0x05,0x00], inst: FLW(reg:F15_F, reg:X10_Y, imm:0)
// CHECK-INT-64-SAME: # encoding: [0x87,0x27,0x05,0x00], inst: FLW(reg:F15_F, reg:X10, imm:0)
fsw fa5, 0(a0)
// CHECK-INT-32-ASM-AND-OBJ-NEXT: c.fsw	fa5, 0(a0)
// CHECK-CAP-ASM-AND-OBJ-NEXT: fsw	fa5, 0(a0)
// CHECK-INT-64-ASM-AND-OBJ-NEXT: fsw	fa5, 0(a0)
// CHECK-INT-32-SAME: # encoding: [0x1c,0xe1], inst: C_FSW(reg:F15_F, reg:X10, imm:0)
// CHECK-CAP-SAME: # encoding: [0x27,0x20,0xf5,0x00], inst: FSW(reg:F15_F, reg:X10_Y, imm:0)
// CHECK-INT-64-SAME: # encoding: [0x27,0x20,0xf5,0x00], inst: FSW(reg:F15_F, reg:X10, imm:0)
fld fa5, 0(a0)
// CHECK-INT-ASM-AND-OBJ-NEXT: c.fld	fa5, 0(a0)
// CHECK-CAP-32-ASM-AND-OBJ-NEXT: c.fld	fa5, 0(a0)
// CHECK-CAP-64-ASM-AND-OBJ-NEXT: fld	fa5, 0(a0)
// CHECK-INT-SAME: # encoding: [0x1c,0x21], inst: C_FLD(reg:F15_D, reg:X10, imm:0)
// CHECK-CAP-32-SAME: # encoding: [0x1c,0x21], inst: C_FLD(reg:F15_D, reg:X10_Y, imm:0)
// CHECK-CAP-64-SAME: # encoding: [0x87,0x37,0x05,0x00], inst: FLD(reg:F15_D, reg:X10_Y, imm:0)
fsd fa5, 0(a0)
// CHECK-INT-ASM-AND-OBJ-NEXT: c.fsd	fa5, 0(a0)
// CHECK-CAP-32-ASM-AND-OBJ-NEXT: c.fsd	fa5, 0(a0)
// CHECK-CAP-64-ASM-AND-OBJ-NEXT: fsd	fa5, 0(a0)
// CHECK-INT-SAME: # encoding: [0x1c,0xa1], inst: C_FSD(reg:F15_D, reg:X10, imm:0)
// CHECK-CAP-32-SAME: # encoding: [0x1c,0xa1], inst: C_FSD(reg:F15_D, reg:X10_Y, imm:0)
// CHECK-CAP-64-SAME: # encoding: [0x27,0x30,0xf5,0x00], inst: FSD(reg:F15_D, reg:X10_Y, imm:0)
///
/// Stack-relative float compress patterns
///
flw fa5, 0(sp)
// CHECK-INT-32-ASM-AND-OBJ-NEXT: c.flwsp	fa5, 0(sp)
// CHECK-CAP-ASM-AND-OBJ-NEXT: flw	fa5, 0(sp)
// CHECK-INT-64-ASM-AND-OBJ-NEXT: flw	fa5, 0(sp)
// CHECK-INT-32-SAME: # encoding: [0x82,0x67], inst: C_FLWSP(reg:F15_F, reg:X2, imm:0)
// CHECK-CAP-SAME: # encoding: [0x87,0x27,0x01,0x00], inst: FLW(reg:F15_F, reg:X2_Y, imm:0)
// CHECK-INT-64-SAME: # encoding: [0x87,0x27,0x01,0x00], inst: FLW(reg:F15_F, reg:X2, imm:0)
fsw fa5, 0(sp)
// CHECK-INT-32-ASM-AND-OBJ-NEXT: c.fswsp	fa5, 0(sp)
// CHECK-CAP-ASM-AND-OBJ-NEXT: fsw	fa5, 0(sp)
// CHECK-INT-64-ASM-AND-OBJ-NEXT: fsw	fa5, 0(sp)
// CHECK-INT-32-SAME: # encoding: [0x3e,0xe0], inst: C_FSWSP(reg:F15_F, reg:X2, imm:0)
// CHECK-CAP-SAME: # encoding: [0x27,0x20,0xf1,0x00], inst: FSW(reg:F15_F, reg:X2_Y, imm:0)
// CHECK-INT-64-SAME: # encoding: [0x27,0x20,0xf1,0x00], inst: FSW(reg:F15_F, reg:X2, imm:0)
fld fa5, 0(sp)
// CHECK-INT-ASM-AND-OBJ-NEXT: c.fldsp	fa5, 0(sp)
// CHECK-CAP-32-ASM-AND-OBJ-NEXT: c.fldsp	fa5, 0(sp)
// CHECK-CAP-64-ASM-AND-OBJ-NEXT: fld	fa5, 0(sp)
// CHECK-INT-SAME: # encoding: [0x82,0x27], inst: C_FLDSP(reg:F15_D, reg:X2, imm:0)
// CHECK-CAP-32-SAME: # encoding: [0x82,0x27], inst: C_FLDSP(reg:F15_D, reg:X2_Y, imm:0)
// CHECK-CAP-64-SAME: # encoding: [0x87,0x37,0x01,0x00], inst: FLD(reg:F15_D, reg:X2_Y, imm:0)
fsd fa5, 0(sp)
// CHECK-INT-ASM-AND-OBJ-NEXT: c.fsdsp	fa5, 0(sp)
// CHECK-CAP-32-ASM-AND-OBJ-NEXT: c.fsdsp	fa5, 0(sp)
// CHECK-CAP-64-ASM-AND-OBJ-NEXT: fsd	fa5, 0(sp)
// CHECK-INT-SAME: # encoding: [0x3e,0xa0], inst: C_FSDSP(reg:F15_D, reg:X2, imm:0)
// CHECK-CAP-32-SAME: # encoding: [0x3e,0xa0], inst: C_FSDSP(reg:F15_D, reg:X2_Y, imm:0)
// CHECK-CAP-64-SAME: # encoding: [0x27,0x30,0xf1,0x00], inst: FSD(reg:F15_D, reg:X2_Y, imm:0)
