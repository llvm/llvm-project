// RUN: llvm-mc --triple=riscv32 --mattr=+experimental,+experimental-y,+experimental-zyhybrid,+c,+f --riscv-no-aliases --show-encoding --show-inst=compact < %s \
// RUN:   | FileCheck %s --check-prefixes=CHECK,CHECK-ASM-AND-OBJ
// RUN: llvm-mc --triple=riscv64 --mattr=+experimental,+experimental-y,+experimental-zyhybrid,+c,+d --defsym=RV64=1 --riscv-no-aliases --show-encoding --show-inst=compact < %s \
// RUN:   | FileCheck %s --check-prefixes=CHECK,CHECK-ASM-AND-OBJ
// RUN: llvm-mc --filetype=obj --triple=riscv32 --mattr=+experimental,+experimental-y,+experimental-zyhybrid,+c,+f --riscv-add-build-attributes < %s -o %t.rv32.o
// RUN: llvm-objdump -M no-aliases --no-print-imm-hex -d %t.rv32.o | FileCheck %s --check-prefixes=CHECK-ASM-AND-OBJ
// RUN: llvm-readelf -A %t.rv32.o | FileCheck %s --check-prefix=ATTR-RV32
// RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+experimental,+experimental-y,+experimental-zyhybrid,+c,+d --defsym=RV64=1 --riscv-add-build-attributes < %s -o %t.rv64.o
// RUN: llvm-objdump -M no-aliases --no-print-imm-hex -d %t.rv64.o | FileCheck %s --check-prefixes=CHECK-ASM-AND-OBJ
// RUN: llvm-readelf -A %t.rv64.o | FileCheck %s --check-prefix=ATTR-RV64

ymoder a0, a1
// CHECK-ASM-AND-OBJ: ymoder	a0, a1
// CHECK-SAME: # encoding: [0x7b,0x85,0x65,0xf4], inst: YMODER(reg:X10, reg:X11_Y)
ymodew a0, a1, a2
// CHECK-ASM-AND-OBJ: ymodew	a0, a1, a2
// CHECK-SAME: # encoding: [0x7b,0x85,0xc5,0x56], inst: YMODEW(reg:X10_Y, reg:X11_Y, reg:X12)

/// RVY instructions remain available in RVI compatibility mode.
ymodeswi
// CHECK-ASM-AND-OBJ: ymodeswi
// CHECK-SAME: # encoding: [0x7b,0x00,0x10,0x56], inst: YMODESWI()
/// TODO: This `.option arch` should be implicit in `ymodeswi`.
.ifdef RV64
.option arch, rv64i_c_d_zyhybrid0p911
.else
.option arch, rv32i_c_f_zyhybrid0p911
.endif
yadd a0, a1, a2
// CHECK-ASM-AND-OBJ: yadd	a0, a1, a2
// CHECK-SAME: # encoding: [0x7b,0x85,0xc5,0x06], inst: YADD(reg:X10_Y, reg:X11_Y, reg:X12)
lw a0, 16(zero)
// CHECK-ASM-AND-OBJ: lw	a0, 16(zero)
// CHECK-SAME: # encoding: [0x03,0x25,0x00,0x01], inst: LW(reg:X10, reg:X0, imm:16)
c.lwsp a0, 0(sp)
// CHECK-ASM-AND-OBJ: c.lwsp	a0, 0(sp)
// CHECK-SAME: # encoding: [0x02,0x45], inst: C_LWSP(reg:X10, reg:X2, imm:0)

ymodeswy
// CHECK-ASM-AND-OBJ: ymodeswy
// CHECK-SAME: # encoding: [0x7b,0x00,0x00,0x56], inst: YMODESWY()
/// TODO: This `.option arch` should be implicit in `ymodeswy`.
.ifdef RV64
.option arch, rv64y0p911_c_d_zyhybrid0p911
.else
.option arch, rv32y0p911_c_f_zyhybrid0p911
.endif
yadd a0, a1, a2
// CHECK-ASM-AND-OBJ: yadd	a0, a1, a2
// CHECK-SAME: # encoding: [0x7b,0x85,0xc5,0x06], inst: YADD(reg:X10_Y, reg:X11_Y, reg:X12)
lw a0, 16(t0)
// CHECK-ASM-AND-OBJ: lw	a0, 16(t0)
// CHECK-SAME: # encoding: [0x03,0xa5,0x02,0x01], inst: LW(reg:X10, reg:X5_Y, imm:16)
c.lwsp a0, 0(sp)
// CHECK-ASM-AND-OBJ: c.lwsp	a0, 0(sp)
// CHECK-SAME: # encoding: [0x02,0x45], inst: C_LWSP(reg:X10, reg:X2_Y, imm:0)

// ATTR-RV32:      TagName: arch
// ATTR-RV32-NEXT: Value: rv32y0p911_f2p2_c2p0_zicsr2p0_zyhybrid0p911_zca1p0_zcy0p911{{$}}

// ATTR-RV64:      TagName: arch
// ATTR-RV64-NEXT: Value: rv64y0p911_f2p2_d2p2_c2p0_zicsr2p0_zyhybrid0p911_zca1p0_zcy0p911{{$}}
