// RUN: llvm-mc --triple=riscv32 -mattr=+experimental-y --riscv-verify-mcinst --riscv-no-aliases --show-encoding --show-inst=compact < %s \
// RUN:   | FileCheck --check-prefixes=CHECK,CHECK-ASM %s
// RUN: llvm-mc --filetype=obj --triple=riscv32 --mattr=+experimental-y --riscv-verify-mcinst --riscv-add-build-attributes < %s \
// RUN:   | llvm-objdump -M no-aliases -d --no-print-imm-hex - | FileCheck %s --check-prefix=CHECK
// RUN: llvm-mc --triple=riscv64 --mattr=+experimental-y --riscv-verify-mcinst --riscv-no-aliases --show-encoding --show-inst=compact < %s \
// RUN:   | FileCheck --check-prefixes=CHECK,CHECK-ASM %s
// RUN: llvm-mc --filetype=obj --triple=riscv64 --mattr=+experimental-y --riscv-verify-mcinst --riscv-add-build-attributes < %s \
// RUN:   | llvm-objdump -M no-aliases -d --no-print-imm-hex - | FileCheck %s --check-prefix=CHECK

yadd a0, a0, a1
// CHECK: yadd	a0, a0, a1
// CHECK-ASM-SAME: # encoding: [0x7b,0x05,0xb5,0x06], inst: YADD(reg:X10_Y, reg:X10_Y, reg:X11)
yaddi a0, a0, 12
// CHECK: yaddi	a0, a0, 12
// CHECK-ASM-SAME: # encoding: [0x7b,0x45,0xc5,0x00], inst: YADDI(reg:X10_Y, reg:X10_Y, imm:12)
yadd a0, a0, 12
// CHECK: yaddi	a0, a0, 12
// CHECK-ASM-SAME: # encoding: [0x7b,0x45,0xc5,0x00], inst: YADDI(reg:X10_Y, reg:X10_Y, imm:12)
yaddrw a0, a0, a1
// CHECK: yaddrw	a0, a0, a1
// CHECK-ASM-SAME: # encoding: [0x7b,0x05,0xb5,0x16], inst: YADDRW(reg:X10_Y, reg:X10_Y, reg:X11)
ypermc a0, a0, a0
// CHECK: ypermc	a0, a0, a0
// CHECK-ASM-SAME: # encoding: [0x7b,0x05,0xa5,0x26], inst: YPERMC(reg:X10_Y, reg:X10_Y, reg:X10)
ymv a0, a0
// CHECK: ymv	a0, a0
// CHECK-ASM-SAME: # encoding: [0x7b,0x05,0x05,0x06], inst: YMV(reg:X10_Y, reg:X10_Y)
//# Note: mv expands to integer addi and not capability ymv:
mv a0, a0
// CHECK: addi	a0, a0, 0
// CHECK-ASM-SAME: # encoding: [0x13,0x05,0x05,0x00], inst: ADDI(reg:X10, reg:X10, imm:0)
yhiw a0, a0, a0
// CHECK: yhiw	a0, a0, a0
// CHECK-ASM-SAME: # encoding: [0x7b,0x05,0xa5,0x02], inst: YHIW(reg:X10_Y, reg:X10, reg:X10)
ybndsw a0, a0, a0
// CHECK: ybndsw	a0, a0, a0
// CHECK-ASM-SAME: # encoding: [0x7b,0x05,0xa5,0x36], inst: YBNDSW(reg:X10_Y, reg:X10_Y, reg:X10)
ybndsrw a0, a0, a0
// CHECK: ybndsrw	a0, a0, a0
// CHECK-ASM-SAME: # encoding: [0x7b,0x05,0xa5,0x46], inst: YBNDSRW(reg:X10_Y, reg:X10_Y, reg:X10)
ybndswi a0, a0, 12
// CHECK: ybndswi	a0, a0, 12
// CHECK-ASM-SAME: # encoding: [0x7b,0x55,0xc5,0xe0], inst: YBNDSWI(reg:X10_Y, reg:X10_Y, imm:12)
ybndswi a0, a0, 12
// CHECK: ybndswi	a0, a0, 12
// CHECK-ASM-SAME: # encoding: [0x7b,0x55,0xc5,0xe0], inst: YBNDSWI(reg:X10_Y, reg:X10_Y, imm:12)
//# Test all the  min and max values for the ybndswi encoding
ybndswi a0, a0, 1
// CHECK: ybndswi	a0, a0, 1
// CHECK-ASM-SAME: # encoding: [0x7b,0x55,0x15,0xe0], inst: YBNDSWI(reg:X10_Y, reg:X10_Y, imm:1)
ybndswi a0, a0, 255
// CHECK: ybndswi	a0, a0, 255
// CHECK-ASM-SAME: # encoding: [0x7b,0x55,0xf5,0xef], inst: YBNDSWI(reg:X10_Y, reg:X10_Y, imm:255)
ybndswi a0, a0, 264
// CHECK: ybndswi	a0, a0, 264
// CHECK-ASM-SAME: # encoding: [0x7b,0x55,0x05,0xf1], inst: YBNDSWI(reg:X10_Y, reg:X10_Y, imm:264)
ybndswi a0, a0, 504
// CHECK: ybndswi	a0, a0, 504
// CHECK-ASM-SAME: # encoding: [0x7b,0x55,0xf5,0xf1], inst: YBNDSWI(reg:X10_Y, reg:X10_Y, imm:504)
ybndswi a0, a0, 512
// CHECK-ASM: ybndswi	a0, a0, 512
// CHECK-ASM-SAME: # encoding: [0x7b,0x55,0x05,0xf2], inst: YBNDSWI(reg:X10_Y, reg:X10_Y, imm:512)
ybndswi a0, a0, 528
// CHECK-ASM: ybndswi	a0, a0, 528
// CHECK-ASM-SAME: # encoding: [0x7b,0x55,0x15,0xf2], inst: YBNDSWI(reg:X10_Y, reg:X10_Y, imm:528)
ybndswi a0, a0, 2048
// CHECK-ASM: ybndswi	a0, a0, 2048
// CHECK-ASM-SAME: # encoding: [0x7b,0x55,0x05,0xf8], inst: YBNDSWI(reg:X10_Y, reg:X10_Y, imm:2048)
ybndswi a0, a0, 4080
// CHECK-ASM: ybndswi	a0, a0, 4080
// CHECK-ASM-SAME: # encoding: [0x7b,0x55,0xf5,0xff], inst: YBNDSWI(reg:X10_Y, reg:X10_Y, imm:4080)
ybndswi a0, a0, 4096
// CHECK: ybndswi	a0, a0, 4096
// CHECK-ASM-SAME: # encoding: [0x7b,0x55,0x05,0xe0], inst: YBNDSWI(reg:X10_Y, reg:X10_Y, imm:4096)
yunseals a0, a0, a0
// CHECK: yunseals	a0, a0, a0
// CHECK-ASM-SAME: # encoding: [0x7b,0x05,0xa5,0x0e], inst: YUNSEALS(reg:X10_Y, reg:X10_Y, reg:X10_Y)
yseale a0, a0
// CHECK: yseale	a0, a0
// CHECK-ASM-SAME: # encoding: [0x7b,0x05,0xa0,0x2e], inst: YSEALE(reg:X10_Y, reg:X10_Y)
ybld a0, a0, a0
// CHECK: ybld	a0, a0, a0
// CHECK-ASM-SAME: # encoding: [0x7b,0x05,0xa5,0x1e], inst: YBLD(reg:X10_Y, reg:X10_Y, reg:X10_Y)
ybaser a0, a0
// CHECK: ybaser	a0, a0
// CHECK-ASM-SAME: # encoding: [0x7b,0x05,0x05,0xf4], inst: YBASER(reg:X10, reg:X10_Y)
ylenr a0, a0
// CHECK: ylenr	a0, a0
// CHECK-ASM-SAME: # encoding: [0x7b,0x05,0x35,0xf4], inst: YLENR(reg:X10, reg:X10_Y)
ytopr a0, a0
// CHECK: ytopr	a0, a0
// CHECK-ASM-SAME: # encoding: [0x7b,0x05,0x25,0xf4], inst: YTOPR(reg:X10, reg:X10_Y)
ytagr a0, a0
// CHECK: ytagr	a0, a0
// CHECK-ASM-SAME: # encoding: [0x7b,0x05,0x45,0xf4], inst: YTAGR(reg:X10, reg:X10_Y)
ypermr a0, a0
// CHECK: ypermr	a0, a0
// CHECK-ASM-SAME: # encoding: [0x7b,0x05,0x15,0xf4], inst: YPERMR(reg:X10, reg:X10_Y)
ytyper a0, a0
// CHECK: ytyper	a0, a0
// CHECK-ASM-SAME: # encoding: [0x7b,0x05,0x55,0xf4], inst: YTYPER(reg:X10, reg:X10_Y)
yhir a0, a0
// CHECK: yhir	a0, a0
// CHECK-ASM-SAME: # encoding: [0x7b,0x05,0x75,0xf4], inst: YHIR(reg:X10, reg:X10_Y)
yeq a0, a0, a0
// CHECK: yeq	a0, a0, a0
// CHECK-ASM-SAME: # encoding: [0x7b,0x05,0xa5,0x0c], inst: YEQ(reg:X10, reg:X10_Y, reg:X10_Y)
yss a0, a0, a0
// CHECK: yss	a0, a0, a0
// CHECK-ASM-SAME: # encoding: [0x7b,0x05,0xa5,0x1c], inst: YSS(reg:X10, reg:X10_Y, reg:X10_Y)
yamask a0, a0
// CHECK: yamask	a0, a0
// CHECK-ASM-SAME: # encoding: [0x7b,0x05,0x05,0xf0], inst: YAMASK(reg:X10, reg:X10)
