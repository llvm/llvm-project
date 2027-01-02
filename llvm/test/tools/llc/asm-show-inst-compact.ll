; REQUIRES: riscv-registered-target

; RUN: llc --mtriple=riscv64 --mattr=+d,+v --asm-show-inst=compact %s -o - \
; RUN:   | FileCheck %s --check-prefix=COMPACT
; RUN: llc --mtriple=riscv64 --mattr=+d,+v --show-mc-encoding --asm-show-inst=compact %s -o - \
; RUN:   | FileCheck %s --check-prefix=COMPACT-ENC
; RUN: llc --mtriple=riscv64 --mattr=+d,+v --asm-show-inst %s -o - \
; RUN:   | FileCheck %s --check-prefix=FULL
; RUN: llc --mtriple=riscv64 --mattr=+d,+v --asm-show-inst=full %s -o - \
; RUN:   | FileCheck %s --check-prefix=FULL
; RUN: llc --mtriple=riscv64 --mattr=+d,+v --asm-show-inst=none %s -o - \
; RUN:   | FileCheck %s --check-prefix=NONE --implicit-check-not='inst:' --implicit-check-not='<MCInst'
; RUN: not llc --mtriple=riscv64 --asm-show-inst=invalid %s -o /dev/null 2>&1 \
; RUN:   | FileCheck %s --check-prefix=ERR

define float @add_f32(float %a, float %b) nounwind {
; COMPACT-LABEL: add_f32:
; COMPACT:         fadd.s fa0, fa0, fa1 # inst: FADD_S(reg:F10_F, reg:F10_F, reg:F11_F, imm:7)
; COMPACT-NEXT:    ret # inst: JALR(reg:X0, reg:X1, imm:0)
; COMPACT-ENC-LABEL: add_f32:
; COMPACT-ENC:       fadd.s fa0, fa0, fa1 # encoding: [0x53,0x75,0xb5,0x00], inst: FADD_S(reg:F10_F, reg:F10_F, reg:F11_F, imm:7)
; FULL-LABEL: add_f32:
; FULL:            fadd.s fa0, fa0, fa1 # <MCInst #[[#]] FADD_S
; FULL-NEXT:       #  <MCOperand Reg:F10_F>
; FULL-NEXT:       #  <MCOperand Reg:F10_F>
; FULL-NEXT:       #  <MCOperand Reg:F11_F>
; FULL-NEXT:       #  <MCOperand Imm:7>>
; NONE-LABEL: add_f32:
; NONE:            fadd.s fa0, fa0, fa1
  %r = fadd float %a, %b
  ret float %r
}

define double @add_f64(double %a, double %b) nounwind {
; COMPACT-LABEL: add_f64:
; COMPACT:         fadd.d fa0, fa0, fa1 # inst: FADD_D(reg:F10_D, reg:F10_D, reg:F11_D, imm:7)
; COMPACT-NEXT:    ret # inst: JALR(reg:X0, reg:X1, imm:0)
; COMPACT-ENC-LABEL: add_f64:
; COMPACT-ENC:       fadd.d fa0, fa0, fa1 # encoding: [0x53,0x75,0xb5,0x02], inst: FADD_D(reg:F10_D, reg:F10_D, reg:F11_D, imm:7)
  %r = fadd double %a, %b
  ret double %r
}

declare <vscale x 2 x i32> @llvm.riscv.viota.nxv2i32.i64(<vscale x 2 x i32>, <vscale x 2 x i1>, i64)
declare <vscale x 2 x i32> @llvm.riscv.viota.mask.nxv2i32.i64(<vscale x 2 x i32>, <vscale x 2 x i1>, <vscale x 2 x i1>, i64, i64)

define <vscale x 2 x i32> @viota_unmasked(<vscale x 2 x i1> %m, i64 %vl) nounwind {
; COMPACT-LABEL: viota_unmasked:
; COMPACT:         viota.m v8, v0 # inst: VIOTA_M(reg:V8, reg:V0, reg:noreg)
  %r = call <vscale x 2 x i32> @llvm.riscv.viota.nxv2i32.i64(<vscale x 2 x i32> poison, <vscale x 2 x i1> %m, i64 %vl)
  ret <vscale x 2 x i32> %r
}

define <vscale x 2 x i32> @viota_masked(<vscale x 2 x i32> %passthru, <vscale x 2 x i1> %src, <vscale x 2 x i1> %mask, i64 %vl) nounwind {
; COMPACT-LABEL: viota_masked:
; COMPACT:         viota.m v8, v10, v0.t # inst: VIOTA_M(reg:V8, reg:V10, reg:V0)
  %r = call <vscale x 2 x i32> @llvm.riscv.viota.mask.nxv2i32.i64(<vscale x 2 x i32> %passthru, <vscale x 2 x i1> %src, <vscale x 2 x i1> %mask, i64 %vl, i64 3)
  ret <vscale x 2 x i32> %r
}

; ERR: invalid value 'invalid' in '--asm-show-inst=invalid'
