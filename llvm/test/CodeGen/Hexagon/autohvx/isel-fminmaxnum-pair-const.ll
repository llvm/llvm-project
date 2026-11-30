; RUN: llc -mtriple=hexagon -mattr=+hvxv68,+hvx-length128b,+hvx-ieee-fp < %s | FileCheck %s

; Check that a float min/max of an HVX vector pair with a constant operand
; compiles. The pair is split into two single-vector operations, and each one
; extracts its part of the constant. SimplifyDemandedBits must not replace
; that part with a constant of f16 scalars, because f16 is not a legal scalar
; type.

define void @maxnum_const_fptosi(ptr %a, ptr %r) {
; CHECK-LABEL: maxnum_const_fptosi:
; CHECK: = vmax(v{{[0-9]+}}.hf,v{{[0-9]+}}.hf)
  %x = load <128 x half>, ptr %a, align 2
  %m = call <128 x half> @llvm.maxnum.v128f16(<128 x half> %x, <128 x half> zeroinitializer)
  %c = fptosi <128 x half> %m to <128 x i8>
  store <128 x i8> %c, ptr %r, align 1
  ret void
}

define void @minnum_const_fptoui(ptr %a, ptr %r) {
; CHECK-LABEL: minnum_const_fptoui:
; CHECK: = vmin(v{{[0-9]+}}.hf,v{{[0-9]+}}.hf)
  %x = load <128 x half>, ptr %a, align 2
  %m = call <128 x half> @llvm.minnum.v128f16(<128 x half> %x, <128 x half> splat (half 1.0))
  %c = fptoui <128 x half> %m to <128 x i8>
  store <128 x i8> %c, ptr %r, align 1
  ret void
}

declare <128 x half> @llvm.maxnum.v128f16(<128 x half>, <128 x half>)
declare <128 x half> @llvm.minnum.v128f16(<128 x half>, <128 x half>)
