; RUN: llc -mtriple=hexagon -mattr=+hvxv68,+hvx-length128b,+hvx-ieee-fp < %s | FileCheck %s

; Check that a float min/max of an HVX vector pair with a constant operand
; compiles. The pair is split into two single-vector operations, and each one
; extracts its part of the constant. SimplifyDemandedBits must not replace
; that part with a constant of f16 scalars, because f16 is not a legal scalar
; type.

define <128 x half> @maxnum_const(<128 x half> %x) {
; CHECK-LABEL: maxnum_const:
; CHECK: = vmax(v{{[0-9]+}}.hf,v{{[0-9]+}}.hf)
  %m = call <128 x half> @llvm.maxnum.v128f16(<128 x half> %x, <128 x half> zeroinitializer)
  ret <128 x half> %m
}

define <128 x half> @minnum_const(<128 x half> %x) {
; CHECK-LABEL: minnum_const:
; CHECK: = vmin(v{{[0-9]+}}.hf,v{{[0-9]+}}.hf)
  %m = call <128 x half> @llvm.minnum.v128f16(<128 x half> %x, <128 x half> splat (half 1.0))
  ret <128 x half> %m
}

declare <128 x half> @llvm.maxnum.v128f16(<128 x half>, <128 x half>)
declare <128 x half> @llvm.minnum.v128f16(<128 x half>, <128 x half>)
