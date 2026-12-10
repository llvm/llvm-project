; RUN: llc -mtriple=hexagon -mattr=-hvx -O2 < %s | FileCheck %s
;
; Scalar-SIMD (non-HVX) vector reduce-add of halfwords: vraddh / vradduh.
; A VECREDUCE_ADD of (add (ext v4i16 A), (ext v4i16 B)) -- the full
; sum over i of (A.h[i] + B.h[i]) -- is matched by a DAGCombine and selected
; to the single vraddh (signed) / vradduh (unsigned) instruction, replacing
; the generic two-widen + three-vaddw + scalar-add sequence.

declare i32 @llvm.vector.reduce.add.v4i32(<4 x i32>)

; CHECK-LABEL: vraddh:
; CHECK:      r{{[0-9]+}} = vraddh(r{{[0-9]+:[0-9]+}},r{{[0-9]+:[0-9]+}})
; CHECK-NOT:  vsxthw
; CHECK-NOT:  vaddw
define i32 @vraddh(<4 x i16> %a, <4 x i16> %b) {
  %ea = sext <4 x i16> %a to <4 x i32>
  %eb = sext <4 x i16> %b to <4 x i32>
  %s = add <4 x i32> %ea, %eb
  %r = call i32 @llvm.vector.reduce.add.v4i32(<4 x i32> %s)
  ret i32 %r
}

; CHECK-LABEL: vradduh:
; CHECK:      r{{[0-9]+}} = vradduh(r{{[0-9]+:[0-9]+}},r{{[0-9]+:[0-9]+}})
; CHECK-NOT:  vzxthw
; CHECK-NOT:  vaddw
define i32 @vradduh(<4 x i16> %a, <4 x i16> %b) {
  %ea = zext <4 x i16> %a to <4 x i32>
  %eb = zext <4 x i16> %b to <4 x i32>
  %s = add <4 x i32> %ea, %eb
  %r = call i32 @llvm.vector.reduce.add.v4i32(<4 x i32> %s)
  ret i32 %r
}

; Mixed-signedness extends must NOT match (no single vraddh/vradduh applies):
; the two operands are extended differently, so keep the generic expansion.
; CHECK-LABEL: mixed:
; CHECK-NOT:  vraddh
; CHECK-NOT:  vradduh
define i32 @mixed(<4 x i16> %a, <4 x i16> %b) {
  %ea = sext <4 x i16> %a to <4 x i32>
  %eb = zext <4 x i16> %b to <4 x i32>
  %s = add <4 x i32> %ea, %eb
  %r = call i32 @llvm.vector.reduce.add.v4i32(<4 x i32> %s)
  ret i32 %r
}
