; RUN: llc -mtriple=hexagon -mattr=-hvx -O2 < %s | FileCheck %s
;
; Scalar-SIMD (non-HVX) vector saturating add/subtract.  The llvm.*.sat.*
; intrinsics lower to SADDSAT/UADDSAT/SSUBSAT/USUBSAT, marked Legal for the
; scalar vector types in HexagonISelLowering, and the patterns select the
; vadd*:sat / vsub*:sat instructions.  The subtract forms are non-commutative:
; vsub(Rtt,Rss) = Rtt-Rss, so the minuend must be the first operand.

declare <4 x i16> @llvm.sadd.sat.v4i16(<4 x i16>, <4 x i16>)
declare <2 x i32> @llvm.sadd.sat.v2i32(<2 x i32>, <2 x i32>)
declare <8 x i8>  @llvm.uadd.sat.v8i8(<8 x i8>, <8 x i8>)
declare <4 x i16> @llvm.uadd.sat.v4i16(<4 x i16>, <4 x i16>)
declare <4 x i16> @llvm.ssub.sat.v4i16(<4 x i16>, <4 x i16>)
declare <2 x i32> @llvm.ssub.sat.v2i32(<2 x i32>, <2 x i32>)
declare <8 x i8>  @llvm.usub.sat.v8i8(<8 x i8>, <8 x i8>)
declare <4 x i16> @llvm.usub.sat.v4i16(<4 x i16>, <4 x i16>)
declare <2 x i16> @llvm.sadd.sat.v2i16(<2 x i16>, <2 x i16>)
declare <2 x i16> @llvm.uadd.sat.v2i16(<2 x i16>, <2 x i16>)
declare <2 x i16> @llvm.ssub.sat.v2i16(<2 x i16>, <2 x i16>)
declare <2 x i16> @llvm.usub.sat.v2i16(<2 x i16>, <2 x i16>)

; --- saturating add ---

; CHECK-LABEL: sadd_h:
; CHECK: r{{[0-9]+:[0-9]+}} = vaddh(r{{[0-9]+:[0-9]+}},r{{[0-9]+:[0-9]+}}):sat
define <4 x i16> @sadd_h(<4 x i16> %a, <4 x i16> %b) {
  %r = call <4 x i16> @llvm.sadd.sat.v4i16(<4 x i16> %a, <4 x i16> %b)
  ret <4 x i16> %r
}

; CHECK-LABEL: sadd_w:
; CHECK: r{{[0-9]+:[0-9]+}} = vaddw(r{{[0-9]+:[0-9]+}},r{{[0-9]+:[0-9]+}}):sat
define <2 x i32> @sadd_w(<2 x i32> %a, <2 x i32> %b) {
  %r = call <2 x i32> @llvm.sadd.sat.v2i32(<2 x i32> %a, <2 x i32> %b)
  ret <2 x i32> %r
}

; CHECK-LABEL: uadd_ub:
; CHECK: r{{[0-9]+:[0-9]+}} = vaddub(r{{[0-9]+:[0-9]+}},r{{[0-9]+:[0-9]+}}):sat
define <8 x i8> @uadd_ub(<8 x i8> %a, <8 x i8> %b) {
  %r = call <8 x i8> @llvm.uadd.sat.v8i8(<8 x i8> %a, <8 x i8> %b)
  ret <8 x i8> %r
}

; CHECK-LABEL: uadd_uh:
; CHECK: r{{[0-9]+:[0-9]+}} = vadduh(r{{[0-9]+:[0-9]+}},r{{[0-9]+:[0-9]+}}):sat
define <4 x i16> @uadd_uh(<4 x i16> %a, <4 x i16> %b) {
  %r = call <4 x i16> @llvm.uadd.sat.v4i16(<4 x i16> %a, <4 x i16> %b)
  ret <4 x i16> %r
}

; --- saturating subtract (non-commutative: minuend first) ---
; The IR args are (a, b) loaded into r1:0 and r3:2 (b), and the result must be
; a-b, so the instruction must read r1:0 first.

; CHECK-LABEL: ssub_h:
; CHECK: r{{[0-9]+:[0-9]+}} = vsubh(r1:0,r3:2):sat
define <4 x i16> @ssub_h(<4 x i16> %a, <4 x i16> %b) {
  %r = call <4 x i16> @llvm.ssub.sat.v4i16(<4 x i16> %a, <4 x i16> %b)
  ret <4 x i16> %r
}

; CHECK-LABEL: ssub_w:
; CHECK: r{{[0-9]+:[0-9]+}} = vsubw(r1:0,r3:2):sat
define <2 x i32> @ssub_w(<2 x i32> %a, <2 x i32> %b) {
  %r = call <2 x i32> @llvm.ssub.sat.v2i32(<2 x i32> %a, <2 x i32> %b)
  ret <2 x i32> %r
}

; CHECK-LABEL: usub_ub:
; CHECK: r{{[0-9]+:[0-9]+}} = vsubub(r1:0,r3:2):sat
define <8 x i8> @usub_ub(<8 x i8> %a, <8 x i8> %b) {
  %r = call <8 x i8> @llvm.usub.sat.v8i8(<8 x i8> %a, <8 x i8> %b)
  ret <8 x i8> %r
}

; CHECK-LABEL: usub_uh:
; CHECK: r{{[0-9]+:[0-9]+}} = vsubuh(r1:0,r3:2):sat
define <4 x i16> @usub_uh(<4 x i16> %a, <4 x i16> %b) {
  %r = call <4 x i16> @llvm.usub.sat.v4i16(<4 x i16> %a, <4 x i16> %b)
  ret <4 x i16> %r
}

; --- 32-bit-wide v2i16 (A2_sv* encodings) ---

; CHECK-LABEL: sv_sadd_h:
; CHECK: r{{[0-9]+}} = vaddh(r{{[0-9]+}},r{{[0-9]+}}):sat
define <2 x i16> @sv_sadd_h(<2 x i16> %a, <2 x i16> %b) {
  %r = call <2 x i16> @llvm.sadd.sat.v2i16(<2 x i16> %a, <2 x i16> %b)
  ret <2 x i16> %r
}

; CHECK-LABEL: sv_uadd_h:
; CHECK: r{{[0-9]+}} = vadduh(r{{[0-9]+}},r{{[0-9]+}}):sat
define <2 x i16> @sv_uadd_h(<2 x i16> %a, <2 x i16> %b) {
  %r = call <2 x i16> @llvm.uadd.sat.v2i16(<2 x i16> %a, <2 x i16> %b)
  ret <2 x i16> %r
}

; CHECK-LABEL: sv_ssub_h:
; CHECK: r{{[0-9]+}} = vsubh(r0,r1):sat
define <2 x i16> @sv_ssub_h(<2 x i16> %a, <2 x i16> %b) {
  %r = call <2 x i16> @llvm.ssub.sat.v2i16(<2 x i16> %a, <2 x i16> %b)
  ret <2 x i16> %r
}

; CHECK-LABEL: sv_usub_h:
; CHECK: r{{[0-9]+}} = vsubuh(r0,r1):sat
define <2 x i16> @sv_usub_h(<2 x i16> %a, <2 x i16> %b) {
  %r = call <2 x i16> @llvm.usub.sat.v2i16(<2 x i16> %a, <2 x i16> %b)
  ret <2 x i16> %r
}
