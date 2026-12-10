; RUN: llc -mtriple=hexagon -mattr=-hvx -O2 < %s | FileCheck %s
;
; Scalar-SIMD (non-HVX) vector averaging (halving add).  The generic
; DAGCombiner canonicalizes (a+b)>>1 into AVGFLOOR* and (a+b+1)>>1 into
; AVGCEIL*; these are marked Legal for the scalar vector types in
; HexagonISelLowering, and the patterns select vavg* / vavg*:rnd.

; --- average (floor: (a+b)>>1) ---

; CHECK-LABEL: avgub:
; CHECK: r{{[0-9]+:[0-9]+}} = vavgub(r{{[0-9]+:[0-9]+}},r{{[0-9]+:[0-9]+}})
define <8 x i8> @avgub(<8 x i8> %a, <8 x i8> %b) {
  %za = zext <8 x i8> %a to <8 x i16>
  %zb = zext <8 x i8> %b to <8 x i16>
  %s = add <8 x i16> %za, %zb
  %h = lshr <8 x i16> %s, splat(i16 1)
  %r = trunc <8 x i16> %h to <8 x i8>
  ret <8 x i8> %r
}

; CHECK-LABEL: avgh:
; CHECK: r{{[0-9]+:[0-9]+}} = vavgh(r{{[0-9]+:[0-9]+}},r{{[0-9]+:[0-9]+}})
define <4 x i16> @avgh(<4 x i16> %a, <4 x i16> %b) {
  %za = sext <4 x i16> %a to <4 x i32>
  %zb = sext <4 x i16> %b to <4 x i32>
  %s = add <4 x i32> %za, %zb
  %h = ashr <4 x i32> %s, splat(i32 1)
  %r = trunc <4 x i32> %h to <4 x i16>
  ret <4 x i16> %r
}

; CHECK-LABEL: avguh:
; CHECK: r{{[0-9]+:[0-9]+}} = vavguh(r{{[0-9]+:[0-9]+}},r{{[0-9]+:[0-9]+}})
define <4 x i16> @avguh(<4 x i16> %a, <4 x i16> %b) {
  %za = zext <4 x i16> %a to <4 x i32>
  %zb = zext <4 x i16> %b to <4 x i32>
  %s = add <4 x i32> %za, %zb
  %h = lshr <4 x i32> %s, splat(i32 1)
  %r = trunc <4 x i32> %h to <4 x i16>
  ret <4 x i16> %r
}

; CHECK-LABEL: avgw:
; CHECK: r{{[0-9]+:[0-9]+}} = vavgw(r{{[0-9]+:[0-9]+}},r{{[0-9]+:[0-9]+}})
define <2 x i32> @avgw(<2 x i32> %a, <2 x i32> %b) {
  %za = sext <2 x i32> %a to <2 x i64>
  %zb = sext <2 x i32> %b to <2 x i64>
  %s = add <2 x i64> %za, %zb
  %h = ashr <2 x i64> %s, splat(i64 1)
  %r = trunc <2 x i64> %h to <2 x i32>
  ret <2 x i32> %r
}

; CHECK-LABEL: avguw:
; CHECK: r{{[0-9]+:[0-9]+}} = vavguw(r{{[0-9]+:[0-9]+}},r{{[0-9]+:[0-9]+}})
define <2 x i32> @avguw(<2 x i32> %a, <2 x i32> %b) {
  %za = zext <2 x i32> %a to <2 x i64>
  %zb = zext <2 x i32> %b to <2 x i64>
  %s = add <2 x i64> %za, %zb
  %h = lshr <2 x i64> %s, splat(i64 1)
  %r = trunc <2 x i64> %h to <2 x i32>
  ret <2 x i32> %r
}

; --- average with rounding (ceil: (a+b+1)>>1), the :rnd instruction form ---

; CHECK-LABEL: avgubr:
; CHECK: r{{[0-9]+:[0-9]+}} = vavgub(r{{[0-9]+:[0-9]+}},r{{[0-9]+:[0-9]+}}):rnd
define <8 x i8> @avgubr(<8 x i8> %a, <8 x i8> %b) {
  %za = zext <8 x i8> %a to <8 x i16>
  %zb = zext <8 x i8> %b to <8 x i16>
  %s = add <8 x i16> %za, %zb
  %s1 = add <8 x i16> %s, splat(i16 1)
  %h = lshr <8 x i16> %s1, splat(i16 1)
  %r = trunc <8 x i16> %h to <8 x i8>
  ret <8 x i8> %r
}

; CHECK-LABEL: avghr:
; CHECK: r{{[0-9]+:[0-9]+}} = vavgh(r{{[0-9]+:[0-9]+}},r{{[0-9]+:[0-9]+}}):rnd
define <4 x i16> @avghr(<4 x i16> %a, <4 x i16> %b) {
  %za = sext <4 x i16> %a to <4 x i32>
  %zb = sext <4 x i16> %b to <4 x i32>
  %s = add <4 x i32> %za, %zb
  %s1 = add <4 x i32> %s, splat(i32 1)
  %h = ashr <4 x i32> %s1, splat(i32 1)
  %r = trunc <4 x i32> %h to <4 x i16>
  ret <4 x i16> %r
}

; CHECK-LABEL: avguhr:
; CHECK: r{{[0-9]+:[0-9]+}} = vavguh(r{{[0-9]+:[0-9]+}},r{{[0-9]+:[0-9]+}}):rnd
define <4 x i16> @avguhr(<4 x i16> %a, <4 x i16> %b) {
  %za = zext <4 x i16> %a to <4 x i32>
  %zb = zext <4 x i16> %b to <4 x i32>
  %s = add <4 x i32> %za, %zb
  %s1 = add <4 x i32> %s, splat(i32 1)
  %h = lshr <4 x i32> %s1, splat(i32 1)
  %r = trunc <4 x i32> %h to <4 x i16>
  ret <4 x i16> %r
}

; --- 32-bit-wide v2i16 (A2_sv* encodings) ---

; CHECK-LABEL: svavgh:
; CHECK: r{{[0-9]+}} = vavgh(r{{[0-9]+}},r{{[0-9]+}})
define <2 x i16> @svavgh(<2 x i16> %a, <2 x i16> %b) {
  %za = sext <2 x i16> %a to <2 x i32>
  %zb = sext <2 x i16> %b to <2 x i32>
  %s = add <2 x i32> %za, %zb
  %h = ashr <2 x i32> %s, splat(i32 1)
  %r = trunc <2 x i32> %h to <2 x i16>
  ret <2 x i16> %r
}

; CHECK-LABEL: svavghr:
; CHECK: r{{[0-9]+}} = vavgh(r{{[0-9]+}},r{{[0-9]+}}):rnd
define <2 x i16> @svavghr(<2 x i16> %a, <2 x i16> %b) {
  %za = sext <2 x i16> %a to <2 x i32>
  %zb = sext <2 x i16> %b to <2 x i32>
  %s = add <2 x i32> %za, %zb
  %s1 = add <2 x i32> %s, splat(i32 1)
  %h = ashr <2 x i32> %s1, splat(i32 1)
  %r = trunc <2 x i32> %h to <2 x i16>
  ret <2 x i16> %r
}
