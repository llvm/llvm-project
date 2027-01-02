; Narrowing saturation on the non-HVX scalar-SIMD path.
;
; DAGCombiner rewrites a min/max clamp feeding a truncate into the generic
; ISD::TRUNCATE_SSAT_S / TRUNCATE_SSAT_U nodes, but only when the target
; claims the operation for the source type.  Hexagon now does, so the idiom
; selects a single vsathb / vsathub / vsatwh / vsatwuh instead of being
; scalarized into a per-lane extract / A2_sat* / repack chain.
;
; RUN: llc -mtriple=hexagon -mcpu=hexagonv79 -O2 < %s | FileCheck %s

; ---------------------------------------------------------------------------
; Signed halfword -> signed byte: S2_vsathb.
; ---------------------------------------------------------------------------

; CHECK-LABEL: sat_h_to_b:
; CHECK-NOT: extractu
; CHECK-NOT: satb
; CHECK: r0 = vsathb(r1:0)
define <4 x i8> @sat_h_to_b(<4 x i16> %a) {
  %mx = call <4 x i16> @llvm.smax.v4i16(<4 x i16> %a, <4 x i16> splat(i16 -128))
  %mn = call <4 x i16> @llvm.smin.v4i16(<4 x i16> %mx, <4 x i16> splat(i16 127))
  %t = trunc <4 x i16> %mn to <4 x i8>
  ret <4 x i8> %t
}

; The clamp is commutative: smin-then-smax must select the same instruction.
; CHECK-LABEL: sat_h_to_b_commuted:
; CHECK: r0 = vsathb(r1:0)
define <4 x i8> @sat_h_to_b_commuted(<4 x i16> %a) {
  %mn = call <4 x i16> @llvm.smin.v4i16(<4 x i16> %a, <4 x i16> splat(i16 127))
  %mx = call <4 x i16> @llvm.smax.v4i16(<4 x i16> %mn, <4 x i16> splat(i16 -128))
  %t = trunc <4 x i16> %mx to <4 x i8>
  ret <4 x i8> %t
}

; ---------------------------------------------------------------------------
; Signed halfword -> unsigned byte: S2_vsathub.  Clamped to [0,255].
; ---------------------------------------------------------------------------

; CHECK-LABEL: sat_h_to_ub:
; CHECK-NOT: extractu
; CHECK-NOT: satub
; CHECK: r0 = vsathub(r1:0)
define <4 x i8> @sat_h_to_ub(<4 x i16> %a) {
  %mn = call <4 x i16> @llvm.smin.v4i16(<4 x i16> %a, <4 x i16> splat(i16 255))
  %mx = call <4 x i16> @llvm.smax.v4i16(<4 x i16> %mn, <4 x i16> zeroinitializer)
  %t = trunc <4 x i16> %mx to <4 x i8>
  ret <4 x i8> %t
}

; ---------------------------------------------------------------------------
; Signed word -> signed halfword: S2_vsatwh.
; ---------------------------------------------------------------------------

; CHECK-LABEL: sat_w_to_h:
; CHECK-NOT: sath
; CHECK: r0 = vsatwh(r1:0)
define <2 x i16> @sat_w_to_h(<2 x i32> %a) {
  %mx = call <2 x i32> @llvm.smax.v2i32(<2 x i32> %a, <2 x i32> splat(i32 -32768))
  %mn = call <2 x i32> @llvm.smin.v2i32(<2 x i32> %mx, <2 x i32> splat(i32 32767))
  %t = trunc <2 x i32> %mn to <2 x i16>
  ret <2 x i16> %t
}

; ---------------------------------------------------------------------------
; Signed word -> unsigned halfword: S2_vsatwuh.
; ---------------------------------------------------------------------------

; CHECK-LABEL: sat_w_to_uh:
; CHECK-NOT: satuh
; CHECK: r0 = vsatwuh(r1:0)
define <2 x i16> @sat_w_to_uh(<2 x i32> %a) {
  %mn = call <2 x i32> @llvm.smin.v2i32(<2 x i32> %a, <2 x i32> splat(i32 65535))
  %mx = call <2 x i32> @llvm.smax.v2i32(<2 x i32> %mn, <2 x i32> zeroinitializer)
  %t = trunc <2 x i32> %mx to <2 x i16>
  ret <2 x i16> %t
}

; ---------------------------------------------------------------------------
; The saturated value feeding a store, which is the shape a real pack loop
; produces.  New-value store formation must still work.
; ---------------------------------------------------------------------------

; CHECK-LABEL: st_sat_h_to_b:
; CHECK: vsathb(r1:0)
define void @st_sat_h_to_b(<4 x i16> %a, ptr %p) {
  %mx = call <4 x i16> @llvm.smax.v4i16(<4 x i16> %a, <4 x i16> splat(i16 -128))
  %mn = call <4 x i16> @llvm.smin.v4i16(<4 x i16> %mx, <4 x i16> splat(i16 127))
  %t = trunc <4 x i16> %mn to <4 x i8>
  store <4 x i8> %t, ptr %p
  ret void
}

; ---------------------------------------------------------------------------
; Negative cases.
; ---------------------------------------------------------------------------

; An unsigned-input saturation is a bare umin with no lower clamp, so the
; input is interpreted as unsigned.  vsathub clamps a *signed* input and maps
; negatives to 0, which would give 0 instead of 255 for an input of 0xffff.
; The unsigned min must be kept instead.
; CHECK-LABEL: umin_clamp_keeps_unsigned:
; CHECK-NOT: vsat
; CHECK: vminuh(
; CHECK: vtrunehb(
define <4 x i8> @umin_clamp_keeps_unsigned(<4 x i16> %a) {
  %mn = call <4 x i16> @llvm.umin.v4i16(<4 x i16> %a, <4 x i16> splat(i16 255))
  %t = trunc <4 x i16> %mn to <4 x i8>
  ret <4 x i8> %t
}

; Clamping to bounds that are not the destination type's limits is not a
; saturating narrow.
; CHECK-LABEL: wrong_bounds:
; CHECK-NOT: vsat
; CHECK: vmaxh(
; CHECK: vminh(
define <4 x i8> @wrong_bounds(<4 x i16> %a) {
  %mx = call <4 x i16> @llvm.smax.v4i16(<4 x i16> %a, <4 x i16> splat(i16 -100))
  %mn = call <4 x i16> @llvm.smin.v4i16(<4 x i16> %mx, <4 x i16> splat(i16 100))
  %t = trunc <4 x i16> %mn to <4 x i8>
  ret <4 x i8> %t
}

; A plain truncate with no clamp keeps its existing lowering.
; CHECK-LABEL: trunc_no_sat:
; CHECK-NOT: vsat
; CHECK: r0 = vtrunehb(r1:0)
define <4 x i8> @trunc_no_sat(<4 x i16> %a) {
  %t = trunc <4 x i16> %a to <4 x i8>
  ret <4 x i8> %t
}

; A clamp to the range of a predicate-vector element followed by a truncate to
; that predicate vector also matches the generic saturating-truncate shape, but
; there is no instruction for it.  It must keep its generic lowering instead of
; forming an unselectable truncate_ssat_s/u to v4i1/v2i1.
; CHECK-LABEL: sat_h_to_v4i1:
; CHECK-NOT: vsat
; CHECK: jumpr r31
define <4 x i1> @sat_h_to_v4i1(<4 x i16> %a) {
  %x = call <4 x i16> @llvm.smax.v4i16(<4 x i16> %a, <4 x i16> splat (i16 -1))
  %y = call <4 x i16> @llvm.smin.v4i16(<4 x i16> %x, <4 x i16> splat (i16 0))
  %t = trunc <4 x i16> %y to <4 x i1>
  ret <4 x i1> %t
}

; CHECK-LABEL: usat_w_to_v2i1:
; CHECK-NOT: vsat
; CHECK: jumpr r31
define <2 x i1> @usat_w_to_v2i1(<2 x i32> %a) {
  %x = call <2 x i32> @llvm.smax.v2i32(<2 x i32> %a, <2 x i32> splat (i32 0))
  %y = call <2 x i32> @llvm.smin.v2i32(<2 x i32> %x, <2 x i32> splat (i32 1))
  %t = trunc <2 x i32> %y to <2 x i1>
  ret <2 x i1> %t
}

declare <4 x i16> @llvm.smax.v4i16(<4 x i16>, <4 x i16>)
declare <4 x i16> @llvm.smin.v4i16(<4 x i16>, <4 x i16>)
declare <4 x i16> @llvm.umin.v4i16(<4 x i16>, <4 x i16>)
declare <2 x i32> @llvm.smax.v2i32(<2 x i32>, <2 x i32>)
declare <2 x i32> @llvm.smin.v2i32(<2 x i32>, <2 x i32>)
