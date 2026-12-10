; RUN: llc -mtriple=hexagon < %s | FileCheck %s

; HvxIdioms lowers a widening multiply followed by a shift right into 32-bit
; word operations. The shift of the most significant word of the product is
; the only one that brings in bits from above the product, so it has to match
; the shift in the source: logical shifts in zeros, arithmetic replicates the
; sign bit. Getting this wrong corrupts the result whenever the shift amount
; is not a multiple of 32, which is the sequence emitted for an unsigned
; division by a non-power-of-2 constant ("u / 3").
;
; Note that the choice is driven by the shift, not by the signedness of the
; multiply operands: an unsigned product can still be shifted arithmetically,
; and a signed one logically.

target triple = "hexagon"

; Unsigned operands, logical shift: must be a logical word shift.
; CHECK-LABEL: f0:
; CHECK: vmpye
; CHECK: vlsr
; CHECK-NOT: vasr
define <32 x i32> @f0(<32 x i32> %a0, <32 x i32> %a1) #0 {
b0:
  %v0 = zext <32 x i32> %a0 to <32 x i64>
  %v1 = zext <32 x i32> %a1 to <32 x i64>
  %v2 = mul <32 x i64> %v0, %v1
  %v3 = lshr <32 x i64> %v2, splat (i64 33)
  %v4 = trunc <32 x i64> %v3 to <32 x i32>
  ret <32 x i32> %v4
}

; The same shape with the magic multiplier of an unsigned divide by 3.
; CHECK-LABEL: f1:
; CHECK: vlsr
; CHECK-NOT: vasr
define <32 x i32> @f1(<32 x i32> %a0) #0 {
b0:
  %v0 = zext <32 x i32> %a0 to <32 x i64>
  %v1 = mul <32 x i64> %v0, splat (i64 2863311531)
  %v2 = lshr <32 x i64> %v1, splat (i64 33)
  %v3 = trunc <32 x i64> %v2 to <32 x i32>
  ret <32 x i32> %v3
}

; Signed operands, arithmetic shift: must stay an arithmetic word shift.
; CHECK-LABEL: f2:
; CHECK: vasr
; CHECK-NOT: vlsr
define <32 x i32> @f2(<32 x i32> %a0, <32 x i32> %a1) #0 {
b0:
  %v0 = sext <32 x i32> %a0 to <32 x i64>
  %v1 = sext <32 x i32> %a1 to <32 x i64>
  %v2 = mul <32 x i64> %v0, %v1
  %v3 = ashr <32 x i64> %v2, splat (i64 33)
  %v4 = trunc <32 x i64> %v3 to <32 x i32>
  ret <32 x i32> %v4
}

; Unsigned operands but an arithmetic shift: the product can have its top bit
; set, so the sign bit still has to be replicated.
; CHECK-LABEL: f3:
; CHECK: vasr
; CHECK-NOT: vlsr
define <32 x i32> @f3(<32 x i32> %a0, <32 x i32> %a1) #0 {
b0:
  %v0 = zext <32 x i32> %a0 to <32 x i64>
  %v1 = zext <32 x i32> %a1 to <32 x i64>
  %v2 = mul <32 x i64> %v0, %v1
  %v3 = ashr <32 x i64> %v2, splat (i64 33)
  %v4 = trunc <32 x i64> %v3 to <32 x i32>
  ret <32 x i32> %v4
}

; Signed operands but a logical shift: no sign bits may be shifted in.
; CHECK-LABEL: f4:
; CHECK: vlsr
; CHECK-NOT: vasr
define <32 x i32> @f4(<32 x i32> %a0, <32 x i32> %a1) #0 {
b0:
  %v0 = sext <32 x i32> %a0 to <32 x i64>
  %v1 = sext <32 x i32> %a1 to <32 x i64>
  %v2 = mul <32 x i64> %v0, %v1
  %v3 = lshr <32 x i64> %v2, splat (i64 33)
  %v4 = trunc <32 x i64> %v3 to <32 x i32>
  ret <32 x i32> %v4
}

attributes #0 = { noinline "target-cpu"="hexagonv68" "target-features"="+hvxv68,+hvx-length128b,-packets" }
