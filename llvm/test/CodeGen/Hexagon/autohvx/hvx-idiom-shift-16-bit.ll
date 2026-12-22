; RUN: llc -mtriple=hexagon < %s | FileCheck %s

; The Width <= 16 path of HvxIdioms computes the exact 32-bit product, shifts
; it, and truncates to 16 bits; the bits above that come from the extension at
; the end of processFxpMul. Both the shift and that extension have to follow
; the shift in the source, not the signedness of the multiply operands: an
; unsigned product still has its top bit replicated by an arithmetic shift,
; and a signed one still gets zeros from a logical shift.
;
; The results are used as i32 here (no truncation back to i16), so the bits
; above the shifted product are observable in the widening unpack.

target triple = "hexagon"

; Unsigned operands, logical shift: zero-extend.
; CHECK-LABEL: f0:
; CHECK: vmpy(v{{[0-9]+}}.uh,v{{[0-9]+}}.uh):>>16
; CHECK: vunpack(v{{[0-9]+}}.uh)
define void @f0(ptr %o, ptr %a, ptr %b) #0 {
b0:
  %v0 = load <64 x i16>, ptr %a, align 128
  %v1 = load <64 x i16>, ptr %b, align 128
  %v2 = zext <64 x i16> %v0 to <64 x i32>
  %v3 = zext <64 x i16> %v1 to <64 x i32>
  %v4 = mul <64 x i32> %v2, %v3
  %v5 = lshr <64 x i32> %v4, splat (i32 16)
  store <64 x i32> %v5, ptr %o, align 128
  ret void
}

; Unsigned operands, arithmetic shift: the top bit of the product is a value
; bit, and the shift replicates it, so this must sign-extend.
; CHECK-LABEL: f1:
; CHECK: vmpy(v{{[0-9]+}}.uh,v{{[0-9]+}}.uh):>>16
; CHECK: vunpack(v{{[0-9]+}}.h)
define void @f1(ptr %o, ptr %a, ptr %b) #0 {
b0:
  %v0 = load <64 x i16>, ptr %a, align 128
  %v1 = load <64 x i16>, ptr %b, align 128
  %v2 = zext <64 x i16> %v0 to <64 x i32>
  %v3 = zext <64 x i16> %v1 to <64 x i32>
  %v4 = mul <64 x i32> %v2, %v3
  %v5 = ashr <64 x i32> %v4, splat (i32 16)
  store <64 x i32> %v5, ptr %o, align 128
  ret void
}

; Signed operands, arithmetic shift: sign-extend.
; CHECK-LABEL: f2:
; CHECK: vunpack(v{{[0-9]+}}.h)
define void @f2(ptr %o, ptr %a, ptr %b) #0 {
b0:
  %v0 = load <64 x i16>, ptr %a, align 128
  %v1 = load <64 x i16>, ptr %b, align 128
  %v2 = sext <64 x i16> %v0 to <64 x i32>
  %v3 = sext <64 x i16> %v1 to <64 x i32>
  %v4 = mul <64 x i32> %v2, %v3
  %v5 = ashr <64 x i32> %v4, splat (i32 16)
  store <64 x i32> %v5, ptr %o, align 128
  ret void
}

; Signed operands, logical shift: no sign bits may appear above the product.
; CHECK-LABEL: f3:
; CHECK: vunpack(v{{[0-9]+}}.uh)
define void @f3(ptr %o, ptr %a, ptr %b) #0 {
b0:
  %v0 = load <64 x i16>, ptr %a, align 128
  %v1 = load <64 x i16>, ptr %b, align 128
  %v2 = sext <64 x i16> %v0 to <64 x i32>
  %v3 = sext <64 x i16> %v1 to <64 x i32>
  %v4 = mul <64 x i32> %v2, %v3
  %v5 = lshr <64 x i32> %v4, splat (i32 16)
  store <64 x i32> %v5, ptr %o, align 128
  ret void
}

; Shift wider than the element: the result keeps enough sign bits that the
; 16-bit round trip folds away, and the 32-bit word shift itself is what has
; to match the source shift.
; CHECK-LABEL: f4:
; CHECK: vasr
; CHECK-NOT: vlsr
define void @f4(ptr %o, ptr %a, ptr %b) #0 {
b0:
  %v0 = load <64 x i16>, ptr %a, align 128
  %v1 = load <64 x i16>, ptr %b, align 128
  %v2 = zext <64 x i16> %v0 to <64 x i32>
  %v3 = zext <64 x i16> %v1 to <64 x i32>
  %v4 = mul <64 x i32> %v2, %v3
  %v5 = ashr <64 x i32> %v4, splat (i32 20)
  store <64 x i32> %v5, ptr %o, align 128
  ret void
}

; Same shape with a logical shift: must be a logical word shift.
; CHECK-LABEL: f5:
; CHECK: vlsr
; CHECK-NOT: vasr
define void @f5(ptr %o, ptr %a, ptr %b) #0 {
b0:
  %v0 = load <64 x i16>, ptr %a, align 128
  %v1 = load <64 x i16>, ptr %b, align 128
  %v2 = sext <64 x i16> %v0 to <64 x i32>
  %v3 = sext <64 x i16> %v1 to <64 x i32>
  %v4 = mul <64 x i32> %v2, %v3
  %v5 = lshr <64 x i32> %v4, splat (i32 20)
  store <64 x i32> %v5, ptr %o, align 128
  ret void
}

attributes #0 = { nounwind "target-cpu"="hexagonv73" "target-features"="+hvxv73,+hvx-length128b,-packets" }
