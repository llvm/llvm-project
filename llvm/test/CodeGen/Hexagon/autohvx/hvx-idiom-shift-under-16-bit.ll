; RUN: llc -mtriple=hexagon < %s | FileCheck %s

; The Width <= 16 path of HvxIdioms narrows the shifted product back to 16-bit
; elements. That only works when at least Width fraction bits are dropped: the
; product of two 16-bit values takes 32 bits, so a shorter shift leaves a
; result that does not fit, and truncating it discards bits that belong to the
; result. Such multiplications have to keep full precision.

target triple = "hexagon"

; Logical shift shorter than the element width: the 32-bit shifted product is
; the result, so it must not be masked back down to 16 bits.
; CHECK-LABEL: f0:
; CHECK: vmpy(v{{[0-9]+}}.uh,v{{[0-9]+}}.uh)
; CHECK: vlsr
; CHECK-NOT: vand
define void @f0(ptr %a0, ptr %a1, ptr %a2) #0 {
b0:
  %v0 = load <64 x i16>, ptr %a0, align 128
  %v1 = load <64 x i16>, ptr %a1, align 128
  %v2 = zext <64 x i16> %v0 to <64 x i32>
  %v3 = zext <64 x i16> %v1 to <64 x i32>
  %v4 = mul <64 x i32> %v2, %v3
  %v5 = lshr <64 x i32> %v4, splat (i32 8)
  store <64 x i32> %v5, ptr %a2, align 128
  ret void
}

; Same with an arithmetic shift.
; CHECK-LABEL: f1:
; CHECK: vmpy(v{{[0-9]+}}.h,v{{[0-9]+}}.h)
; CHECK: vasr
; CHECK-NOT: vand
define void @f1(ptr %a0, ptr %a1, ptr %a2) #0 {
b0:
  %v0 = load <64 x i16>, ptr %a0, align 128
  %v1 = load <64 x i16>, ptr %a1, align 128
  %v2 = sext <64 x i16> %v0 to <64 x i32>
  %v3 = sext <64 x i16> %v1 to <64 x i32>
  %v4 = mul <64 x i32> %v2, %v3
  %v5 = ashr <64 x i32> %v4, splat (i32 8)
  store <64 x i32> %v5, ptr %a2, align 128
  ret void
}

; Here the multiply itself is 16-bit, so the source truncated the product
; before shifting it and the full product is not the value being shifted.
; The idiom does not apply: a plain 16-bit multiply and shift is expected.
; CHECK-LABEL: f2:
; CHECK: vmpyi(v{{[0-9]+}}.h,v{{[0-9]+}}.h)
; CHECK: vlsr
; CHECK-NOT: vshuff
define void @f2(ptr %a0, ptr %a1, ptr %a2) #0 {
b0:
  %v0 = load <64 x i16>, ptr %a0, align 128
  %v1 = load <64 x i16>, ptr %a1, align 128
  %v2 = mul <64 x i16> %v0, %v1
  %v3 = lshr <64 x i16> %v2, splat (i16 8)
  store <64 x i16> %v3, ptr %a2, align 128
  ret void
}

; A shift of at least the element width still narrows: the result fits in
; 16 bits, so the packed form is expected here.
; CHECK-LABEL: f3:
; CHECK: vmpy(v{{[0-9]+}}.uh,v{{[0-9]+}}.uh):>>16
define void @f3(ptr %a0, ptr %a1, ptr %a2) #0 {
b0:
  %v0 = load <64 x i16>, ptr %a0, align 128
  %v1 = load <64 x i16>, ptr %a1, align 128
  %v2 = zext <64 x i16> %v0 to <64 x i32>
  %v3 = zext <64 x i16> %v1 to <64 x i32>
  %v4 = mul <64 x i32> %v2, %v3
  %v5 = lshr <64 x i32> %v4, splat (i32 16)
  %v6 = trunc <64 x i32> %v5 to <64 x i16>
  store <64 x i16> %v6, ptr %a2, align 128
  ret void
}

attributes #0 = { nounwind "target-cpu"="hexagonv73" "target-features"="+hvxv73,+hvx-length128b,-packets" }
