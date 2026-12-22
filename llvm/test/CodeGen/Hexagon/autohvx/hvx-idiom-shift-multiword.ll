; RUN: llc -mtriple=hexagon < %s | FileCheck %s

; HvxIdioms lowers a widening multiply followed by a shift right by forming the
; exact product in 32-bit words and extracting the shifted result out of it.
; That is only the value the source shifted when the product fits in the type
; of the multiplication, and the words above the product have to be filled the
; way the original shift filled them.

target triple = "hexagon"

; The multiply is not widening: the source truncated the product to 32 bits
; before shifting, so bits of the exact product above bit 32 must not be
; shifted into the result. The idiom does not apply, and a plain 32-bit
; multiply and shift is expected instead of the word extraction (vasrinto).
; CHECK-LABEL: f0:
; CHECK: vmpyie
; CHECK-NOT: vasrinto
define void @f0(ptr %a0, ptr %a1, ptr %a2) #0 {
b0:
  %v0 = load <32 x i32>, ptr %a0, align 128
  %v1 = load <32 x i32>, ptr %a1, align 128
  %v2 = mul <32 x i32> %v0, %v1
  %v3 = lshr <32 x i32> %v2, splat (i32 8)
  store <32 x i32> %v3, ptr %a2, align 128
  ret void
}

; Same for a 64-bit multiply whose operands need all 64 bits: the product needs
; 128 and the source kept 64, so the words the extraction would read are ones
; the source discarded.
; CHECK-LABEL: f1:
; CHECK-NOT: vasrinto
define void @f1(ptr %a0, ptr %a1, ptr %a2) #0 {
b0:
  %v0 = load <32 x i64>, ptr %a0, align 128
  %v1 = load <32 x i64>, ptr %a1, align 128
  %v2 = mul <32 x i64> %v0, %v1
  %v3 = lshr <32 x i64> %v2, splat (i64 40)
  store <32 x i64> %v3, ptr %a2, align 128
  ret void
}

; A plain unsigned multiply-high whose result is used as i64: the shift drops a
; whole word, so the high word of the result is not part of the product. A
; logical shift brings in zeros there, so no sign fill (vasr by 31) may appear.
; CHECK-LABEL: f2:
; CHECK: vmpye
; CHECK-NOT: vasr
define void @f2(ptr %a0, ptr %a1, ptr %a2) #0 {
b0:
  %v0 = load <32 x i32>, ptr %a0, align 128
  %v1 = load <32 x i32>, ptr %a1, align 128
  %v2 = zext <32 x i32> %v0 to <32 x i64>
  %v3 = zext <32 x i32> %v1 to <32 x i64>
  %v4 = mul <32 x i64> %v2, %v3
  %v5 = lshr <32 x i64> %v4, splat (i64 32)
  store <32 x i64> %v5, ptr %a2, align 128
  ret void
}

; A widening multiply still gets the idiom: the product fits in the i64 the
; source shifted, so the extraction is valid.
; CHECK-LABEL: f3:
; CHECK: vmpye
; CHECK: vlsr
define <32 x i32> @f3(<32 x i32> %a0, <32 x i32> %a1) #0 {
b0:
  %v0 = zext <32 x i32> %a0 to <32 x i64>
  %v1 = zext <32 x i32> %a1 to <32 x i64>
  %v2 = mul <32 x i64> %v0, %v1
  %v3 = lshr <32 x i64> %v2, splat (i64 33)
  %v4 = trunc <32 x i64> %v3 to <32 x i32>
  ret <32 x i32> %v4
}

attributes #0 = { nounwind "target-cpu"="hexagonv73" "target-features"="+hvxv73,+hvx-length128b,-packets" }
