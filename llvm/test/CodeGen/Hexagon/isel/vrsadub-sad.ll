; Sum of absolute differences of unsigned bytes reduced into i32: A2_vrsadub.
;
; A VECREDUCE_ADD over abs(sub(zext v8i8, zext v8i8)) is an eight-way unsigned
; SAD.  vrsadub sums the four low-byte and four high-byte absolute differences
; into the two words of a pair, so the full reduction is that instruction plus
; one add of the two words -- two packets instead of the abs/zext/vadd ladder.
;
; RUN: llc -mtriple=hexagon -mcpu=hexagonv79 -O2 < %s | FileCheck %s

declare i32 @llvm.vector.reduce.add.v8i32(<8 x i32>)
declare <8 x i32> @llvm.abs.v8i32(<8 x i32>, i1)

; ---------------------------------------------------------------------------
; Unsigned SAD: zero-extended operands -> vrsadub + add.
; ---------------------------------------------------------------------------

; CHECK-LABEL: sad8b_unsigned:
; CHECK-NOT: vabsdiff
; CHECK: r1:0 = vrsadub(r1:0,r3:2)
; CHECK: r0 = add(r0,r1)
define i32 @sad8b_unsigned(<8 x i8> %a, <8 x i8> %b) {
  %za = zext <8 x i8> %a to <8 x i32>
  %zb = zext <8 x i8> %b to <8 x i32>
  %d = sub <8 x i32> %za, %zb
  %ad = call <8 x i32> @llvm.abs.v8i32(<8 x i32> %d, i1 false)
  %r = call i32 @llvm.vector.reduce.add.v8i32(<8 x i32> %ad)
  ret i32 %r
}

; The absolute difference is symmetric, so swapping the operands of the
; subtract must still select vrsadub.
; CHECK-LABEL: sad8b_swapped:
; CHECK: vrsadub(
define i32 @sad8b_swapped(<8 x i8> %a, <8 x i8> %b) {
  %za = zext <8 x i8> %a to <8 x i32>
  %zb = zext <8 x i8> %b to <8 x i32>
  %d = sub <8 x i32> %zb, %za
  %ad = call <8 x i32> @llvm.abs.v8i32(<8 x i32> %d, i1 false)
  %r = call i32 @llvm.vector.reduce.add.v8i32(<8 x i32> %ad)
  ret i32 %r
}

; ---------------------------------------------------------------------------
; Negative cases.
; ---------------------------------------------------------------------------

; vrsadub is unsigned: the absolute difference is over the unsigned byte
; values.  Sign-extended operands compute a *signed* absolute difference,
; which differs whenever a byte has its high bit set, so it must not select
; vrsadub.
; CHECK-LABEL: sad8b_signed:
; CHECK-NOT: vrsadub
define i32 @sad8b_signed(<8 x i8> %a, <8 x i8> %b) {
  %sa = sext <8 x i8> %a to <8 x i32>
  %sb = sext <8 x i8> %b to <8 x i32>
  %d = sub <8 x i32> %sa, %sb
  %ad = call <8 x i32> @llvm.abs.v8i32(<8 x i32> %d, i1 false)
  %r = call i32 @llvm.vector.reduce.add.v8i32(<8 x i32> %ad)
  ret i32 %r
}

; A plain reduce-add of a byte difference with no absolute value is not a SAD.
; CHECK-LABEL: sum_diff_no_abs:
; CHECK-NOT: vrsadub
define i32 @sum_diff_no_abs(<8 x i8> %a, <8 x i8> %b) {
  %za = zext <8 x i8> %a to <8 x i32>
  %zb = zext <8 x i8> %b to <8 x i32>
  %d = sub <8 x i32> %za, %zb
  %r = call i32 @llvm.vector.reduce.add.v8i32(<8 x i32> %d)
  ret i32 %r
}
