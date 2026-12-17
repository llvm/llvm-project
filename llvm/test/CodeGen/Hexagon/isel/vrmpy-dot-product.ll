; Vector reduce-multiply ("dot product") selection on the non-HVX scalar path.
;
; A VECREDUCE_ADD over a widening multiply of two extended narrow vectors is a
; dot product.  Hexagon has three reduce-multiply instructions for this shape:
;
;   vrmpyh   -- signed 4-way 16x16 -> i64
;   vrmpybu  -- unsigned 8-way 8x8, two 4-way sums in a pair
;   vrmpybsu -- signed(Rss) x unsigned(Rtt) 8-way 8x8, two 4-way sums in a pair
;
; vrmpyh's i64 result is exact, so it folds directly.  The byte forms produce a
; register pair (low word = sum of the low four products, high word = sum of the
; high four), so the full eight-way scalar reduction is the instruction plus one
; add of the two words; both words and their sum stay well within i32.
;
; RUN: llc -mtriple=hexagon -mcpu=hexagonv79 -O2 < %s | FileCheck %s

declare i64 @llvm.vector.reduce.add.v4i64(<4 x i64>)
declare i32 @llvm.vector.reduce.add.v4i32(<4 x i32>)
declare i32 @llvm.vector.reduce.add.v8i32(<8 x i32>)

; ---------------------------------------------------------------------------
; Halfword: signed 4-way dot product reduced into i64 -> vrmpyh.
; ---------------------------------------------------------------------------

; CHECK-LABEL: dot4h_signed:
; CHECK-NOT: vlsr
; CHECK-NOT: mpyi
; CHECK: r1:0 = vrmpyh(r1:0,r3:2)
define i64 @dot4h_signed(<4 x i16> %a, <4 x i16> %b) {
  %sa = sext <4 x i16> %a to <4 x i64>
  %sb = sext <4 x i16> %b to <4 x i64>
  %m = mul <4 x i64> %sa, %sb
  %r = call i64 @llvm.vector.reduce.add.v4i64(<4 x i64> %m)
  ret i64 %r
}

; The multiply is commutative; the reversed operand order must select the
; same instruction.
; CHECK-LABEL: dot4h_signed_commuted:
; CHECK: vrmpyh(
define i64 @dot4h_signed_commuted(<4 x i16> %a, <4 x i16> %b) {
  %sa = sext <4 x i16> %a to <4 x i64>
  %sb = sext <4 x i16> %b to <4 x i64>
  %m = mul <4 x i64> %sb, %sa
  %r = call i64 @llvm.vector.reduce.add.v4i64(<4 x i64> %m)
  ret i64 %r
}

; vrmpyh is a *signed* dot product.  Zero-extended (unsigned) operands must
; not select it -- there is no unsigned halfword reduce on this path.
; CHECK-LABEL: dot4h_unsigned:
; CHECK-NOT: vrmpyh
; CHECK: mpyu(
define i64 @dot4h_unsigned(<4 x i16> %a, <4 x i16> %b) {
  %za = zext <4 x i16> %a to <4 x i64>
  %zb = zext <4 x i16> %b to <4 x i64>
  %m = mul <4 x i64> %za, %zb
  %r = call i64 @llvm.vector.reduce.add.v4i64(<4 x i64> %m)
  ret i64 %r
}

; One signed, one unsigned halfword operand matches no reduce form.
; CHECK-LABEL: dot4h_mixed:
; CHECK-NOT: vrmpyh
define i64 @dot4h_mixed(<4 x i16> %a, <4 x i16> %b) {
  %sa = sext <4 x i16> %a to <4 x i64>
  %zb = zext <4 x i16> %b to <4 x i64>
  %m = mul <4 x i64> %sa, %zb
  %r = call i64 @llvm.vector.reduce.add.v4i64(<4 x i64> %m)
  ret i64 %r
}

; A reduction into i32 (products kept at 32 bits) is not the 64-bit vrmpyh:
; the accumulation width differs, so it must keep its own lowering.
; CHECK-LABEL: dot4h_i32:
; CHECK-NOT: vrmpyh
define i32 @dot4h_i32(<4 x i16> %a, <4 x i16> %b) {
  %sa = sext <4 x i16> %a to <4 x i32>
  %sb = sext <4 x i16> %b to <4 x i32>
  %m = mul <4 x i32> %sa, %sb
  %r = call i32 @llvm.vector.reduce.add.v4i32(<4 x i32> %m)
  ret i32 %r
}

; ---------------------------------------------------------------------------
; Byte: 8-way dot product reduced into i32 -> vrmpybu / vrmpybsu, then one add.
; ---------------------------------------------------------------------------

; Unsigned * unsigned.
; CHECK-LABEL: dot8b_uu:
; CHECK-NOT: mpyi
; CHECK: r1:0 = vrmpybu(r1:0,r3:2)
; CHECK: r0 = add(r0,r1)
define i32 @dot8b_uu(<8 x i8> %a, <8 x i8> %b) {
  %za = zext <8 x i8> %a to <8 x i32>
  %zb = zext <8 x i8> %b to <8 x i32>
  %m = mul <8 x i32> %za, %zb
  %r = call i32 @llvm.vector.reduce.add.v8i32(<8 x i32> %m)
  ret i32 %r
}

; Signed(Rss) * unsigned(Rtt): the signed operand is already first, so the
; operands keep their order.
; CHECK-LABEL: dot8b_su:
; CHECK: r1:0 = vrmpybsu(r1:0,r3:2)
; CHECK: r0 = add(r0,r1)
define i32 @dot8b_su(<8 x i8> %a, <8 x i8> %b) {
  %sa = sext <8 x i8> %a to <8 x i32>
  %zb = zext <8 x i8> %b to <8 x i32>
  %m = mul <8 x i32> %sa, %zb
  %r = call i32 @llvm.vector.reduce.add.v8i32(<8 x i32> %m)
  ret i32 %r
}

; Unsigned * signed: vrmpybsu needs the signed operand first, so the operands
; must be swapped (signed b in r1:0's position).
; CHECK-LABEL: dot8b_us:
; CHECK: r1:0 = vrmpybsu(r3:2,r1:0)
; CHECK: r0 = add(r0,r1)
define i32 @dot8b_us(<8 x i8> %a, <8 x i8> %b) {
  %za = zext <8 x i8> %a to <8 x i32>
  %sb = sext <8 x i8> %b to <8 x i32>
  %m = mul <8 x i32> %za, %sb
  %r = call i32 @llvm.vector.reduce.add.v8i32(<8 x i32> %m)
  ret i32 %r
}

; Signed * signed bytes: there is no signed*signed byte reduce, so this must
; expand rather than select a wrong-signedness instruction.
; CHECK-LABEL: dot8b_ss:
; CHECK-NOT: vrmpyb
; CHECK: jumpr r31
define i32 @dot8b_ss(<8 x i8> %a, <8 x i8> %b) {
  %sa = sext <8 x i8> %a to <8 x i32>
  %sb = sext <8 x i8> %b to <8 x i32>
  %m = mul <8 x i32> %sa, %sb
  %r = call i32 @llvm.vector.reduce.add.v8i32(<8 x i32> %m)
  ret i32 %r
}
