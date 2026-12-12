; Auto-selection of M2_dpmpyss_rnd_s0 (rounded high word of a 32x32 signed
; multiply): mpy(Rs,Rt):rnd == ((Rs*Rt) + 0x80000000) >> 32.  The rounding
; constant is added to the full 64-bit product, so only the widened
; (sign-extended operand) form may match.
;
; RUN: llc -mtriple=hexagon -mcpu=hexagonv79 -O2 < %s | FileCheck %s

; CHECK-LABEL: mpy_rnd:
; CHECK-NOT: CONST64
; CHECK: r0 = mpy(r0,r1):rnd
define i32 @mpy_rnd(i32 %a, i32 %b) {
  %sa = sext i32 %a to i64
  %sb = sext i32 %b to i64
  %m = mul i64 %sa, %sb
  %r = add i64 %m, 2147483648
  %s = ashr i64 %r, 32
  %t = trunc i64 %s to i32
  ret i32 %t
}

; Extracting the high word with lshr instead of ashr is the same value.
; CHECK-LABEL: mpy_rnd_lshr:
; CHECK: r0 = mpy(r0,r1):rnd
define i32 @mpy_rnd_lshr(i32 %a, i32 %b) {
  %sa = sext i32 %a to i64
  %sb = sext i32 %b to i64
  %m = mul i64 %sa, %sb
  %r = add i64 %m, 2147483648
  %s = lshr i64 %r, 32
  %t = trunc i64 %s to i32
  ret i32 %t
}

; A different rounding constant is not mpy:rnd.
; CHECK-LABEL: mpy_wrong_const:
; CHECK: CONST64(#1073741824)
; CHECK: += mpy(r0,r1)
define i32 @mpy_wrong_const(i32 %a, i32 %b) {
  %sa = sext i32 %a to i64
  %sb = sext i32 %b to i64
  %m = mul i64 %sa, %sb
  %r = add i64 %m, 1073741824
  %s = ashr i64 %r, 32
  %t = trunc i64 %s to i32
  ret i32 %t
}

; Unsigned operands must use the unsigned multiply, not the signed rounded
; one.
; CHECK-LABEL: mpy_rnd_unsigned:
; CHECK: += mpyu(r0,r1)
define i32 @mpy_rnd_unsigned(i32 %a, i32 %b) {
  %za = zext i32 %a to i64
  %zb = zext i32 %b to i64
  %m = mul i64 %za, %zb
  %r = add i64 %m, 2147483648
  %s = lshr i64 %r, 32
  %t = trunc i64 %s to i32
  ret i32 %t
}

; The plain (unrounded) high word still selects mpy_up.
; CHECK-LABEL: mpy_up_no_rnd:
; CHECK-NOT: :rnd
; CHECK: r0 = mpy(r0,r1)
define i32 @mpy_up_no_rnd(i32 %a, i32 %b) {
  %sa = sext i32 %a to i64
  %sb = sext i32 %b to i64
  %m = mul i64 %sa, %sb
  %s = ashr i64 %m, 32
  %t = trunc i64 %s to i32
  ret i32 %t
}

; A product with a second consumer must not be folded into the rounded form,
; which would compute the multiply twice.
; CHECK-LABEL: mpy_rnd_multiuse:
; CHECK: mpy(r0,r1)
define i64 @mpy_rnd_multiuse(i32 %a, i32 %b) {
  %sa = sext i32 %a to i64
  %sb = sext i32 %b to i64
  %m = mul i64 %sa, %sb
  %r = add i64 %m, 2147483648
  %s = ashr i64 %r, 32
  %t = trunc i64 %s to i32
  %e = sext i32 %t to i64
  %u = add i64 %e, %m
  ret i64 %u
}
