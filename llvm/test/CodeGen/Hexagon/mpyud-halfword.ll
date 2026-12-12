; RUN: llc -mtriple=hexagon < %s | FileCheck %s

; i64 unsigned widening halfword multiplies: verify the dedicated
; mpyu(Rs.[lh],Rt.[lh]) doubleword forms (M2_mpyud_*) and their +=/-=
; accumulate variants are selected, instead of routing the halfword
; extraction through zxth/lsr + a 32x32 mpyu (or full dpmpyuu).
;
; .l = (zext (and X, 0xffff))  -> low 16 bits, zero-extended
; .h = (zext (srl X, 16))      -> high 16 bits, zero-extended

; --- base mul: ll / hh / lh / hl ------------------------------------------

; CHECK-LABEL: ud_ll:
; CHECK: r{{[0-9]+}}:{{[0-9]+}} = mpyu(r{{[0-9]+}}.l,r{{[0-9]+}}.l)
; CHECK-NOT: zxth
; CHECK-NOT: mpyu(r{{[0-9]+}},r{{[0-9]+}})
define i64 @ud_ll(i32 %a, i32 %b) {
  %al = and i32 %a, 65535
  %bl = and i32 %b, 65535
  %ae = zext i32 %al to i64
  %be = zext i32 %bl to i64
  %m = mul i64 %ae, %be
  ret i64 %m
}

; CHECK-LABEL: ud_hh:
; CHECK: r{{[0-9]+}}:{{[0-9]+}} = mpyu(r{{[0-9]+}}.h,r{{[0-9]+}}.h)
; CHECK-NOT: vlsrw
; CHECK-NOT: lsr(
define i64 @ud_hh(i32 %a, i32 %b) {
  %ah = lshr i32 %a, 16
  %bh = lshr i32 %b, 16
  %ae = zext i32 %ah to i64
  %be = zext i32 %bh to i64
  %m = mul i64 %ae, %be
  ret i64 %m
}

; CHECK-LABEL: ud_lh:
; CHECK: r{{[0-9]+}}:{{[0-9]+}} = mpyu(r{{[0-9]+}}.l,r{{[0-9]+}}.h)
; CHECK-NOT: zxth
define i64 @ud_lh(i32 %a, i32 %b) {
  %al = and i32 %a, 65535
  %bh = lshr i32 %b, 16
  %ae = zext i32 %al to i64
  %be = zext i32 %bh to i64
  %m = mul i64 %ae, %be
  ret i64 %m
}

; CHECK-LABEL: ud_hl:
; CHECK: r{{[0-9]+}}:{{[0-9]+}} = mpyu(r{{[0-9]+}}.h,r{{[0-9]+}}.l)
; CHECK-NOT: zxth
define i64 @ud_hl(i32 %a, i32 %b) {
  %ah = lshr i32 %a, 16
  %bl = and i32 %b, 65535
  %ae = zext i32 %ah to i64
  %be = zext i32 %bl to i64
  %m = mul i64 %ae, %be
  ret i64 %m
}

; --- accumulate (+=) ------------------------------------------------------

; CHECK-LABEL: ud_acc_ll:
; CHECK: r{{[0-9]+}}:{{[0-9]+}} += mpyu(r{{[0-9]+}}.l,r{{[0-9]+}}.l)
define i64 @ud_acc_ll(i64 %x, i32 %a, i32 %b) {
  %al = and i32 %a, 65535
  %bl = and i32 %b, 65535
  %ae = zext i32 %al to i64
  %be = zext i32 %bl to i64
  %m = mul i64 %ae, %be
  %r = add i64 %x, %m
  ret i64 %r
}

; CHECK-LABEL: ud_acc_hh:
; CHECK: r{{[0-9]+}}:{{[0-9]+}} += mpyu(r{{[0-9]+}}.h,r{{[0-9]+}}.h)
define i64 @ud_acc_hh(i64 %x, i32 %a, i32 %b) {
  %ah = lshr i32 %a, 16
  %bh = lshr i32 %b, 16
  %ae = zext i32 %ah to i64
  %be = zext i32 %bh to i64
  %m = mul i64 %ae, %be
  %r = add i64 %x, %m
  ret i64 %r
}

; CHECK-LABEL: ud_acc_lh:
; CHECK: r{{[0-9]+}}:{{[0-9]+}} += mpyu(r{{[0-9]+}}.l,r{{[0-9]+}}.h)
define i64 @ud_acc_lh(i64 %x, i32 %a, i32 %b) {
  %al = and i32 %a, 65535
  %bh = lshr i32 %b, 16
  %ae = zext i32 %al to i64
  %be = zext i32 %bh to i64
  %m = mul i64 %ae, %be
  %r = add i64 %x, %m
  ret i64 %r
}

; CHECK-LABEL: ud_acc_hl:
; CHECK: r{{[0-9]+}}:{{[0-9]+}} += mpyu(r{{[0-9]+}}.h,r{{[0-9]+}}.l)
define i64 @ud_acc_hl(i64 %x, i32 %a, i32 %b) {
  %ah = lshr i32 %a, 16
  %bl = and i32 %b, 65535
  %ae = zext i32 %ah to i64
  %be = zext i32 %bl to i64
  %m = mul i64 %ae, %be
  %r = add i64 %x, %m
  ret i64 %r
}

; --- negate-accumulate (-=) -----------------------------------------------

; CHECK-LABEL: ud_nac_ll:
; CHECK: r{{[0-9]+}}:{{[0-9]+}} -= mpyu(r{{[0-9]+}}.l,r{{[0-9]+}}.l)
define i64 @ud_nac_ll(i64 %x, i32 %a, i32 %b) {
  %al = and i32 %a, 65535
  %bl = and i32 %b, 65535
  %ae = zext i32 %al to i64
  %be = zext i32 %bl to i64
  %m = mul i64 %ae, %be
  %r = sub i64 %x, %m
  ret i64 %r
}

; CHECK-LABEL: ud_nac_hl:
; CHECK: r{{[0-9]+}}:{{[0-9]+}} -= mpyu(r{{[0-9]+}}.h,r{{[0-9]+}}.l)
define i64 @ud_nac_hl(i64 %x, i32 %a, i32 %b) {
  %ah = lshr i32 %a, 16
  %bl = and i32 %b, 65535
  %ae = zext i32 %ah to i64
  %be = zext i32 %bl to i64
  %m = mul i64 %ae, %be
  %r = sub i64 %x, %m
  ret i64 %r
}

; CHECK-LABEL: ud_nac_hh:
; CHECK: r{{[0-9]+}}:{{[0-9]+}} -= mpyu(r{{[0-9]+}}.h,r{{[0-9]+}}.h)
define i64 @ud_nac_hh(i64 %x, i32 %a, i32 %b) {
  %ah = lshr i32 %a, 16
  %bh = lshr i32 %b, 16
  %ae = zext i32 %ah to i64
  %be = zext i32 %bh to i64
  %m = mul i64 %ae, %be
  %r = sub i64 %x, %m
  ret i64 %r
}

; CHECK-LABEL: ud_nac_lh:
; CHECK: r{{[0-9]+}}:{{[0-9]+}} -= mpyu(r{{[0-9]+}}.l,r{{[0-9]+}}.h)
define i64 @ud_nac_lh(i64 %x, i32 %a, i32 %b) {
  %al = and i32 %a, 65535
  %bh = lshr i32 %b, 16
  %ae = zext i32 %al to i64
  %be = zext i32 %bh to i64
  %m = mul i64 %ae, %be
  %r = sub i64 %x, %m
  ret i64 %r
}

; --- guards on the accumulate fusion and on the halfword shapes -----------

; The MAC fusion must not duplicate work.  Here the product has a second
; consumer (the store), so fusing the += form would leave the standalone
; mpyu live as well and compute the product twice.  The Su<Mul> (one-use)
; guard on the acc/nac patterns prevents that: expect exactly one mpyu,
; feeding both the store and a plain 64-bit add.
; CHECK-LABEL: ud_acc_multiuse:
; CHECK-NOT: += mpyu
; CHECK: r{{[0-9]+}}:{{[0-9]+}} = mpyu(r{{[0-9]+}}.l,r{{[0-9]+}}.l)
; CHECK-NOT: mpyu(
define i64 @ud_acc_multiuse(i64 %x, i32 %a, i32 %b, ptr %p) {
  %al = and i32 %a, 65535
  %bl = and i32 %b, 65535
  %ae = zext i32 %al to i64
  %be = zext i32 %bl to i64
  %m = mul i64 %ae, %be
  %r = add i64 %x, %m
  store i64 %m, ptr %p
  ret i64 %r
}

; Same for the negating form.
; CHECK-LABEL: ud_nac_multiuse:
; CHECK-NOT: -= mpyu
; CHECK: r{{[0-9]+}}:{{[0-9]+}} = mpyu(r{{[0-9]+}}.h,r{{[0-9]+}}.h)
; CHECK-NOT: mpyu(
define i64 @ud_nac_multiuse(i64 %x, i32 %a, i32 %b, ptr %p) {
  %ah = lshr i32 %a, 16
  %bh = lshr i32 %b, 16
  %ae = zext i32 %ah to i64
  %be = zext i32 %bh to i64
  %m = mul i64 %ae, %be
  %r = sub i64 %x, %m
  store i64 %m, ptr %p
  ret i64 %r
}

; Negative tests: Lzxth / Hzxth name an exact 0xffff mask and an exact
; shift-by-16.  A narrower mask or a different shift amount is not a
; halfword and must not select a mpyud form.
; CHECK-LABEL: ud_mask255_not_halfword:
; CHECK-NOT: mpyu(r{{[0-9]+}}.
define i64 @ud_mask255_not_halfword(i32 %a, i32 %b) {
  %al = and i32 %a, 255
  %bl = and i32 %b, 255
  %ae = zext i32 %al to i64
  %be = zext i32 %bl to i64
  %m = mul i64 %ae, %be
  ret i64 %m
}

; CHECK-LABEL: ud_shr17_not_halfword:
; CHECK-NOT: mpyu(r{{[0-9]+}}.
define i64 @ud_shr17_not_halfword(i32 %a, i32 %b) {
  %ah = lshr i32 %a, 17
  %bh = lshr i32 %b, 17
  %ae = zext i32 %ah to i64
  %be = zext i32 %bh to i64
  %m = mul i64 %ae, %be
  ret i64 %m
}

; Signed halves must not pick the unsigned mpyud: (ashr X,16) sign-extended
; is a signed halfword, so the signed mpy form is required.
; CHECK-LABEL: ud_sext_halves_stay_signed:
; CHECK-NOT: mpyu
define i64 @ud_sext_halves_stay_signed(i32 %a, i32 %b) {
  %ah = ashr i32 %a, 16
  %bh = ashr i32 %b, 16
  %ae = sext i32 %ah to i64
  %be = sext i32 %bh to i64
  %m = mul i64 %ae, %be
  ret i64 %m
}

; A full 32x32 unsigned widening multiply has no halfword form.
; CHECK-LABEL: ud_full32_stays_wide:
; CHECK: r{{[0-9]+}}:{{[0-9]+}} = mpyu(r{{[0-9]+}},r{{[0-9]+}})
define i64 @ud_full32_stays_wide(i32 %a, i32 %b) {
  %ae = zext i32 %a to i64
  %be = zext i32 %b to i64
  %m = mul i64 %ae, %be
  ret i64 %m
}
