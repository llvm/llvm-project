; RUN: llc -mtriple=hexagon < %s | FileCheck %s

; Halfword-multiply ISel coverage: the dedicated 16x16 mpy family of
; instructions (M2_mpy*_ll/lh/hl/hh_s0, plus their _acc / _nac / _mpyd /
; _mpyu / _mpyd_acc / _mpyd_nac variants) can each be selected in a single
; packet from the natural sign- or zero-extended halfword idioms in the IR.
; Any residual A2_sxth / A2_zxth / A2_asrh / lsr-by-16 or M2_mpyi in the
; emitted asm indicates ISel fell back through the general 32x32 multiply
; path and burned an extra packet.
;
; Two mechanisms make this work:
;   * DetectUseSxth (a ComplexPattern) unwraps (sign_extend_inreg X, i16)
;     to X, so the matcher passes the raw i32 register to M2_mpy_..._ll_*.
;   * PatFrags Hsxth = (sra X, 16), Lzxth = (and X, 0xFFFF),
;     Hzxth = (srl X, 16) name the .h/.l halves the mpy instructions read
;     natively.
;
; See llvm/lib/Target/Hexagon/HexagonPatterns.td and DetectUseSxth in
; HexagonISelDAGToDAG.cpp.

; ---------- i32 signed non-accumulating: mpy(Rs.[LH], Rt.[LH]) ----------

define i32 @mpy_ll(i32 %a, i32 %b) {
; CHECK-LABEL: mpy_ll:
; CHECK-NOT: sxth
; CHECK-NOT: mpyi
; CHECK: r0 = mpy(r0.l,r1.l)
  %as = shl i32 %a, 16
  %al = ashr exact i32 %as, 16
  %bs = shl i32 %b, 16
  %bl = ashr exact i32 %bs, 16
  %m = mul i32 %al, %bl
  ret i32 %m
}

define i32 @mpy_hh(i32 %a, i32 %b) {
; CHECK-LABEL: mpy_hh:
; CHECK-NOT: asrh
; CHECK-NOT: mpyi
; CHECK: r0 = mpy(r0.h,r1.h)
  %ah = ashr i32 %a, 16
  %bh = ashr i32 %b, 16
  %m = mul i32 %ah, %bh
  ret i32 %m
}

define i32 @mpy_lh(i32 %a, i32 %b) {
; CHECK-LABEL: mpy_lh:
; CHECK-NOT: sxth
; CHECK-NOT: asrh
; CHECK-NOT: mpyi
; CHECK: r0 = mpy(r0.l,r1.h)
  %as = shl i32 %a, 16
  %al = ashr exact i32 %as, 16
  %bh = ashr i32 %b, 16
  %m = mul i32 %al, %bh
  ret i32 %m
}

define i32 @mpy_hl(i32 %a, i32 %b) {
; CHECK-LABEL: mpy_hl:
; CHECK-NOT: sxth
; CHECK-NOT: asrh
; CHECK-NOT: mpyi
; CHECK: r0 = mpy(r0.h,r1.l)
  %ah = ashr i32 %a, 16
  %bs = shl i32 %b, 16
  %bl = ashr exact i32 %bs, 16
  %m = mul i32 %ah, %bl
  ret i32 %m
}

; ---------- i32 signed accumulate: Rx += mpy(Rs.[LH], Rt.[LH]) ----------

define i32 @mpy_acc_ll(i32 %x, i32 %a, i32 %b) {
; CHECK-LABEL: mpy_acc_ll:
; CHECK-NOT: sxth
; CHECK-NOT: mpyi
; CHECK: r0 += mpy(r1.l,r2.l)
  %as = shl i32 %a, 16
  %al = ashr exact i32 %as, 16
  %bs = shl i32 %b, 16
  %bl = ashr exact i32 %bs, 16
  %m = mul i32 %al, %bl
  %r = add i32 %x, %m
  ret i32 %r
}

define i32 @mpy_acc_hh(i32 %x, i32 %a, i32 %b) {
; CHECK-LABEL: mpy_acc_hh:
; CHECK-NOT: asrh
; CHECK-NOT: mpyi
; CHECK: r0 += mpy(r1.h,r2.h)
  %ah = ashr i32 %a, 16
  %bh = ashr i32 %b, 16
  %m = mul i32 %ah, %bh
  %r = add i32 %x, %m
  ret i32 %r
}

define i32 @mpy_acc_lh(i32 %x, i32 %a, i32 %b) {
; CHECK-LABEL: mpy_acc_lh:
; CHECK-NOT: sxth
; CHECK-NOT: asrh
; CHECK-NOT: mpyi
; CHECK: r0 += mpy(r1.l,r2.h)
  %as = shl i32 %a, 16
  %al = ashr exact i32 %as, 16
  %bh = ashr i32 %b, 16
  %m = mul i32 %al, %bh
  %r = add i32 %x, %m
  ret i32 %r
}

define i32 @mpy_acc_hl(i32 %x, i32 %a, i32 %b) {
; CHECK-LABEL: mpy_acc_hl:
; CHECK-NOT: sxth
; CHECK-NOT: asrh
; CHECK-NOT: mpyi
; CHECK: r0 += mpy(r1.h,r2.l)
  %ah = ashr i32 %a, 16
  %bs = shl i32 %b, 16
  %bl = ashr exact i32 %bs, 16
  %m = mul i32 %ah, %bl
  %r = add i32 %x, %m
  ret i32 %r
}

; ---------- i32 signed negate-accumulate: Rx -= mpy(Rs.[LH], Rt.[LH]) --

define i32 @mpy_nac_ll(i32 %x, i32 %a, i32 %b) {
; CHECK-LABEL: mpy_nac_ll:
; CHECK-NOT: sxth
; CHECK-NOT: mpyi
; CHECK: r0 -= mpy(r1.l,r2.l)
  %as = shl i32 %a, 16
  %al = ashr exact i32 %as, 16
  %bs = shl i32 %b, 16
  %bl = ashr exact i32 %bs, 16
  %m = mul i32 %al, %bl
  %r = sub i32 %x, %m
  ret i32 %r
}

define i32 @mpy_nac_hh(i32 %x, i32 %a, i32 %b) {
; CHECK-LABEL: mpy_nac_hh:
; CHECK-NOT: asrh
; CHECK-NOT: mpyi
; CHECK: r0 -= mpy(r1.h,r2.h)
  %ah = ashr i32 %a, 16
  %bh = ashr i32 %b, 16
  %m = mul i32 %ah, %bh
  %r = sub i32 %x, %m
  ret i32 %r
}

define i32 @mpy_nac_lh(i32 %x, i32 %a, i32 %b) {
; CHECK-LABEL: mpy_nac_lh:
; CHECK-NOT: sxth
; CHECK-NOT: asrh
; CHECK-NOT: mpyi
; CHECK: r0 -= mpy(r1.l,r2.h)
  %as = shl i32 %a, 16
  %al = ashr exact i32 %as, 16
  %bh = ashr i32 %b, 16
  %m = mul i32 %al, %bh
  %r = sub i32 %x, %m
  ret i32 %r
}

define i32 @mpy_nac_hl(i32 %x, i32 %a, i32 %b) {
; CHECK-LABEL: mpy_nac_hl:
; CHECK-NOT: sxth
; CHECK-NOT: asrh
; CHECK-NOT: mpyi
; CHECK: r0 -= mpy(r1.h,r2.l)
  %ah = ashr i32 %a, 16
  %bs = shl i32 %b, 16
  %bl = ashr exact i32 %bs, 16
  %m = mul i32 %ah, %bl
  %r = sub i32 %x, %m
  ret i32 %r
}

; ---------- i32 unsigned non-accumulating: mpyu(Rs.[LH], Rt.[LH]) ------

define i32 @mpyu_ll(i32 %a, i32 %b) {
; CHECK-LABEL: mpyu_ll:
; CHECK-NOT: zxth
; CHECK-NOT: mpyi
; CHECK: r0 = mpyu(r0.l,r1.l)
  %al = and i32 %a, 65535
  %bl = and i32 %b, 65535
  %m = mul i32 %al, %bl
  ret i32 %m
}

define i32 @mpyu_hh(i32 %a, i32 %b) {
; CHECK-LABEL: mpyu_hh:
; CHECK-NOT: lsr({{.*}},#16)
; CHECK-NOT: mpyi
; CHECK: r0 = mpyu(r0.h,r1.h)
  %ah = lshr i32 %a, 16
  %bh = lshr i32 %b, 16
  %m = mul i32 %ah, %bh
  ret i32 %m
}

define i32 @mpyu_lh(i32 %a, i32 %b) {
; CHECK-LABEL: mpyu_lh:
; CHECK-NOT: zxth
; CHECK-NOT: lsr({{.*}},#16)
; CHECK-NOT: mpyi
; CHECK: r0 = mpyu(r0.l,r1.h)
  %al = and i32 %a, 65535
  %bh = lshr i32 %b, 16
  %m = mul i32 %al, %bh
  ret i32 %m
}

define i32 @mpyu_hl(i32 %a, i32 %b) {
; CHECK-LABEL: mpyu_hl:
; CHECK-NOT: zxth
; CHECK-NOT: lsr({{.*}},#16)
; CHECK-NOT: mpyi
; CHECK: r0 = mpyu(r0.h,r1.l)
  %ah = lshr i32 %a, 16
  %bl = and i32 %b, 65535
  %m = mul i32 %ah, %bl
  ret i32 %m
}

; ---------- i32 unsigned accumulate: Rx += mpyu(...) -------------------

define i32 @mpyu_acc_ll(i32 %x, i32 %a, i32 %b) {
; CHECK-LABEL: mpyu_acc_ll:
; CHECK-NOT: zxth
; CHECK-NOT: mpyi
; CHECK: r0 += mpyu(r1.l,r2.l)
  %al = and i32 %a, 65535
  %bl = and i32 %b, 65535
  %m = mul i32 %al, %bl
  %r = add i32 %x, %m
  ret i32 %r
}

define i32 @mpyu_acc_hh(i32 %x, i32 %a, i32 %b) {
; CHECK-LABEL: mpyu_acc_hh:
; CHECK-NOT: lsr({{.*}},#16)
; CHECK-NOT: vlsrw
; CHECK-NOT: mpyi
; CHECK: r0 += mpyu(r1.h,r2.h)
  %ah = lshr i32 %a, 16
  %bh = lshr i32 %b, 16
  %m = mul i32 %ah, %bh
  %r = add i32 %x, %m
  ret i32 %r
}

define i32 @mpyu_acc_lh(i32 %x, i32 %a, i32 %b) {
; CHECK-LABEL: mpyu_acc_lh:
; CHECK-NOT: zxth
; CHECK-NOT: lsr({{.*}},#16)
; CHECK-NOT: mpyi
; CHECK: r0 += mpyu(r1.l,r2.h)
  %al = and i32 %a, 65535
  %bh = lshr i32 %b, 16
  %m = mul i32 %al, %bh
  %r = add i32 %x, %m
  ret i32 %r
}

define i32 @mpyu_acc_hl(i32 %x, i32 %a, i32 %b) {
; CHECK-LABEL: mpyu_acc_hl:
; CHECK-NOT: zxth
; CHECK-NOT: lsr({{.*}},#16)
; CHECK-NOT: mpyi
; CHECK: r0 += mpyu(r1.h,r2.l)
  %ah = lshr i32 %a, 16
  %bl = and i32 %b, 65535
  %m = mul i32 %ah, %bl
  %r = add i32 %x, %m
  ret i32 %r
}

; ---------- i32 unsigned negate-accumulate: Rx -= mpyu(...) -----------

define i32 @mpyu_nac_ll(i32 %x, i32 %a, i32 %b) {
; CHECK-LABEL: mpyu_nac_ll:
; CHECK-NOT: zxth
; CHECK-NOT: mpyi
; CHECK: r0 -= mpyu(r1.l,r2.l)
  %al = and i32 %a, 65535
  %bl = and i32 %b, 65535
  %m = mul i32 %al, %bl
  %r = sub i32 %x, %m
  ret i32 %r
}

define i32 @mpyu_nac_hh(i32 %x, i32 %a, i32 %b) {
; CHECK-LABEL: mpyu_nac_hh:
; CHECK-NOT: lsr({{.*}},#16)
; CHECK-NOT: mpyi
; CHECK: r0 -= mpyu(r1.h,r2.h)
  %ah = lshr i32 %a, 16
  %bh = lshr i32 %b, 16
  %m = mul i32 %ah, %bh
  %r = sub i32 %x, %m
  ret i32 %r
}

; ---------- i64 signed widening: Rdd = mpy(Rs.[LH], Rt.[LH]) ---------

define i64 @mpyd_ll(i32 %a, i32 %b) {
; CHECK-LABEL: mpyd_ll:
; CHECK-NOT: sxth
; CHECK-NOT: dpmpyss
; CHECK: r1:0 = mpy(r0.l,r1.l)
  %ax = sext i32 %a to i64
  %as = shl i64 %ax, 48
  %al = ashr exact i64 %as, 48
  %bx = sext i32 %b to i64
  %bs = shl i64 %bx, 48
  %bl = ashr exact i64 %bs, 48
  %m = mul i64 %al, %bl
  ret i64 %m
}

define i64 @mpyd_hh(i32 %a, i32 %b) {
; CHECK-LABEL: mpyd_hh:
; CHECK-NOT: asrh
; CHECK-NOT: dpmpyss
; CHECK: r1:0 = mpy(r0.h,r1.h)
  %ah = ashr i32 %a, 16
  %bh = ashr i32 %b, 16
  %m = mul i32 %ah, %bh
  %r = sext i32 %m to i64
  ret i64 %r
}

define i64 @mpyd_lh(i32 %a, i32 %b) {
; CHECK-LABEL: mpyd_lh:
; CHECK-NOT: sxth
; CHECK-NOT: asrh
; CHECK-NOT: dpmpyss
; CHECK: r1:0 = mpy(r0.l,r1.h)
  %ax = sext i32 %a to i64
  %as = shl i64 %ax, 48
  %al = ashr exact i64 %as, 48
  %bh = ashr i32 %b, 16
  %bhx = sext i32 %bh to i64
  %m = mul i64 %al, %bhx
  ret i64 %m
}

define i64 @mpyd_hl(i32 %a, i32 %b) {
; CHECK-LABEL: mpyd_hl:
; CHECK-NOT: sxth
; CHECK-NOT: asrh
; CHECK-NOT: dpmpyss
; CHECK: r1:0 = mpy(r0.h,r1.l)
  %ah = ashr i32 %a, 16
  %ahx = sext i32 %ah to i64
  %bx = sext i32 %b to i64
  %bs = shl i64 %bx, 48
  %bl = ashr exact i64 %bs, 48
  %m = mul i64 %ahx, %bl
  ret i64 %m
}

; ---------- i64 signed widening accumulate / negate-accumulate --------

define i64 @mpyd_acc_ll(i64 %x, i32 %a, i32 %b) {
; CHECK-LABEL: mpyd_acc_ll:
; CHECK-NOT: sxth
; CHECK-NOT: dpmpyss
; CHECK: r1:0 += mpy(r2.l,r3.l)
  %ax = sext i32 %a to i64
  %as = shl i64 %ax, 48
  %al = ashr exact i64 %as, 48
  %bx = sext i32 %b to i64
  %bs = shl i64 %bx, 48
  %bl = ashr exact i64 %bs, 48
  %m = mul i64 %al, %bl
  %r = add i64 %x, %m
  ret i64 %r
}

define i64 @mpyd_acc_hh(i64 %x, i32 %a, i32 %b) {
; CHECK-LABEL: mpyd_acc_hh:
; CHECK-NOT: asrh
; CHECK-NOT: dpmpyss
; CHECK: r1:0 += mpy(r2.h,r3.h)
  %ah = ashr i32 %a, 16
  %bh = ashr i32 %b, 16
  %m = mul i32 %ah, %bh
  %mx = sext i32 %m to i64
  %r = add i64 %x, %mx
  ret i64 %r
}

define i64 @mpyd_acc_lh(i64 %x, i32 %a, i32 %b) {
; CHECK-LABEL: mpyd_acc_lh:
; CHECK-NOT: sxth
; CHECK-NOT: asrh
; CHECK-NOT: dpmpyss
; CHECK: r1:0 += mpy(r2.l,r3.h)
  %ax = sext i32 %a to i64
  %as = shl i64 %ax, 48
  %al = ashr exact i64 %as, 48
  %bh = ashr i32 %b, 16
  %bhx = sext i32 %bh to i64
  %m = mul i64 %al, %bhx
  %r = add i64 %x, %m
  ret i64 %r
}

define i64 @mpyd_acc_hl(i64 %x, i32 %a, i32 %b) {
; CHECK-LABEL: mpyd_acc_hl:
; CHECK-NOT: sxth
; CHECK-NOT: asrh
; CHECK-NOT: dpmpyss
; CHECK: r1:0 += mpy(r2.h,r3.l)
  %ah = ashr i32 %a, 16
  %ahx = sext i32 %ah to i64
  %bx = sext i32 %b to i64
  %bs = shl i64 %bx, 48
  %bl = ashr exact i64 %bs, 48
  %m = mul i64 %ahx, %bl
  %r = add i64 %x, %m
  ret i64 %r
}

define i64 @mpyd_nac_ll(i64 %x, i32 %a, i32 %b) {
; CHECK-LABEL: mpyd_nac_ll:
; CHECK-NOT: sxth
; CHECK-NOT: dpmpyss
; CHECK: r1:0 -= mpy(r2.l,r3.l)
  %ax = sext i32 %a to i64
  %as = shl i64 %ax, 48
  %al = ashr exact i64 %as, 48
  %bx = sext i32 %b to i64
  %bs = shl i64 %bx, 48
  %bl = ashr exact i64 %bs, 48
  %m = mul i64 %al, %bl
  %r = sub i64 %x, %m
  ret i64 %r
}

define i64 @mpyd_nac_hh(i64 %x, i32 %a, i32 %b) {
; CHECK-LABEL: mpyd_nac_hh:
; CHECK-NOT: asrh
; CHECK-NOT: dpmpyss
; CHECK: r1:0 -= mpy(r2.h,r3.h)
  %ah = ashr i32 %a, 16
  %bh = ashr i32 %b, 16
  %m = mul i32 %ah, %bh
  %mx = sext i32 %m to i64
  %r = sub i64 %x, %mx
  ret i64 %r
}

define i64 @mpyd_nac_lh(i64 %x, i32 %a, i32 %b) {
; CHECK-LABEL: mpyd_nac_lh:
; CHECK-NOT: sxth
; CHECK-NOT: asrh
; CHECK-NOT: dpmpyss
; CHECK: r1:0 -= mpy(r2.l,r3.h)
  %ax = sext i32 %a to i64
  %as = shl i64 %ax, 48
  %al = ashr exact i64 %as, 48
  %bh = ashr i32 %b, 16
  %bhx = sext i32 %bh to i64
  %m = mul i64 %al, %bhx
  %r = sub i64 %x, %m
  ret i64 %r
}

define i64 @mpyd_nac_hl(i64 %x, i32 %a, i32 %b) {
; CHECK-LABEL: mpyd_nac_hl:
; CHECK-NOT: sxth
; CHECK-NOT: asrh
; CHECK-NOT: dpmpyss
; CHECK: r1:0 -= mpy(r2.h,r3.l)
  %ah = ashr i32 %a, 16
  %ahx = sext i32 %ah to i64
  %bx = sext i32 %b to i64
  %bs = shl i64 %bx, 48
  %bl = ashr exact i64 %bs, 48
  %m = mul i64 %ahx, %bl
  %r = sub i64 %x, %m
  ret i64 %r
}

; The two unsigned negating mixed-half forms, completing the mpyu_nac grid.

define i32 @mpyu_nac_lh(i32 %x, i32 %a, i32 %b) {
; CHECK-LABEL: mpyu_nac_lh:
; CHECK-NOT: zxth
; CHECK-NOT: lsr({{.*}},#16)
; CHECK-NOT: mpyi
; CHECK: r0 -= mpyu(r1.l,r2.h)
  %al = and i32 %a, 65535
  %bh = lshr i32 %b, 16
  %m = mul i32 %al, %bh
  %r = sub i32 %x, %m
  ret i32 %r
}

define i32 @mpyu_nac_hl(i32 %x, i32 %a, i32 %b) {
; CHECK-LABEL: mpyu_nac_hl:
; CHECK-NOT: zxth
; CHECK-NOT: lsr({{.*}},#16)
; CHECK-NOT: mpyi
; CHECK: r0 -= mpyu(r1.h,r2.l)
  %ah = lshr i32 %a, 16
  %bl = and i32 %b, 65535
  %m = mul i32 %ah, %bl
  %r = sub i32 %x, %m
  ret i32 %r
}

; The MAC fusion must not duplicate work.  Here the halfword product has a
; second consumer (the store), so the acc form is NOT profitable: fusing it
; would leave the standalone multiply live as well and compute the product
; twice.  The Su<Mul> (one-use) guard on the acc/nac patterns prevents that,
; so the expected output is a single mpy feeding both the store and a plain
; add -- exactly one mpy in the function.
define i32 @acc_ll_multiuse(i32 %acc, i32 %a, i32 %b, ptr %p) {
; CHECK-LABEL: acc_ll_multiuse:
; CHECK-NOT: += mpy
; CHECK: r{{[0-9]+}} = mpy(r1.l,r2.l)
; CHECK-NOT: mpy(
  %sa = shl i32 %a, 16
  %ea = ashr i32 %sa, 16
  %sb = shl i32 %b, 16
  %eb = ashr i32 %sb, 16
  %m  = mul i32 %ea, %eb
  %r  = add i32 %acc, %m
  store i32 %m, ptr %p
  ret i32 %r
}

; A sub-16-bit sign_extend_inreg must NOT be unwrapped by DetectUseSxth: the
; mpy reads bits [15:0], and for an i8 inreg those bits are not sign-filled
; (e.g. (sext_inreg 0x00000080, i8) is -128, but bits[15:0] are 0x0080 =
; +128).  The sxtb must survive and feed the mpy.
define i32 @mpy_sext_inreg_i8_keeps_extend(i32 %a, i32 %b) {
; CHECK-LABEL: mpy_sext_inreg_i8_keeps_extend:
; CHECK: r{{[0-9]+}} = sxtb(r0)
; CHECK: r{{[0-9]+}} = sxtb(r1)
; CHECK: mpy(
  %sa = shl i32 %a, 24
  %ea = ashr i32 %sa, 24
  %sb = shl i32 %b, 24
  %eb = ashr i32 %sb, 24
  %m  = mul i32 %ea, %eb
  ret i32 %m
}

; Negative test: a full-width i32 multiply has no halfword form and must stay
; mpyi -- the halfword patterns must not capture it.
define i32 @mul_full_i32_stays_mpyi(i32 %a, i32 %b) {
; CHECK-LABEL: mul_full_i32_stays_mpyi:
; CHECK: r0 = mpyi(r0,r1)
  %m = mul i32 %a, %b
  ret i32 %m
}

; The .l source need not be an explicit sext_inreg: a sign-extending i16 load
; also yields an i32 whose low half is the halfword, so these still select
; mpy(.l,.l) rather than mpyi.
define i32 @ld_ll(ptr %a, ptr %b) {
; CHECK-LABEL: ld_ll:
; CHECK-NOT: mpyi
; CHECK: r{{[0-9]+}} = mpy(r{{[0-9]+}}.l,r{{[0-9]+}}.l)
  %va = load i16, ptr %a
  %vb = load i16, ptr %b
  %sa = sext i16 %va to i32
  %sb = sext i16 %vb to i32
  %m = mul i32 %sa, %sb
  ret i32 %m
}

define i32 @ld_acc_ll(i32 %acc, ptr %a, ptr %b) {
; CHECK-LABEL: ld_acc_ll:
; CHECK-NOT: mpyi
; CHECK: r{{[0-9]+}} += mpy(r{{[0-9]+}}.l,r{{[0-9]+}}.l)
  %va = load i16, ptr %a
  %vb = load i16, ptr %b
  %sa = sext i16 %va to i32
  %sb = sext i16 %vb to i32
  %m = mul i32 %sa, %sb
  %r = add i32 %acc, %m
  ret i32 %r
}

; Negative test: a signed half times an unsigned half has no single halfword
; multiply with matching signedness; it must not select mpy or mpyu.
define i32 @mul_mixed_sign_stays_mpyi(i32 %a, i32 %b) {
; CHECK-LABEL: mul_mixed_sign_stays_mpyi:
; CHECK-NOT: mpy(
; CHECK-NOT: mpyu(
; CHECK: mpyi
  %ah = ashr i32 %a, 16
  %bl = and i32 %b, 65535
  %m = mul i32 %ah, %bl
  ret i32 %m
}
