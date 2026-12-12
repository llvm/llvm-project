; Auto-selection of S2_clb (count leading sign bits) and S2_clbnorm (the
; normalization amount) from generic idioms:
;   clb(X)     == ctlz(X ^ (X >> 31)) == ctls(X) + 1
;   normamt(X) == X ? clb(X)-1 : 0
;
; RUN: llc -mtriple=hexagon -mcpu=hexagonv79 -O2 < %s | FileCheck %s

; CHECK-LABEL: clb_i32:
; CHECK-NOT: cl0
; CHECK: r0 = clb(r0)
define i32 @clb_i32(i32 %x) {
  %s = ashr i32 %x, 31
  %e = xor i32 %x, %s
  %c = call i32 @llvm.ctlz.i32(i32 %e, i1 false)
  ret i32 %c
}

; The zero-poison ctlz form selects the same instruction: clb is defined for
; every input, so it refines the poison at X == 0 and X == -1.
; CHECK-LABEL: clb_i32_zero_poison:
; CHECK-NOT: cl0
; CHECK: r0 = clb(r0)
define i32 @clb_i32_zero_poison(i32 %x) {
  %s = ashr i32 %x, 31
  %e = xor i32 %x, %s
  %c = call i32 @llvm.ctlz.i32(i32 %e, i1 true)
  ret i32 %c
}

; The redundant-sign-bit count (__builtin_clrsb) excludes the sign bit, so it
; is clb - 1.
; CHECK-LABEL: clrsb_i32:
; CHECK-NOT: cl0
; CHECK: [[CLB:r[0-9]+]] = clb(r0)
; CHECK: r0 = add([[CLB]],#-1)
define i32 @clrsb_i32(i32 %x) {
  %s = ashr i32 %x, 31
  %e = xor i32 %x, %s
  %sh = shl i32 %e, 1
  %o = or i32 %sh, 1
  %c = call i32 @llvm.ctlz.i32(i32 %o, i1 false)
  ret i32 %c
}

; normamt is defined to be 0 at X == 0, which clb-1 (31) does not provide, so
; only the explicitly zero-guarded form may select it.  One instruction, with
; no residual clb/add/compare.
; CHECK-LABEL: normamt_i32:
; CHECK-NOT: clb(
; CHECK-NOT: cmp
; CHECK: r0 = normamt(r0)
define i32 @normamt_i32(i32 %x) {
  %s = ashr i32 %x, 31
  %e = xor i32 %x, %s
  %c = call i32 @llvm.ctlz.i32(i32 %e, i1 false)
  %m = add i32 %c, -1
  %z = icmp eq i32 %x, 0
  %r = select i1 %z, i32 0, i32 %m
  ret i32 %r
}

; Without the zero guard, clb-1 differs from normamt at X == 0, so this must
; stay as clb followed by the decrement.
; CHECK-LABEL: clb_minus_one_unguarded:
; CHECK: [[CLB:r[0-9]+]] = clb(r0)
; CHECK: r0 = add([[CLB]],#-1)
define i32 @clb_minus_one_unguarded(i32 %x) {
  %s = ashr i32 %x, 31
  %e = xor i32 %x, %s
  %c = call i32 @llvm.ctlz.i32(i32 %e, i1 false)
  %m = add i32 %c, -1
  ret i32 %m
}

; A plain leading-zero count is still cl0, not clb.
; CHECK-LABEL: ctlz_plain:
; CHECK-NOT: clb(
; CHECK: r0 = cl0(r0)
define i32 @ctlz_plain(i32 %x) {
  %c = call i32 @llvm.ctlz.i32(i32 %x, i1 false)
  ret i32 %c
}

declare i32 @llvm.ctlz.i32(i32, i1)
