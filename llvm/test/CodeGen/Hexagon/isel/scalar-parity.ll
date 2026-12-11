; Auto-selection of S4_parity / S2_parityp (popcount(Rs & Rt) & 1) from the
; generic ISD::PARITY idiom, previously reachable only through
; __builtin_HEXAGON_S4_parity.  The single-operand parity is the Rs == Rt case
; (X & X == X).
;
; RUN: llc -mtriple=hexagon -mcpu=hexagonv79 -O2 < %s | FileCheck %s

; CHECK-LABEL: parity_i32:
; CHECK: r0 = parity(r0,r0)
define i32 @parity_i32(i32 %a) {
  %p = call i32 @llvm.ctpop.i32(i32 %a)
  %r = and i32 %p, 1
  ret i32 %r
}

; The two-operand form folds the AND into the instruction, so no separate
; and() is needed.
; CHECK-LABEL: parity_and_i32:
; CHECK-NOT: and(
; CHECK: r0 = parity(r0,r1)
define i32 @parity_and_i32(i32 %a, i32 %b) {
  %x = and i32 %a, %b
  %p = call i32 @llvm.ctpop.i32(i32 %x)
  %r = and i32 %p, 1
  ret i32 %r
}

; The 64-bit form produces an i32 result that has to be zero-extended back
; into a pair.
; CHECK-LABEL: parity_i64:
; CHECK: r0 = parity(r1:0,r1:0)
; CHECK: r1 = #0
define i64 @parity_i64(i64 %a) {
  %p = call i64 @llvm.ctpop.i64(i64 %a)
  %r = and i64 %p, 1
  ret i64 %r
}

; CHECK-LABEL: parity_and_i64:
; CHECK: r0 = parity(r1:0,r3:2)
define i64 @parity_and_i64(i64 %a, i64 %b) {
  %x = and i64 %a, %b
  %p = call i64 @llvm.ctpop.i64(i64 %x)
  %r = and i64 %p, 1
  ret i64 %r
}

; A multi-use AND must still be materialized for its second consumer, so the
; fused two-operand parity may not be used to elide it.
; CHECK-LABEL: parity_and_multiuse:
; CHECK: [[AND:r[0-9]+]] = and(r0,r1)
; CHECK: [[PAR:r[0-9]+]] = parity([[AND]],[[AND]])
; CHECK: add([[PAR]],[[AND]])
define i32 @parity_and_multiuse(i32 %a, i32 %b) {
  %x = and i32 %a, %b
  %p = call i32 @llvm.ctpop.i32(i32 %x)
  %r = and i32 %p, 1
  %s = add i32 %r, %x
  ret i32 %s
}

; A full population count is not a parity.
; CHECK-LABEL: popcount_not_parity:
; CHECK-NOT: parity
; CHECK: popcount
define i32 @popcount_not_parity(i32 %a) {
  %p = call i32 @llvm.ctpop.i32(i32 %a)
  ret i32 %p
}

declare i32 @llvm.ctpop.i32(i32)
declare i64 @llvm.ctpop.i64(i64)
