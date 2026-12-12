; RUN: llc -verify-machineinstrs -mtriple=powerpc64le-unknown-linux-gnu < %s | FileCheck %s
; RUN: llc -verify-machineinstrs -mtriple=powerpc64-unknown-linux-gnu < %s | FileCheck %s

; A value that crosses a block boundary carries an AssertSext of its known
; sign bits. Here the i64 is only known to be sign extended from 33 bits, so
; its low 32 bits must still be sign extended before the signed 32-bit
; compare is done as a 64-bit subtraction (issue #222694).

define i64 @slt_sext33(i64 %v) {
; CHECK-LABEL: slt_sext33:
; CHECK:       sradi [[X:[0-9]+]], {{[0-9]+}}, 31
; CHECK:       extsw [[E:[0-9]+]], [[X]]
; CHECK:       sub [[D:[0-9]+]], [[E]], {{[0-9]+}}
; CHECK:       rldicl 3, [[D]], 1, 63
; CHECK:       blr
entry:
  %s = shl i64 %v, 31
  %x = ashr exact i64 %s, 31
  br label %join
join:
  %t = trunc i64 %x to i32
  %c = icmp slt i32 %t, 2304
  %z = zext i1 %c to i64
  ret i64 %z
}

define i64 @slt_sext33_phi(i64 %v, i1 %p) {
; CHECK-LABEL: slt_sext33_phi:
; CHECK:       extsw
; CHECK:       rldicl 3, {{[0-9]+}}, 1, 63
; CHECK:       blr
entry:
  %s = shl i64 %v, 31
  %x = ashr exact i64 %s, 31
  br i1 %p, label %bb, label %join
bb:
  br label %join
join:
  %y = phi i64 [ 0, %bb ], [ %x, %entry ]
  %t = trunc i64 %y to i32
  %c = icmp slt i32 %t, 2304
  %z = zext i1 %c to i64
  ret i64 %z
}
