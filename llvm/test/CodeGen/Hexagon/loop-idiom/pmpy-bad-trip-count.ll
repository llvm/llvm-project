; RUN: opt -p hexagon-loop-idiom -S < %s | FileCheck %s

; pmpyw reads all 32 bits of P, so the bits the loop never reaches must be
; cleared. A symbolic trip count used to be treated as 0, which cleared all of
; P (miscompile). Now the mask is built at run time when the loop provably runs
; at most 32 times; otherwise the loop is left alone.

target triple = "hexagon"

; Trip count is umin(n, 8): symbolic, at most 8. The mask is -1 >> (32 - N).
; CHECK-LABEL: define i64 @poly(
; CHECK: entry:
; CHECK: [[N:%.*]] = call i32 @llvm.umax.i32(i32 %limit, i32 1)
; CHECK: [[SH:%.*]] = sub i32 32, [[N]]
; CHECK: [[MASK:%.*]] = lshr i32 -1, [[SH]]
; CHECK: [[P:%.*]] = and i32 %P, [[MASK]]
; CHECK: call i64 @llvm.hexagon.M4.pmpyw(i32 [[P]], i32 %Q)
define i64 @poly(i32 %n, i32 %P, i32 %Q) {
entry:
  %limit = call i32 @llvm.umin.i32(i32 %n, i32 8)
  br label %for.body

for.body:
  %i = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %r = phi i64 [ 0, %entry ], [ %r.next, %for.body ]
  %bit = shl i32 1, %i
  %masked = and i32 %bit, %P
  %test = icmp eq i32 %masked, 0
  %ie = zext i32 %i to i64
  %q64 = zext i32 %Q to i64
  %qshift = shl i64 %q64, %ie
  %term = xor i64 %qshift, %r
  %r.next = select i1 %test, i64 %r, i64 %term
  %inc = add nuw nsw i32 %i, 1
  %cont = icmp ult i32 %inc, %limit
  br i1 %cont, label %for.body, label %exit

exit:
  %out = phi i64 [ %r.next, %for.body ]
  ret i64 %out
}

; The reproducer from #248557: SCEV cannot bound this select-based limit, so
; the loop is kept (it used to be replaced with P masked to 0).
; CHECK-LABEL: define i64 @poly_issue(
; CHECK-NOT: call i64 @llvm.hexagon.M4.pmpyw
; CHECK: for.body:
; CHECK: select i1 %test, i64 %r, i64 %term
define i64 @poly_issue(i32 %n, i32 %P, i32 %Q) {
entry:
  %small = icmp ult i32 %n, 9
  %limit = select i1 %small, i32 %n, i32 8
  br label %for.body

for.body:
  %i = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %r = phi i64 [ 0, %entry ], [ %r.next, %for.body ]
  %bit = shl i32 1, %i
  %masked = and i32 %bit, %P
  %test = icmp eq i32 %masked, 0
  %ie = zext i32 %i to i64
  %q64 = zext i32 %Q to i64
  %qshift = shl i64 %q64, %ie
  %term = xor i64 %qshift, %r
  %r.next = select i1 %test, i64 %r, i64 %term
  %inc = add nuw nsw i32 %i, 1
  %cont = icmp ult i32 %inc, %limit
  br i1 %cont, label %for.body, label %exit

exit:
  %out = phi i64 [ %r.next, %for.body ]
  ret i64 %out
}

; Constant trip count of 40 (> 32) used to assert. Not replaced.
; CHECK-LABEL: define i64 @poly40(
; CHECK-NOT: call i64 @llvm.hexagon.M4.pmpyw
; CHECK: for.body:
; CHECK: select i1 %test, i64 %r, i64 %term
define i64 @poly40(i32 %n, i32 %P, i32 %Q) {
entry:
  br label %for.body

for.body:
  %i = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %r = phi i64 [ 0, %entry ], [ %r.next, %for.body ]
  %bit = shl i32 1, %i
  %masked = and i32 %bit, %P
  %test = icmp eq i32 %masked, 0
  %ie = zext i32 %i to i64
  %q64 = zext i32 %Q to i64
  %qshift = shl i64 %q64, %ie
  %term = xor i64 %qshift, %r
  %r.next = select i1 %test, i64 %r, i64 %term
  %inc = add nuw nsw i32 %i, 1
  %cont = icmp ult i32 %inc, 40
  br i1 %cont, label %for.body, label %exit

exit:
  %out = phi i64 [ %r.next, %for.body ]
  ret i64 %out
}

; Inverse pmpy (R tests its own bits) needs a constant count to build the
; inverse of Q. A symbolic count asserted, or masked R to 0. Not replaced.
; CHECK-LABEL: define i32 @inv_sym(
; CHECK-NOT: call i64 @llvm.hexagon.M4.pmpyw
; CHECK: for.body:
; CHECK: select i1 %{{.*}}, i32 %r, i32 %{{.*}}
define i32 @inv_sym(i32 %n, i32 %P) {
entry:
  %limit = call i32 @llvm.umin.i32(i32 %n, i32 8)
  br label %for.body
for.body:
  %i = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %r = phi i32 [ %P, %entry ], [ %r.next, %for.body ]
  %bit = shl i32 1, %i
  %masked = and i32 %bit, %r
  %test = icmp eq i32 %masked, 0
  %qshift = shl i32 7, %i
  %term = xor i32 %qshift, %r
  %r.next = select i1 %test, i32 %r, i32 %term
  %inc = add nuw nsw i32 %i, 1
  %cont = icmp ult i32 %inc, %limit
  br i1 %cont, label %for.body, label %exit
exit:
  ret i32 %r.next
}

; Right-shift form (from pmpy-trunc.ll) with a run-time count of umin(n, 7)+1.
; Converting it to left shifts needs a constant count. Not replaced.
; CHECK-LABEL: define zeroext i16 @rsh_sym(
; CHECK-NOT: call i64 @llvm.hexagon.M4.pmpyw
; CHECK: ret i16
define zeroext i16 @rsh_sym(i8 %n, i8 zeroext %a0, i16 zeroext %a1) {
b1:
  %lim = call i8 @llvm.umin.i8(i8 %n, i8 7)
  br label %b2

b2:
  %phi1 = phi i8 [ 0, %b1 ], [ %add, %b2 ]
  %phi2 = phi i16 [ %a1, %b1 ], [ %select, %b2 ]
  %phi3 = phi i8 [ %a0, %b1 ], [ %lshr1, %b2 ]
  %trunc1 = trunc i16 %phi2 to i8
  %xor1 = xor i8 %phi3, %trunc1
  %lshr1 = lshr i8 %phi3, 1
  %trunc2 = trunc i8 %xor1 to i1
  %lshr2 = lshr i16 %phi2, 1
  %xor2 = xor i16 %lshr2, -24575
  %select = select i1 %trunc2, i16 %xor2, i16 %lshr2
  %add = add nuw nsw i8 %phi1, 1
  %icmp = icmp ult i8 %phi1, %lim
  br i1 %icmp, label %b2, label %b3

b3:
  %select.lcssa = phi i16 [ %select, %b2 ]
  ret i16 %select.lcssa
}
