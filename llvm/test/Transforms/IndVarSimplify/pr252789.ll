; RUN: opt -passes=indvars -S < %s | FileCheck %s

define i64 @src(i32 %n, i8 %mask, ptr %sink8, ptr %sink64) {
; CHECK-LABEL: define i64 @src(
; CHECK:       latch:
; CHECK:         %cmp.u = icmp ult i32 %sub, -4
;
entry:
  %cmp0 = icmp ult i32 %n, 3
  br i1 %cmp0, label %exit, label %preheader

preheader:
  %m.or = or i8 %mask, -120
  br label %loop

loop:
  %acc = phi i64 [ 0, %preheader ], [ %acc.next, %latch ]
  %iv = phi i32 [ 2, %preheader ], [ %iv.next, %latch ]
  %at100 = icmp eq i32 %iv, 100
  %neg8 = select i1 %at100, i8 %m.or, i8 -1
  store i8 %neg8, ptr %sink8, align 1
  %delta = sext i8 %neg8 to i32
  %neg_delta = sub nsw i32 0, %delta
  %sub = add i32 %iv, %delta
  %skip_guard = icmp ult i32 %iv, %neg_delta
  br i1 %skip_guard, label %latch, label %guarded

guarded:
  %sub.zext = zext i32 %sub to i64
  store i64 %sub.zext, ptr %sink64, align 8
  br label %latch

latch:
  %cmp.u = icmp ult i32 %sub, -4
  %acc.plus = add i64 %acc, 500
  %acc.sel = select i1 %cmp.u, i64 %acc.plus, i64 %acc
  %iv.z = zext i32 %iv to i64
  %acc.next = add i64 %acc.sel, %iv.z
  %iv.next = add nuw i32 %iv, 1
  %cont = icmp ult i32 %iv.next, %n
  br i1 %cont, label %loop, label %loop.exit

loop.exit:
  %acc.lcssa = phi i64 [ %acc.next, %latch ]
  br label %exit

exit:
  %res = phi i64 [ 0, %entry ], [ %acc.lcssa, %loop.exit ]
  ret i64 %res
}