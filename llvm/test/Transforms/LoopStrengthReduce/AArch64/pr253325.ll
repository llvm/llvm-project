; RUN: llc -mtriple=aarch64 -stop-after=loop-reduce < %s | FileCheck %s

; Reused post-inc pointer GEPs must drop inbounds/nusw and any unproven nuw
; flags when LSR introduces a post-inc use outside the loop.

define i8 @drop_inbounds_nuw(ptr dereferenceable(20) %buf, i64 %n, ptr %out) {
; CHECK-LABEL: @drop_inbounds_nuw(
; CHECK-LABEL: loop:
; CHECK:       %[[P:.*]] = phi ptr [ %buf, %entry ], [ %[[P_NEXT:.*]], %loop ]
; CHECK:       %[[P_NEXT]] = getelementptr i8, ptr %[[P]], i64 6
; CHECK-LABEL: exit:
; CHECK:       %scevgep = getelementptr i8, ptr %[[P_NEXT]], i64 -5
; CHECK-NEXT:  %{{.*}} = load i8, ptr %scevgep, align 1
entry:
  br label %loop

loop:
  %p = phi ptr [ %buf, %entry ], [ %p.next, %loop ]
  %acc = phi i64 [ 0, %entry ], [ %acc.next, %loop ]
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %mul = mul i64 %acc, 131
  %v = load i8, ptr %p, align 1
  %vz = zext i8 %v to i64
  %acc.next = add i64 %mul, %vz
  %i.next = add i64 %i, 1
  %cond.mul = mul i64 %i.next, %i
  %cmp = icmp eq i64 %cond.mul, %n
  %p.next = getelementptr inbounds nuw i8, ptr %p, i64 6
  br i1 %cmp, label %exit, label %loop

exit:
  store i64 %acc.next, ptr %out, align 8
  %idx = mul i64 %i, 6
  %gep1 = getelementptr inbounds nuw i8, ptr %buf, i64 %idx
  %gep2 = getelementptr inbounds nuw i8, ptr %gep1, i64 1
  %res = load i8, ptr %gep2, align 1
  ret i8 %res
}

define i8 @drop_nusw(ptr dereferenceable(20) %buf, i64 %n, ptr %out) {
; CHECK-LABEL: @drop_nusw(
; CHECK-LABEL: loop:
; CHECK:       %[[P:.*]] = phi ptr [ %buf, %entry ], [ %[[P_NEXT:.*]], %loop ]
; CHECK:       %[[P_NEXT]] = getelementptr i8, ptr %[[P]], i64 6
; CHECK-LABEL: exit:
; CHECK:       %scevgep = getelementptr i8, ptr %[[P_NEXT]], i64 -5
; CHECK-NEXT:  %{{.*}} = load i8, ptr %scevgep, align 1
entry:
  br label %loop

loop:
  %p = phi ptr [ %buf, %entry ], [ %p.next, %loop ]
  %acc = phi i64 [ 0, %entry ], [ %acc.next, %loop ]
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %mul = mul i64 %acc, 131
  %v = load i8, ptr %p, align 1
  %vz = zext i8 %v to i64
  %acc.next = add i64 %mul, %vz
  %i.next = add i64 %i, 1
  %cond.mul = mul i64 %i.next, %i
  %cmp = icmp eq i64 %cond.mul, %n
  %p.next = getelementptr nusw i8, ptr %p, i64 6
  br i1 %cmp, label %exit, label %loop

exit:
  store i64 %acc.next, ptr %out, align 8
  %idx = mul i64 %i, 6
  %gep1 = getelementptr nusw i8, ptr %buf, i64 %idx
  %gep2 = getelementptr nusw i8, ptr %gep1, i64 1
  %res = load i8, ptr %gep2, align 1
  ret i8 %res
}
