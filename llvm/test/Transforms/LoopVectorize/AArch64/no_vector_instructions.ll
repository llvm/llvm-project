; REQUIRES: asserts
; RUN: opt < %s -passes=loop-vectorize -force-vector-interleave=1 -S -debug-only=loop-vectorize --disable-output 2>&1 | FileCheck %s

target datalayout = "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128"
target triple = "aarch64--linux-gnu"

; CHECK-LABEL: all_scalar
; CHECK:       LV: Found scalar instruction: %i.next = add nuw nsw i64 %i, 2
; CHECK:       LV: Not considering vector loop of width 2 because it will not generate any vector instructions
;
define void @all_scalar(ptr %a, i64 %n) {
entry:
  br label %for.body

for.body:
  %i = phi i64 [ 0, %entry ], [ %i.next, %for.body ]
  %tmp0 = getelementptr i64, ptr %a, i64 %i
  store i64 0, ptr %tmp0, align 1
  %i.next = add nuw nsw i64 %i, 2
  %cond = icmp eq i64 %i.next, %n
  br i1 %cond, label %for.end, label %for.body

for.end:
  ret void
}

; CHECK-LABEL: PR33193
; CHECK:       LV: Found scalar instruction: %i.next = zext i32 %j.next to i64
; CHECK:       LV: Not considering vector loop of width 8 because it will not generate any vector instructions
%struct.a = type { i32, i8 }
define void @PR33193(ptr %a, i64 %n) {
entry:
  br label %for.body

for.body:
  %i = phi i64 [ 0, %entry ], [ %i.next, %for.body ]
  %j = phi i32 [ 0, %entry ], [ %j.next, %for.body ]
  %tmp0 = getelementptr inbounds %struct.a, ptr %a, i64 %i, i32 1
  store i8 0, ptr %tmp0, align 4
  %j.next = add i32 %j, 1
  %i.next = zext i32 %j.next to i64
  %cond = icmp ugt i64 %n, %i.next
  br i1 %cond, label %for.body, label %for.end

for.end:
  ret void
}

; Member %l.2 of the interleave group only feeds an assume, but member %l.0 is
; stored, so the group must not be treated as ephemeral.
; CHECK-LABEL: LV: Checking a loop in 'interleave_group_member_only_used_by_assume'
; CHECK:       LV: Not considering vector loop of width 2 because it will not generate any vector instructions
; CHECK:       LV: Not considering vector loop of width 4 because it will not generate any vector instructions
; CHECK:       LV: Selecting VF: 1.
define void @interleave_group_member_only_used_by_assume(ptr noalias %a, ptr noalias %b) {
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %iv.4 = mul nuw nsw i64 %iv, 4
  %gep.a.0 = getelementptr inbounds i32, ptr %a, i64 %iv.4
  %l.0 = load i32, ptr %gep.a.0, align 4
  %gep.a.2 = getelementptr inbounds i8, ptr %gep.a.0, i64 8
  %l.2 = load i32, ptr %gep.a.2, align 4
  %c = icmp sgt i32 %l.2, 0
  call void @llvm.assume(i1 %c)
  store i32 %l.0, ptr %b, align 4
  %iv.next = add nuw nsw i64 %iv, 1
  %ec = icmp eq i64 %iv.next, 1000
  br i1 %ec, label %exit, label %loop

exit:
  ret void
}
