; RUN: opt -passes=loop-fusion -loop-fusion-disable-cost-model -pass-remarks=loop-fusion -pass-remarks-missed=loop-fusion -disable-output < %s 2>&1 | FileCheck %s

; Each freeze can choose a different value. The function must return true:
; the marker is set exactly when the second guard is true.
; CHECK: [independent_freezes]{{.*}}Candidates have different guards
define i1 @independent_freezes(ptr noalias %a, ptr noalias %marker) {
entry:
  store i1 false, ptr %marker
  %g0 = freeze i1 poison
  br i1 %g0, label %ph0, label %guard1

ph0:
  br label %first

first:
  %i = phi i64 [ 0, %ph0 ], [ %i.next, %first ]
  %p = getelementptr i8, ptr %a, i64 %i
  store i8 1, ptr %p
  %i.next = add nuw nsw i64 %i, 1
  %more = icmp ult i64 %i.next, 4
  br i1 %more, label %first, label %exit0

exit0:
  br label %guard1

guard1:
  %g1 = freeze i1 poison
  br i1 %g1, label %ph1, label %end

ph1:
  br label %second

second:
  %j = phi i64 [ 0, %ph1 ], [ %j.next, %second ]
  store i1 true, ptr %marker
  %j.next = add nuw nsw i64 %j, 1
  %again = icmp ult i64 %j.next, 4
  br i1 %again, label %second, label %exit1

exit1:
  br label %end

end:
  %seen = load i1, ptr %marker
  %ok = icmp eq i1 %seen, %g1
  ret i1 %ok
}

; Reusing one freeze for both guards is safe.
; CHECK: [shared_freeze]{{.*}}Loops fused
define i1 @shared_freeze(ptr noalias %a, ptr noalias %marker) {
entry:
  store i1 false, ptr %marker
  %g0 = freeze i1 poison
  br i1 %g0, label %ph0, label %guard1

ph0:
  br label %first

first:
  %i = phi i64 [ 0, %ph0 ], [ %i.next, %first ]
  %p = getelementptr i8, ptr %a, i64 %i
  store i8 1, ptr %p
  %i.next = add nuw nsw i64 %i, 1
  %more = icmp ult i64 %i.next, 4
  br i1 %more, label %first, label %exit0

exit0:
  br label %guard1

guard1:
  br i1 %g0, label %ph1, label %end

ph1:
  br label %second

second:
  %j = phi i64 [ 0, %ph1 ], [ %j.next, %second ]
  store i1 true, ptr %marker
  %j.next = add nuw nsw i64 %j, 1
  %again = icmp ult i64 %j.next, 4
  br i1 %again, label %second, label %exit1

exit1:
  br label %end

end:
  %seen = load i1, ptr %marker
  %ok = icmp eq i1 %seen, %g0
  ret i1 %ok
}

; Distinct identical non-freeze instructions remain valid guard conditions.
; CHECK: [identical_ands]{{.*}}Loops fused
define i1 @identical_ands(ptr noalias %a, ptr noalias %marker, i1 noundef %x, i1 noundef %y) {
entry:
  store i1 false, ptr %marker
  %g0 = and i1 %x, %y
  br i1 %g0, label %ph0, label %guard1

ph0:
  br label %first

first:
  %i = phi i64 [ 0, %ph0 ], [ %i.next, %first ]
  %p = getelementptr i8, ptr %a, i64 %i
  store i8 1, ptr %p
  %i.next = add nuw nsw i64 %i, 1
  %more = icmp ult i64 %i.next, 4
  br i1 %more, label %first, label %exit0

exit0:
  br label %guard1

guard1:
  %g1 = and i1 %x, %y
  br i1 %g1, label %ph1, label %end

ph1:
  br label %second

second:
  %j = phi i64 [ 0, %ph1 ], [ %j.next, %second ]
  store i1 true, ptr %marker
  %j.next = add nuw nsw i64 %j, 1
  %again = icmp ult i64 %j.next, 4
  br i1 %again, label %second, label %exit1

exit1:
  br label %end

end:
  %seen = load i1, ptr %marker
  %ok = icmp eq i1 %seen, %g1
  ret i1 %ok
}
