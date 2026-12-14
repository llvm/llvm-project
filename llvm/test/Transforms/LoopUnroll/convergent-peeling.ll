; RUN: opt -passes=loop-unroll -unroll-full-max-count=0 -S %s | FileCheck %s

declare void @barrier() convergent

; Peeling the last iteration adds a control-flow dependency on the runtime trip
; count to the convergent call. The trip count is not known to be uniform, so
; the loop must not be peeled.
define void @unknown_trip_count(i32 %n, ptr %out) {
; CHECK-LABEL: define void @unknown_trip_count(
; CHECK-NEXT:  entry:
; CHECK-NEXT:    [[LAST:%.*]] = add i32 [[N:%.*]], -1
; CHECK-NEXT:    br label %loop
; CHECK:       loop:
; CHECK:         call void @barrier()
; CHECK-NOT:     call void @barrier()
; CHECK:       done:
; CHECK-NEXT:    ret void
;
entry:
  %last = add i32 %n, -1
  br label %loop

loop:
  %iv = phi i32 [ 0, %entry ], [ %iv.next, %loop ]
  call void @barrier()
  %is.last = icmp eq i32 %iv, %last
  %value = select i1 %is.last, i32 1, i32 2
  store volatile i32 %value, ptr %out, align 4
  %iv.next = add nuw i32 %iv, 1
  %exit = icmp eq i32 %iv.next, %n
  br i1 %exit, label %done, label %loop

done:
  ret void
}
