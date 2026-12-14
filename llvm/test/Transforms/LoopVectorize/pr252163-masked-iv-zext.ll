; RUN: opt -passes=loop-vectorize -force-vector-width=16 -S %s | FileCheck %s

; A load from m[i & 3] (and of a zext'd i32 IV) must not be widened as a
; consecutive stride-1 vector load. Predicated SCEV may rewrite the pointer to
; an affine AddRec under invented NUSW; getPtrStride / VPlan must still treat
; the access as non-consecutive.

define void @call(ptr %p, i64 %n, ptr %m) {
; CHECK-LABEL: define void @call(
; CHECK:       vector.body:
; CHECK:         [[MASKED:%.*]] = and <16 x i64> {{.*}}, splat (i64 3)
; CHECK:         load i8, ptr
; CHECK:         [[WIDE:%.*]] = load <16 x i8>, ptr
; CHECK-NOT:     load <16 x i8>, ptr
;
entry:
  %empty = icmp eq i64 %n, 0
  br i1 %empty, label %exit, label %loop

loop:
  %iv = phi i64 [ %iv.next, %loop ], [ 0, %entry ]
  %i = phi i32 [ %i.next, %loop ], [ 0, %entry ]
  %rem = and i64 %iv, 3
  %m.gep = getelementptr inbounds nuw i8, ptr %m, i64 %rem
  %k = load i8, ptr %m.gep, align 1
  %p.gep = getelementptr inbounds nuw i8, ptr %p, i64 %iv
  %v = load i8, ptr %p.gep, align 1
  %x = xor i8 %v, %k
  store i8 %x, ptr %p.gep, align 1
  %i.next = add i32 %i, 1
  %iv.next = zext i32 %i.next to i64
  %done = icmp eq i64 %n, %iv.next
  br i1 %done, label %exit, label %loop

exit:
  ret void
}
