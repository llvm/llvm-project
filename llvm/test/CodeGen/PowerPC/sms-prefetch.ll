; REQUIRES: asserts
; RUN: llc -mtriple=powerpc64le -mcpu=pwr9 -enable-pipeliner \
; RUN:   -debug-only=pipeliner -o /dev/null < %s 2>&1 | FileCheck %s

; dcbt and dcbtst are both mayStore. A read prefetch only has a load memory
; operand, so the next iteration's load does not depend on it. A write prefetch
; is still ordered as a store.

; CHECK:      SU([[LOAD:[0-9]+]]): {{.*}} = LDU
; CHECK:      SU([[READ:[0-9]+]]): DCBT 0, {{.*}} (load (s8)
; CHECK:      SU([[WRITE:[0-9]+]]): DCBTST 0, {{.*}} (store (s8)
; CHECK:      ===== Loop Carried Edges Begin =====
; CHECK-NEXT:   Loop carried edges from SU([[WRITE]])
; CHECK-NEXT:     Order
; CHECK-NEXT:       SU([[LOAD]])
; CHECK-NEXT:       SU([[READ]])
; CHECK-NEXT: ===== Loop Carried Edges End =====

define i64 @f(ptr %a, ptr %b, ptr %c, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %sum = phi i64 [ 0, %entry ], [ %sum.next, %loop ]
  %pa = getelementptr i64, ptr %a, i64 %i
  %v = load i64, ptr %pa
  %sum.next = add i64 %sum, %v
  %pb = getelementptr i64, ptr %b, i64 %i
  call void @llvm.prefetch.p0(ptr %pb, i32 0, i32 3, i32 1)
  %pc = getelementptr i64, ptr %c, i64 %i
  call void @llvm.prefetch.p0(ptr %pc, i32 1, i32 3, i32 1)
  %i.next = add i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret i64 %sum.next
}
