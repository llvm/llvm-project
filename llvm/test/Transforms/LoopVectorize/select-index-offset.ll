; NOTE: Do not autogenerate. Check only the reconstructed index.
; RUN: opt -passes=loop-vectorize -force-vector-width=4 \
; RUN:   -force-vector-interleave=1 -S %s | FileCheck %s --check-prefix=VF4
; RUN: opt -passes=loop-vectorize -force-vector-width=1 \
; RUN:   -force-vector-interleave=2 -S %s | FileCheck %s --check-prefix=IC2

define i64 @argmin_decrement_offset(ptr %src, i64 %n) {
; VF4-LABEL: define i64 @argmin_decrement_offset(
; VF4: middle.block:
; VF4: icmp eq <4 x i64>
; VF4: [[FIRST:%.*]] = call i64 @llvm.vector.reduce.umin.v4i64(
; VF4: [[IV:%.*]] = sub i64 %n, [[FIRST]]
; VF4: [[INDEX:%.*]] = add i64 [[IV]], -1
; VF4: select i1 {{.*}}, i64 -1, i64 [[INDEX]]
;
; IC2-LABEL: define i64 @argmin_decrement_offset(
; IC2: middle.block:
; IC2: select i1 {{.*}}, i64 {{.*}}, i64 -1
; IC2: [[FIRST:%.*]] = call i64 @llvm.umin.i64(
; IC2: [[IV:%.*]] = sub i64 %n, [[FIRST]]
; IC2: [[INDEX:%.*]] = add i64 [[IV]], -1
; IC2: select i1 {{.*}}, i64 -1, i64 [[INDEX]]
entry:
  %nonempty = icmp sgt i64 %n, 0
  br i1 %nonempty, label %loop, label %exit

loop:
  %iv = phi i64 [ %n, %entry ], [ %iv.next, %loop ]
  %min.idx = phi i64 [ -1, %entry ], [ %min.idx.next, %loop ]
  %min.val = phi i64 [ -1, %entry ], [ %min.val.next, %loop ]
  %iv.next = add nsw i64 %iv, -1
  %gep = getelementptr i64, ptr %src, i64 %iv.next
  %value = load i64, ptr %gep
  %cmp = icmp ult i64 %value, %min.val
  %min.val.next = call i64 @llvm.umin.i64(i64 %min.val, i64 %value)
  %min.idx.next = select i1 %cmp, i64 %iv.next, i64 %min.idx
  %done = icmp eq i64 %iv.next, 0
  br i1 %done, label %exit, label %loop

exit:
  %res = phi i64 [ -1, %entry ], [ %min.idx.next, %loop ]
  ret i64 %res
}
