; NOTE: Do not autogenerate. Check the wide index and final truncation.
; RUN: opt -passes=loop-vectorize -force-vector-width=4 \
; RUN:   -force-vector-interleave=1 -S %s | FileCheck %s --check-prefix=VF4
; RUN: opt -passes=loop-vectorize -force-vector-width=1 \
; RUN:   -force-vector-interleave=2 -S %s | FileCheck %s --check-prefix=IC2
; RUN: opt -passes=loop-vectorize -force-vector-width=4 \
; RUN:   -force-vector-interleave=1 \
; RUN:   -tail-folding-policy=must-fold-tail \
; RUN:   -force-target-supports-masked-memory-ops \
; RUN:   -S %s | FileCheck %s --check-prefix=TAIL
target triple = "aarch64-unknown-linux-gnu"

define i32 @argmin_narrow(ptr %src, i32 %start, float %initial, i64 %count) {
; VF4-LABEL: define i32 @argmin_narrow(
; VF4: middle.block:
; VF4: fcmp oeq <4 x float>
; VF4: [[FIRST:%.*]] = call i64 @llvm.vector.reduce.umin.v4i64(
; VF4: sub i64 %{{.*}}, [[FIRST]]
; VF4: [[INDEX:%.*]] = trunc i64 %{{.*}} to i32
; VF4: select i1 {{.*}}, i32 %start, i32 [[INDEX]]
;
; IC2-LABEL: define i32 @argmin_narrow(
; IC2: middle.block:
; IC2: fcmp oeq float
; IC2: [[FIRST:%.*]] = call i64 @llvm.umin.i64(
; IC2: sub i64 %{{.*}}, [[FIRST]]
; IC2: [[INDEX:%.*]] = trunc i64 %{{.*}} to i32
; IC2: select i1 {{.*}}, i32 %start, i32 [[INDEX]]
;
; TAIL-LABEL: define i32 @argmin_narrow(
; TAIL-NOT: vector.body:
; TAIL: ret i32
entry:
  %start.ext = sext i32 %start to i64
  br label %loop

loop:
  %iv = phi i64 [ %start.ext, %entry ], [ %iv.next, %loop ]
  %left = phi i64 [ %count, %entry ], [ %left.next, %loop ]
  %min.idx = phi i32 [ %start, %entry ], [ %min.idx.next, %loop ]
  %min.val = phi float [ %initial, %entry ], [ %min.val.next, %loop ]
  %iv.next = add nsw i64 %iv, -1
  %gep = getelementptr float, ptr %src, i64 %iv.next
  %value = load float, ptr %gep
  %cmp = fcmp nnan nsz olt float %value, %min.val
  %min.val.next = call nnan nsz float @llvm.minnum.f32(float %value,
                                                       float %min.val)
  %narrow = trunc nsw i64 %iv.next to i32
  %min.idx.next = select i1 %cmp, i32 %narrow, i32 %min.idx
  %left.next = add nsw i64 %left, -1
  %again = icmp sgt i64 %left, 1
  br i1 %again, label %loop, label %exit

exit:
  ret i32 %min.idx.next
}
