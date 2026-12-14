; RUN: opt -S -mtriple=amdgcn-amd-amdhsa -mcpu=gfx942 -passes='loop(loop-reduce)' < %s | FileCheck %s

; Advance each unrolled product by the invariant stride times 37.
; CHECK-LABEL: define void @store_products(
; CHECK: entry:
; CHECK: [[STEP:%.*]] = mul{{( nuw)?( nsw)?}} i64 %stride, 37
; CHECK: loop:
; CHECK: [[FIRST:%.*]] = mul i64 {{%.*}}, 37
; CHECK: store volatile i64 [[FIRST]],
; CHECK: [[SECOND:%.*]] = add i64 [[STEP]], [[FIRST]]
; CHECK: store volatile i64 [[SECOND]],
; CHECK: [[THIRD:%.*]] = add i64 [[STEP]], [[SECOND]]
; CHECK: store volatile i64 [[THIRD]],
; CHECK: [[FOURTH:%.*]] = add i64 [[STEP]], [[THIRD]]
; CHECK: store volatile i64 [[FOURTH]],
; CHECK: [[FIFTH:%.*]] = add i64 [[STEP]], [[FOURTH]]
; CHECK: store volatile i64 [[FIFTH]],

define void @store_products(ptr addrspace(1) %dst, i32 %width, i64 %start, i64 %end) {
entry:
  %stride = zext i32 %width to i64
  br label %outer

outer:
  %rotation = phi i64 [ %start, %entry ], [ %rot.next, %latch ]
  %column = urem i64 %rotation, %stride
  br label %loop

loop:
  %row = phi i64 [ 0, %outer ], [ %next, %loop ]
  %offset = mul i64 %row, %stride
  %idx0 = add i64 %offset, %column
  %val0 = mul i64 %idx0, 37
  store volatile i64 %val0, ptr addrspace(1) %dst
  %idx1 = add i64 %idx0, %stride
  %val1 = mul i64 %idx1, 37
  store volatile i64 %val1, ptr addrspace(1) %dst
  %idx2 = add i64 %idx1, %stride
  %val2 = mul i64 %idx2, 37
  store volatile i64 %val2, ptr addrspace(1) %dst
  %idx3 = add i64 %idx2, %stride
  %val3 = mul i64 %idx3, 37
  store volatile i64 %val3, ptr addrspace(1) %dst
  %idx4 = add i64 %idx3, %stride
  %val4 = mul i64 %idx4, 37
  store volatile i64 %val4, ptr addrspace(1) %dst
  %next = add nuw i64 %row, 5
  %done = icmp eq i64 %next, 40
  br i1 %done, label %latch, label %loop

latch:
  %rot.next = add i64 %rotation, 1
  %finished = icmp eq i64 %rot.next, %end
  br i1 %finished, label %exit, label %outer

exit:
  ret void
}
