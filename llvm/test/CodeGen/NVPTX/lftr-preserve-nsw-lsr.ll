; RUN: opt -passes='function(loop(indvars),loop-unroll)' < %s | \
; RUN:   opt -mtriple=nvptx64-nvidia-cuda -mcpu=sm_100 \
; RUN:     -passes=loop-reduce -S | FileCheck %s

target triple = "nvptx64-nvidia-cuda"

define void @address_recurrence(ptr addrspace(1) %base, i32 %start, i32 %end,
                                i64 %stride, i64 %bias) {
; CHECK-LABEL: address_recurrence(
; CHECK:       loop.preheader.new:
; CHECK:       [[START_EXT:%.*]] = sext i32 %start to i64
; CHECK:       [[SCALED_START:%.*]] = mul i64 %stride, [[START_EXT]]
; CHECK:       [[LINEAR_START:%.*]] = add i64 %bias, [[SCALED_START]]
; CHECK:       [[START_OFFSET:%.*]] = shl i64 [[LINEAR_START]], 4
; CHECK:       [[START:%.*]] = getelementptr i8, ptr addrspace(1) %base, i64 [[START_OFFSET]]
; CHECK:       [[STEP:%.*]] = shl i64 %stride, 5
; CHECK:       loop:
; CHECK:       [[LSR:%.*]] = phi ptr addrspace(1)
; CHECK-SAME:    [ [[NEXT:%.*]], %loop ], [ [[START]], %loop.preheader.new ]
; CHECK:       load volatile float, ptr addrspace(1) [[LSR]]
; CHECK:       [[NEXT]] = getelementptr i8, ptr addrspace(1) [[LSR]], i64 [[STEP]]
entry:
  %range = sub nsw i32 %end, %start
  %nonempty = icmp sge i32 %range, 0
  br i1 %nonempty, label %loop, label %exit

loop:
  %iv = phi i32 [ 0, %entry ], [ %inc, %loop ]
  %idx = add nsw i32 %iv, %start
  %idx.ext = sext i32 %idx to i64
  %scaled = mul nsw i64 %idx.ext, %stride
  %linear = add nsw i64 %scaled, %bias
  %offset = shl nsw i64 %linear, 2
  %addr = getelementptr float, ptr addrspace(1) %base, i64 %offset
  %value = load volatile float, ptr addrspace(1) %addr, align 4
  %inc = add nuw nsw i32 %iv, 1
  %cmp = icmp slt i32 %iv, %range
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

define void @descending_address_recurrence(
    ptr addrspace(1) %base, i32 %start, i32 %end, i64 %stride) {
; CHECK-LABEL: descending_address_recurrence(
; CHECK:       loop.preheader.new:
; CHECK:       [[DESC_START_EXT:%.*]] = sext i32 %start to i64
; CHECK:       [[DESC_STEP:%.*]] = mul i64 %stride, -16
; CHECK:       loop:
; CHECK:       [[DESC_PTR:%.*]] = phi ptr addrspace(1)
; CHECK-SAME:    [ [[DESC_NEXT:%.*]], %loop ], [ %base, %loop.preheader.new ]
; CHECK:       [[DESC_ADDR:%.*]] = getelementptr i8, ptr addrspace(1) [[DESC_PTR]]
; CHECK:       load volatile float, ptr addrspace(1) [[DESC_ADDR]]
; CHECK:       [[DESC_NEXT]] = getelementptr i8, ptr addrspace(1) [[DESC_PTR]], i64 [[DESC_STEP]]
entry:
  %range = sub nsw i32 %start, %end
  %nonempty = icmp sge i32 %range, 0
  br i1 %nonempty, label %loop, label %exit

loop:
  %iv = phi i32 [ 0, %entry ], [ %inc, %loop ]
  %idx = sub nsw i32 %start, %iv
  %idx.ext = sext i32 %idx to i64
  %offset = mul nsw i64 %idx.ext, %stride
  %addr = getelementptr float, ptr addrspace(1) %base, i64 %offset
  %value = load volatile float, ptr addrspace(1) %addr, align 4
  %inc = add nuw nsw i32 %iv, 1
  %cmp = icmp slt i32 %iv, %range
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

define void @two_address_recurrences(
    ptr addrspace(1) %base.a, ptr addrspace(1) %base.b,
    i32 %start, i32 %end, i64 %stride.a, i64 %stride.b) {
; CHECK-LABEL: two_address_recurrences(
; CHECK:       loop.preheader.new:
; CHECK:       [[TWO_START_EXT:%.*]] = sext i32 %start to i64
; CHECK:       [[B_SCALED_START:%.*]] = mul i64 %stride.b, [[TWO_START_EXT]]
; CHECK:       [[B_START_OFFSET:%.*]] = shl i64 [[B_SCALED_START]], 2
; CHECK:       [[B_START:%.*]] = getelementptr i8, ptr addrspace(1) %base.b, i64 [[B_START_OFFSET]]
; CHECK:       [[B_STEP:%.*]] = shl i64 %stride.b, 3
; CHECK:       [[A_SCALED_START:%.*]] = mul i64 %stride.a, [[TWO_START_EXT]]
; CHECK:       [[A_START_OFFSET:%.*]] = shl i64 [[A_SCALED_START]], 2
; CHECK:       [[A_START:%.*]] = getelementptr i8, ptr addrspace(1) %base.a, i64 [[A_START_OFFSET]]
; CHECK:       [[A_STEP:%.*]] = shl i64 %stride.a, 3
; CHECK:       loop:
; CHECK:       [[A_PTR:%.*]] = phi ptr addrspace(1)
; CHECK-SAME:    [ [[A_NEXT:%.*]], %loop ], [ [[A_START]], %loop.preheader.new ]
; CHECK:       [[B_PTR:%.*]] = phi ptr addrspace(1)
; CHECK-SAME:    [ [[B_NEXT:%.*]], %loop ], [ [[B_START]], %loop.preheader.new ]
; CHECK:       load volatile float, ptr addrspace(1) [[A_PTR]]
; CHECK:       load volatile float, ptr addrspace(1) [[B_PTR]]
; CHECK:       [[B_NEXT]] = getelementptr i8, ptr addrspace(1) [[B_PTR]], i64 [[B_STEP]]
; CHECK:       [[A_NEXT]] = getelementptr i8, ptr addrspace(1) [[A_PTR]], i64 [[A_STEP]]
entry:
  %range = sub nsw i32 %end, %start
  %nonempty = icmp sge i32 %range, 0
  br i1 %nonempty, label %loop, label %exit

loop:
  %iv = phi i32 [ 0, %entry ], [ %inc, %loop ]
  %idx = add nsw i32 %iv, %start
  %idx.ext = sext i32 %idx to i64
  %offset.a = mul nsw i64 %idx.ext, %stride.a
  %addr.a = getelementptr float, ptr addrspace(1) %base.a, i64 %offset.a
  %value.a = load volatile float, ptr addrspace(1) %addr.a, align 4
  %offset.b = mul nsw i64 %idx.ext, %stride.b
  %addr.b = getelementptr float, ptr addrspace(1) %base.b, i64 %offset.b
  %value.b = load volatile float, ptr addrspace(1) %addr.b, align 4
  %inc = add nuw nsw i32 %iv, 1
  %cmp = icmp slt i32 %iv, %range
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}
