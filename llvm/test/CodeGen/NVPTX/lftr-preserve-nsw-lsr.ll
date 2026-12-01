; RUN: opt -passes='function(loop(indvars),loop-unroll)' < %s | \
; RUN:   opt -mtriple=nvptx64-nvidia-cuda -mcpu=sm_100 \
; RUN:     -passes=loop-reduce -S | FileCheck %s

target triple = "nvptx64-nvidia-cuda"

define void @address_recurrence(ptr addrspace(1) %base, i32 %start, i32 %end,
                                i64 %stride, i64 %bias) {
; CHECK-LABEL: address_recurrence(
; CHECK:       loop:
; CHECK:       [[IV:%.*]] = phi i32
; CHECK:       [[IDX:%.*]] = add i32 %start, [[IV]]
; CHECK:       [[IDX_EXT:%.*]] = sext i32 [[IDX]] to i64
; CHECK:       [[SCALED:%.*]] = mul nsw i64 [[IDX_EXT]], %stride
; CHECK:       [[LINEAR:%.*]] = add nsw i64 [[SCALED]], %bias
; CHECK:       [[OFFSET:%.*]] = shl nsw i64 [[LINEAR]], 2
; CHECK:       [[ADDR:%.*]] = getelementptr float, ptr addrspace(1) %base, i64 [[OFFSET]]
; CHECK:       load volatile float, ptr addrspace(1) [[ADDR]]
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
; CHECK:       loop:
; CHECK:       [[DESC_IV:%.*]] = phi i32
; CHECK-SAME:    [ [[DESC_NEXT:%.*]], %loop ], [ %start, %loop.preheader.new ]
; CHECK:       [[DESC_EXT:%.*]] = sext i32 [[DESC_IV]] to i64
; CHECK:       [[DESC_OFFSET:%.*]] = mul nsw i64 [[DESC_EXT]], %stride
; CHECK:       [[DESC_ADDR:%.*]] = getelementptr float, ptr addrspace(1) %base, i64 [[DESC_OFFSET]]
; CHECK:       load volatile float, ptr addrspace(1) [[DESC_ADDR]]
; CHECK:       [[DESC_NEXT]] = add i32 [[DESC_IV]], -4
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
; CHECK:       loop:
; CHECK:       [[TWO_IV:%.*]] = phi i32
; CHECK:       [[TWO_IDX:%.*]] = add i32 %start, [[TWO_IV]]
; CHECK:       [[TWO_EXT:%.*]] = sext i32 [[TWO_IDX]] to i64
; CHECK:       [[A_OFFSET:%.*]] = mul nsw i64 [[TWO_EXT]], %stride.a
; CHECK:       [[A_ADDR:%.*]] = getelementptr float, ptr addrspace(1) %base.a, i64 [[A_OFFSET]]
; CHECK:       load volatile float, ptr addrspace(1) [[A_ADDR]]
; CHECK:       [[B_OFFSET:%.*]] = mul nsw i64 [[TWO_EXT]], %stride.b
; CHECK:       [[B_ADDR:%.*]] = getelementptr float, ptr addrspace(1) %base.b, i64 [[B_OFFSET]]
; CHECK:       load volatile float, ptr addrspace(1) [[B_ADDR]]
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
